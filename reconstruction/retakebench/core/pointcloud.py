"""Point cloud generation module (VGGT foreground + DPG background)."""

import sys
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, List, Dict
from tqdm import tqdm

from utils.image_loader import load_and_preprocess_images_aspect_ratio, load_and_preprocess_masks_aspect_ratio
from utils.camera import scale_intrinsics
from utils.file_io import find_frame_dirs, ensure_dir


class ForegroundPointCloudGenerator:
    """Foreground point cloud generator using VGGT with 5 views."""
    
    def __init__(self, 
                 device: str = 'cuda',
                 target_long_edge: int = 518,
                 divisor: int = 14):
        """
        Args:
            device: Compute device.
            target_long_edge: Target size for the long edge.
            divisor: Size must be divisible by this value.
        """
        self.device = device
        self.target_long_edge = target_long_edge
        self.divisor = divisor
        self.model = None
        self.dtype = None
    
    def load_model(self):
        """Load VGGT model."""
        page_4d_path = Path(__file__).parent.parent / 'page-4d'
        if str(page_4d_path) not in sys.path:
            sys.path.insert(0, str(page_4d_path))
        
        from vggt.models.vggt import VGGT
        
        print("Loading VGGT-1B model...")
        
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            self.dtype = torch.bfloat16 if capability[0] >= 8 else torch.float16
        else:
            self.dtype = torch.float32
        
        self.model = VGGT.from_pretrained("facebook/VGGT-1B").to(self.device)
        self.model.eval()
        
        print("VGGT model loaded.\n")
        return self.model
    
    def process_frame(self, 
                     frame_id: str,
                     image_paths: List[str],
                     mask_paths: List[str],
                     output_dir: str) -> Dict:
        """Process a single frame to generate 5-view point cloud and mapping.
        
        Args:
            frame_id: Frame ID.
            image_paths: List of 5 view image paths.
            mask_paths: List of 5 view mask paths.
            output_dir: Output directory.
        
        Returns:
            Result dict with frame_id, num_points, output_dir.
        """
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        
        # Step 1: Load and preprocess
        images_padded, padded_sizes, scaled_sizes, original_sizes, pad_coords = \
            load_and_preprocess_images_aspect_ratio(image_paths, target_long_edge=self.target_long_edge)
        masks_padded, _, _, _, _ = \
            load_and_preprocess_masks_aspect_ratio(mask_paths, target_long_edge=self.target_long_edge)
        
        H_padded, W_padded = padded_sizes[0].tolist()
        H_scaled, W_scaled = scaled_sizes[0].tolist()
        H_orig, W_orig = original_sizes[0].tolist()
        pad_top, pad_bottom, pad_left, pad_right = pad_coords[0].tolist()
        
        # Step 2: Prepare model input
        images_inference = images_padded.to(self.device).unsqueeze(0)
        masks_inference = masks_padded.to(self.device).unsqueeze(0)
        
        # Step 3: Inference
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=self.dtype):
                aggregated_tokens_list, ps_idx = self.model.aggregator(images_inference)
                pose_enc = self.model.camera_head(aggregated_tokens_list)[-1]
                extrinsic_infer, intrinsic_infer = pose_encoding_to_extri_intri(
                    pose_enc, images_inference.shape[-2:]
                )
            
            with torch.amp.autocast('cuda', enabled=False):
                depth_map_infer, depth_conf_infer = self.model.depth_head(
                    aggregated_tokens_list, images_inference, ps_idx
                )
                point_map_infer, point_conf_infer = self.model.point_head(
                    aggregated_tokens_list, images_inference, ps_idx
                )
        
        # Step 4: Remove padding, resize to original size
        depth_map_infer_squeezed = depth_map_infer.squeeze(-1)
        depth_map_scaled = depth_map_infer_squeezed[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]
        depth_conf_scaled = depth_conf_infer[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]
        
        point_map_infer_reshaped = point_map_infer.squeeze(0).permute(0, 3, 1, 2)
        point_map_scaled = point_map_infer_reshaped[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]
        point_conf_scaled = point_conf_infer[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]
        
        depth_map_orig = F.interpolate(depth_map_scaled, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
        depth_conf_orig = F.interpolate(depth_conf_scaled, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
        point_map_orig = F.interpolate(point_map_scaled, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
        point_conf_orig = F.interpolate(point_conf_scaled, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
        
        point_map_orig = point_map_orig.permute(0, 2, 3, 1)
        
        # Step 5: Generate point cloud
        world_points_orig = point_map_orig
        conf_orig = point_conf_orig.squeeze(0)
        
        images_scaled = images_padded[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]
        masks_scaled = masks_padded[:, :, pad_top:pad_top+H_scaled, pad_left:pad_left+W_scaled]
        
        images_orig = F.interpolate(images_scaled, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
        masks_orig = F.interpolate(masks_scaled, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
        
        images_orig_cpu = images_orig.cpu().permute(0, 2, 3, 1)
        masks_orig_cpu = masks_orig.cpu()
        
        # Step 6: Organize data and save
        view_pointmaps = np.zeros((5, H_orig, W_orig, 3), dtype=np.float32)
        view_masks = np.zeros((5, H_orig, W_orig), dtype=bool)
        view_colormaps = np.zeros((5, H_orig, W_orig, 3), dtype=np.float32)
        view_confmaps = np.zeros((5, H_orig, W_orig), dtype=np.float32)
        foreground_points_list, foreground_colors_list = [], []
        view_names = ['foreground', '0', '1', '2', '3']
        
        for view_idx in range(5):
            points_map = world_points_orig[view_idx].cpu().numpy()
            colors_map = images_orig_cpu[view_idx].numpy()
            conf_map = (conf_orig[view_idx].cpu().squeeze(-1) if conf_orig[view_idx].dim() > 2
                       else conf_orig[view_idx].cpu()).numpy()
            mask_binary = (masks_orig_cpu[view_idx].squeeze(0).numpy() > 0.5)
            
            view_pointmaps[view_idx] = points_map
            view_masks[view_idx] = mask_binary
            view_colormaps[view_idx] = colors_map
            view_confmaps[view_idx] = conf_map
            
            foreground_points_list.append(points_map[mask_binary])
            foreground_colors_list.append(colors_map[mask_binary])
        
        all_fg_points = np.concatenate(foreground_points_list)
        all_fg_colors = np.concatenate(foreground_colors_list)
        
        # Compute camera parameters
        intrinsics_final_list = []
        extrinsics_final_list = []
        for view_idx in range(5):
            intrinsic_orig_view = scale_intrinsics(
                intrinsic_infer[0][view_idx].unsqueeze(0),
                old_size=(H_padded, W_padded),
                new_size=(H_orig, W_orig)
            )
            intrinsics_final_list.append(intrinsic_orig_view.squeeze(0).cpu().numpy())
            extrinsics_final_list.append(extrinsic_infer[0][view_idx].cpu().numpy())
        
        # Save results
        pointcloud_dir = Path(output_dir) / frame_id / 'pointcloud'
        ensure_dir(pointcloud_dir)
        
        if len(all_fg_points) > 0:
            fg_pcd = o3d.geometry.PointCloud()
            fg_pcd.points = o3d.utility.Vector3dVector(all_fg_points)
            fg_pcd.colors = o3d.utility.Vector3dVector(all_fg_colors)
            o3d.io.write_point_cloud(str(pointcloud_dir / f"{frame_id}_foreground_5_views.ply"), fg_pcd)
        
        mapping_path = pointcloud_dir / f"{frame_id}_foreground_5_views.npz"
        np.savez(str(mapping_path),
                foreground_pointmaps=view_pointmaps,
                foreground_masks=view_masks,
                colors=view_colormaps,
                confidences=view_confmaps,
                image_names=view_names,
                original_size=[H_orig, W_orig],
                intrinsics=np.array(intrinsics_final_list),
                extrinsics=np.array(extrinsics_final_list))
        
        return {
            'frame_id': frame_id,
            'num_points': len(all_fg_points),
            'output_dir': str(pointcloud_dir)
        }
    
    def batch_process(self, 
                     folder: str,
                     num_frames: Optional[int] = None):
        """Batch process all frames.
        
        Args:
            folder: Data directory.
            num_frames: Number of frames to process (None for all).
        
        Returns:
            List of result dicts.
        """
        frame_ids = find_frame_dirs(folder, max_frames=num_frames)
        
        if len(frame_ids) == 0:
            raise ValueError(f"No frame directories found: {folder}")
        
        if self.model is None:
            self.load_model()
        
        view_order = ['foreground', '0', '1', '2', '3']
        
        results = []
        failed_frames = []
        
        for frame_id in tqdm(frame_ids, desc="Foreground", unit="frame"):
            try:
                image_dir = Path(folder) / frame_id / "images"
                mask_dir = Path(folder) / frame_id / "masks"
                image_paths = [str(image_dir / f"{frame_id}_{v}.png") for v in view_order]
                mask_paths = [str(mask_dir / f"{frame_id}_{v}_mask.png") for v in view_order]
                
                result = self.process_frame(frame_id, image_paths, mask_paths, folder)
                results.append(result)
                
            except Exception as e:
                failed_frames.append((frame_id, str(e)))
        
        print(f"\nForeground done: {len(results)}/{len(frame_ids)} frames succeeded.")
        if failed_frames:
            print(f"  Failed: {len(failed_frames)}")
            for frame_id, error in failed_frames[:5]:
                print(f"    {frame_id}: {error}")
            if len(failed_frames) > 5:
                print(f"    ... and {len(failed_frames) - 5} more")
        
        return results
    
    @classmethod
    def from_config(cls, config):
        """Create generator from config."""
        from utils.config import Config
        if not isinstance(config, Config):
            config = Config(config)
        
        return cls(
            device=config.get('common.device', 'cuda'),
            target_long_edge=config.get('stage_1.foreground.target_long_edge', 518),
            divisor=config.get('stage_1.foreground.divisor', 14)
        )
