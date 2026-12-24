"""Per-track metric scale of the released reconstruction, from MoGe-2 (metric) monocular depth.

The released point clouds, cameras and trajectories are in the units of the VIPE-LyRA
reconstruction. Its depth prior (MoGe v1) is scale-ambiguous, so these units are not metres:
subjects sit at roughly one unit from the camera whatever their real distance. Methods that read
camera translations as metres (models trained on synthetic metric camera rigs, e.g. ReCamMaster,
ReDirector, CameraAnything) need the target trajectories in metres. Without the conversion they
orbit a point in front of the subject.

For every track this script runs MoGe-2 ViT-L (metric) on source frames 0, 22 and 44, with the
VIPE field of view, and takes
    s = median over the three frames of median over subject pixels of depth_MoGe-2 / depth_VIPE
Multiplying every translation (and depth / point) of the track by s is a similarity transform:
rotations, orbit angles and the radius-to-depth ratio of every trajectory stay the same; only the
unit becomes approximately metres.

Benchmark rule: every method that needs metric camera translations uses the shipped values,
src/retakebench/data/metric_scale_moge2.json (load them with
retakebench.trajectory.load_target_c2w(..., metric=True)). This script documents how they
were made; rerunning it on the public release reproduces them to within a few percent.
Known limitation: MoGe-2 is itself an estimate (about 15% zero-shot depth error on average), and
it places stage dancers about 20% too close.

Inputs (public release only): tracks/<track>/pointcloud/<frame>/foreground_1_view.npz
(`color`: source RGB, `foreground_pointmap`: full-frame VIPE point map whose z is the VIPE depth,
`intrinsic`) and tracks/<track>/masks.
usage: python scripts/data/estimate_metric_scale.py --dataset-root data/retakebench \
           [--out <json>] [--tracks t1 t2 ...] [--device cuda]
needs the `moge` package (>= 2.0, github.com/microsoft/MoGe) and the HF model
Ruicheng/moge-2-vitl.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

FRAMES = (0, 22, 44)
DEFAULT_OUT = Path("outputs/metric_scale_moge2.json")  # shipped copy: src/retakebench/data/metric_scale_moge2.json
MODEL_ID = "Ruicheng/moge-2-vitl"


def frame_inputs(track_dir: Path, frame: int) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Source RGB (H, W, 3) in [0, 1], VIPE depth (H, W), fx in pixels, subject mask (H, W) bool."""
    npz = np.load(track_dir / "pointcloud" / f"{frame:05d}" / "foreground_1_view.npz")
    rgb = np.asarray(npz["color"], np.float32)
    rgb = rgb / 255.0 if rgb.max() > 1.0 else rgb
    depth = np.asarray(npz["foreground_pointmap"][..., 2], np.float32)
    fx = float(np.asarray(npz["intrinsic"])[0, 0])
    mask = cv2.imread(str(track_dir / "masks" / f"{frame:05d}.png"), cv2.IMREAD_GRAYSCALE)
    if mask.shape != depth.shape:
        mask = cv2.resize(mask, depth.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return rgb, depth, fx, mask > 127


def track_scale(model, track_dir: Path, device: str) -> dict:
    import torch

    per_frame = []
    for i in FRAMES:
        rgb, d_vipe, fx, subject = frame_inputs(track_dir, i)
        fov_x = math.degrees(2 * math.atan(rgb.shape[1] / (2 * fx)))
        img = torch.from_numpy(rgb).permute(2, 0, 1).to(device)
        with torch.no_grad():
            d_metric = model.infer(img, fov_x=fov_x, use_fp16=False)["depth"].cpu().numpy()
        ok = np.isfinite(d_metric) & (d_metric > 0) & np.isfinite(d_vipe) & (d_vipe > 0) & subject
        per_frame.append(
            {
                "frame": i,
                "ratio": float(np.median(d_metric[ok] / d_vipe[ok])),
                "subject_depth_vipe": float(np.median(d_vipe[ok])),
                "subject_depth_metric_m": float(np.median(d_metric[ok])),
            }
        )
    return {"scale": float(np.median([f["ratio"] for f in per_frame])), "frames": per_frame}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset-root", type=Path, default=Path("data/retakebench"))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--tracks", nargs="*", help="default: every track in <dataset-root>/tracks.jsonl"
    )
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from moge.model.v2 import MoGeModel

    if not args.tracks:
        with open(args.dataset_root / "tracks.jsonl") as f:
            args.tracks = [json.loads(line)["track"] for line in f if line.strip()]
    tracks = args.tracks
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    out.setdefault(
        "description",
        "Per-track factor s converting the released VIPE-LyRA units to approximate metres "
        "(MoGe-2 ViT-L, median depth ratio on subject pixels of frames 0/22/44). "
        "Multiply translations, depths and points of a track by s.",
    )
    out.setdefault(
        "estimator", {"model": MODEL_ID, "frames": list(FRAMES), "region": "subject mask"}
    )
    scales = out.setdefault("tracks", {})
    model = MoGeModel.from_pretrained(MODEL_ID).to(args.device).eval()
    for t in tracks:
        r = track_scale(model, args.dataset_root / "tracks" / t, args.device)
        scales[t] = round(r["scale"], 6)
        print(
            f"{t:44s} s = {r['scale']:.3f}  (frames {[round(f['ratio'], 3) for f in r['frames']]}, "
            f"subject {r['frames'][0]['subject_depth_vipe']:.2f} VIPE units -> "
            f"{r['frames'][0]['subject_depth_metric_m']:.2f} m)"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
    print(f"{len(scales)} tracks -> {args.out}")


if __name__ == "__main__":
    main()
