"""Camera-trajectory accuracy: RotErr / TransErr vs. target trajectory.

Approach
--------
1. Run VIPE-LyRA-NoOpt on the method-generated video to recover a c2w pose
   sequence (VIPE units, anchored at frame 0).
2. Read the per-frame target camera path (`camera_path`) from `trajectory.json`.
3. Convert both to relative-to-frame-0 poses and compare.
4. Reconcile the scales of the two VIPE runs on frame 0 (scale_anchor.py) and
   compute the official TransErr on the rescaled translations.

We use relative-to-frame-0 poses so that any residual world-frame offset
between VIPE's run-on-source and VIPE's run-on-generated (both anchored near
identity, but not exactly identical) cancels out.

Metrics (CameraCtrl formula, inherited by ReCamMaster):
    RotErr_per_frame       = arccos( (tr(R_gen · R_target^T) - 1) / 2 )     [rad]
    TransErr_per_frame     = || t_gen / s - t_target ||_2      [dataset VIPE units]
    TransErr-raw_per_frame = || t_gen - t_target ||_2          [first release, scales not aligned]
where s = median depth ratio of the two VIPE runs on frame 0 (see scale_anchor.py).
VIPE units are not metres: the LyRA depth prior (MoGe v1) is scale-ambiguous.

Usage:
    VIPE_NO_OPT_INTR=1 python eval_camera_pose.py \\
        --pred_video <method>/videos/<key>.mp4 \\
        --dataset_root data/retakebench \\
        --output_dir results/<cfg>/<key>/
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "TORCH_HOME",
    os.environ.get("RETAKEBENCH_TORCH_HOME", str(Path.home() / ".cache" / "torch")),
)
# VIPE_NO_OPT_INTR is honoured but not set by default — the caller chooses.

VIPE_ROOT = os.environ.get("RETAKEBENCH_VIPE_ROOT", str(REPO_ROOT / "third_party" / "vipe"))
sys.path.insert(0, VIPE_ROOT)  # so `import vipe` resolves


# ---------- VIPE runner (mirrors core/vipe_background.py) ----------
def run_vipe_on_video(pred_video: Path, output_dir: Path, pipeline: str = "lyra") -> tuple:
    """Run VIPE on a single mp4 → return (c2w_poses (N,4,4), intrinsics (N,4))."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf
    from vipe.streams.base import StreamList
    from vipe.pipeline import make_pipeline

    # Register custom OmegaConf resolvers (VIPE's config uses eq/neq)
    if not OmegaConf.has_resolver("eq"):
        OmegaConf.register_new_resolver("eq", lambda a, b: a == b)
    if not OmegaConf.has_resolver("neq"):
        OmegaConf.register_new_resolver("neq", lambda a, b: a != b)

    output_dir.mkdir(parents=True, exist_ok=True)
    vipe_config_dir = str((Path(VIPE_ROOT) / "configs").resolve())

    overrides = [
        f"pipeline={pipeline}",
        "streams=raw_mp4_stream",
        f"streams.base_path={pred_video}",
        "pipeline.output.save_artifacts=true",
        "pipeline.output.save_viz=false",
        f"pipeline.output.path={output_dir}",
    ]
    if os.environ.get("VIPE_NO_OPT_INTR"):
        overrides.append("pipeline.slam.optimize_intrinsics=false")

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=vipe_config_dir, version_base=None):
        cfg = compose(config_name="default", overrides=overrides)

    pipeline_cfg = OmegaConf.create(OmegaConf.to_container(cfg.pipeline, resolve=True))
    stream_cfg = OmegaConf.create(OmegaConf.to_container(cfg.streams, resolve=True))

    stream_list = StreamList.make(stream_cfg)
    pipe = make_pipeline(pipeline_cfg)
    for stream_idx in range(len(stream_list)):
        pipe.run(stream_list[stream_idx])

    # Find case name (it's pred_video.stem by default)
    case = pred_video.stem
    pose_file = output_dir / "pose" / f"{case}.npz"
    intr_file = output_dir / "intrinsics" / f"{case}.npz"
    if not pose_file.exists():
        raise FileNotFoundError(f"VIPE did not produce pose file: {pose_file}")
    c2w = np.load(str(pose_file))["data"]  # (N, 4, 4)
    intr = np.load(str(intr_file))["data"]  # (N, 4) [fx, fy, cx, cy]
    return c2w, intr


# ---------- Target trajectory interpolation ----------
def load_and_interp_target_trajectory(trajectory_json: Path, num_frames: int) -> np.ndarray:
    """Return (num_frames, 4, 4) c2w poses from the dense per-frame `camera_path` (w2c extrinsics).

    Both the generated and the target path are later made relative to frame 0, so a small offset of
    the first target pose cancels.
    """
    cp = json.loads(Path(trajectory_json).read_text())["camera_path"]
    out = np.zeros((num_frames, 4, 4), dtype=np.float64)
    for i, entry in enumerate(cp[:num_frames]):
        T_w2c = np.eye(4)
        T_w2c[:3, :] = np.array(entry["extrinsic"], dtype=np.float64)
        out[i] = np.linalg.inv(T_w2c)
    if len(cp) < num_frames:
        out[len(cp):] = out[len(cp) - 1]
    return out


# ---------- Metrics ----------
def relative_to_frame0(poses: np.ndarray) -> np.ndarray:
    """poses: (N,4,4) c2w → return (N,4,4) where result[t] = inv(poses[0]) @ poses[t]."""
    inv0 = np.linalg.inv(poses[0])
    return np.einsum("ij,njk->nik", inv0, poses)


def rotation_angle(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Angular distance (radians) between two 3x3 rotation matrices."""
    R = R_a @ R_b.T
    cos = (np.trace(R) - 1.0) * 0.5
    cos = float(np.clip(cos, -1.0, 1.0))
    return float(np.arccos(cos))


def compute_trajectory_errors(c2w_gen: np.ndarray, c2w_target: np.ndarray) -> dict:
    """Compute per-frame + summary RotErr/TransErr after relative-to-frame-0."""
    n = min(c2w_gen.shape[0], c2w_target.shape[0])
    rel_g = relative_to_frame0(c2w_gen[:n])
    rel_t = relative_to_frame0(c2w_target[:n])

    rot_errs = np.array([
        rotation_angle(rel_g[f, :3, :3], rel_t[f, :3, :3]) for f in range(n)
    ])  # (N,) radians
    trans_errs = np.linalg.norm(rel_g[:, :3, 3] - rel_t[:, :3, 3], axis=-1)  # (N,) raw, VIPE units

    return {
        "n_frames": int(n),
        "rot_err_rad_per_frame": rot_errs.tolist(),
        "rot_err_rad_mean": float(np.mean(rot_errs)),
        "rot_err_deg_mean": float(np.degrees(np.mean(rot_errs))),
        "rot_err_rad_sum": float(np.sum(rot_errs)),
        "trans_err_raw_per_frame": trans_errs.tolist(),
        "trans_err_raw_mean": float(np.mean(trans_errs)),
        "trans_err_raw_sum": float(np.sum(trans_errs)),
        # Legacy keys of the first release (same values as trans_err_raw_*; never metres).
        "trans_err_m_per_frame": trans_errs.tolist(),
        "trans_err_m_mean": float(np.mean(trans_errs)),
        "trans_err_m_sum": float(np.sum(trans_errs)),
    }


def add_anchored_trans_err(res: dict, *, vipe_out: Path, case: str, dataset_root: Path, track: str,
                           pred_video: Path, c2w_gen: np.ndarray, c2w_target: np.ndarray) -> dict:
    """Add the official, frame-0-anchored TransErr (trans_err_*) and its diagnostics to `res`.

    Needs the VIPE depth/mask artifacts in `vipe_out` (read before vipe_tmp is deleted) and the
    released reference files of `track`. If they are missing, the official TransErr is None and
    `warnings` says why.
    """
    from scale_anchor import anchor_report

    n = res["n_frames"]
    try:
        rep = anchor_report(vipe_out=vipe_out, case=case, dataset_root=dataset_root, track=track,
                            pred_video=pred_video, rel_gen=relative_to_frame0(c2w_gen[:n]),
                            rel_target=relative_to_frame0(c2w_target[:n]))
    except (OSError, KeyError, ValueError) as e:
        keys = ("trans_err_per_frame", "trans_err_mean", "trans_err_sum", "frame0_scale",
                "frame0_scale_pixels", "frame0_scale_fallback", "frame0_rgb_mad")
        rep = dict.fromkeys(keys)
        rep["warnings"] = [(f"frame-0 scale anchor unavailable ({type(e).__name__}: {e}); "
                            "only TransErr-raw reported")]
    res.update(rep)
    return res


# ---------- Main ----------
def parse_video_key(pred_video: Path) -> tuple:
    """pred_video = <...>/<track>__<traj>.mp4 → (track, traj)."""
    stem = pred_video.stem
    track, traj = stem.split("__", 1)
    return track, traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_video", required=True, type=Path)
    ap.add_argument("--dataset_root", type=Path,
                    default=REPO_ROOT / "data" / "retakebench")
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--keep_vipe_outputs", action="store_true",
                    help="Do NOT delete the intermediate vipe_tmp/ folder.")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    track, traj = parse_video_key(args.pred_video)
    traj_json = args.dataset_root / "tracks" / track / "redirected" / traj / "trajectory.json"
    if not traj_json.exists():
        raise FileNotFoundError(f"Target trajectory.json not found: {traj_json}")

    vipe_out = args.output_dir / "vipe_tmp"
    t0 = time.time()
    print(f"[info] pred_video: {args.pred_video}")
    print(f"[info] target:     {traj_json}")
    print(f"[info] vipe out:   {vipe_out}")

    c2w_gen, intr = run_vipe_on_video(args.pred_video, vipe_out, pipeline="lyra")
    print(f"[vipe] done in {time.time()-t0:.1f}s, {c2w_gen.shape[0]} frames")

    c2w_target = load_and_interp_target_trajectory(traj_json, num_frames=c2w_gen.shape[0])
    print(f"[target] interpolated to {c2w_target.shape[0]} frames")

    res = compute_trajectory_errors(c2w_gen, c2w_target)
    add_anchored_trans_err(
        res, vipe_out=vipe_out, case=args.pred_video.stem, dataset_root=args.dataset_root,
        track=track, pred_video=args.pred_video, c2w_gen=c2w_gen, c2w_target=c2w_target,
    )
    res["track"] = track
    res["trajectory"] = traj
    res["pred_video"] = str(args.pred_video)
    res["pipeline"] = "lyra"
    res["no_opt_intrinsics"] = bool(os.environ.get("VIPE_NO_OPT_INTR"))
    res["intrinsics_first_frame"] = intr[0].tolist() if intr.size else None
    res["wall_time_sec"] = float(time.time() - t0)

    (args.output_dir / "summary.json").write_text(json.dumps(res, indent=2))
    if not args.keep_vipe_outputs:
        shutil.rmtree(vipe_out, ignore_errors=True)

    print("\n=== Result ===")
    print(f"  track:     {track}")
    print(f"  traj:      {traj}")
    print(f"  n_frames:  {res['n_frames']}")
    print(f"  RotErr:    {res['rot_err_deg_mean']:.3f}° mean  ({res['rot_err_rad_sum']:.4f} rad sum)")
    if res["trans_err_mean"] is not None:
        print(f"  TransErr:  {res['trans_err_mean']:.4f} mean, frame-0 anchored "
              f"(scale {res['frame0_scale']:.3f})")
    print(f"  TransErr-raw: {res['trans_err_raw_mean']:.4f} mean "
          "(scales of the two VIPE runs not reconciled)")
    for w in res["warnings"]:
        print(f"  [warn] {w}")
    print(f"  wall:      {res['wall_time_sec']:.1f}s")


if __name__ == "__main__":
    main()
