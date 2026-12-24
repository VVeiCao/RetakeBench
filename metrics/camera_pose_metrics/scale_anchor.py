"""Frame-0 scale anchoring for TransErr.

Why
---
TransErr compares two camera paths that come from two independent VIPE runs:

* the target path (`trajectory.json`) lives in the units of the VIPE run on the
  *source* video (the released dataset reconstruction), and
* the predicted path is recovered by running VIPE again on the *generated* video.

VIPE's scale comes from its monocular depth prior, so the two runs measure
distances with different "rulers" (they routinely differ by 10-25%). Aligning
only the frame-0 pose leaves this ruler mismatch inside TransErr: a generated
video that follows the path perfectly can still score a large error.

How
---
Frame 0 is the one frame where both videos show the same view (every target
trajectory starts at the source camera). We compare the two runs' depth maps of
frame 0 on pixels that are static background in both:

    s = median( depth_generated_frame0 / depth_reference_frame0 )

and divide the predicted frame-0-relative translations by `s` before computing
the error. Rotations and the frame-0 anchoring are unchanged. Because `s` does
not depend on how the method moved the camera, a camera that moves too little
is still penalised. A Sim(3) fit would not penalise it, because it estimates the
scale from the trajectory itself.

Reference data comes from the public release only:

* depth: z of `tracks/<track>/pointcloud/00000/foreground_1_view.npz`
  (`foreground_pointmap`, a full-frame VIPE point map of source frame 0),
* background: `tracks/<track>/scale_anchor_mask.png` (255 = static background usable for the
  ratio; 0 = the subject, other people / animals / vehicles, and the sky). It is built by
  scripts/data/export_scale_anchor_masks.py from the subject mask and VIPE's instance
  segmentation of the source video; both are needed (VIPE misses some subjects, and the
  subject mask covers neither the sky nor other people),
* colour: `color` of the same npz, used only for a frame-0 sanity check.

First-release data has no scale_anchor_mask.png; then only the subject
(`masks/00000.png`) is excluded and the case gets a warning.

Generated-video data comes from the VIPE artifacts of the evaluation run
(`<vipe_out>/{depth,mask}/<case>.zip`); pixels VIPE segments there (instance label != 0) are
excluded as well, since a generated frame 0 is not an exact copy of the source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ANCHOR_MASK = "scale_anchor_mask.png"
# Below this many shared background pixels, ignore the generated run's segmentation.
MIN_BACKGROUND_PIXELS = 500
# Mean abs RGB difference (0-255) above which frame 0 is flagged. Generated first frames are
# not pixel copies of the source (median 4-25 across 12 methods on the 83 cases, max ~75),
# so only a gross mismatch, i.e. a different view, should trip it.
FRAME0_RGB_MAD_WARN = 60.0


def _first(iterator):
    for _, value in iterator:
        return value.numpy() if hasattr(value, "numpy") else np.asarray(value)
    raise ValueError("empty VIPE artifact")


def generated_frame0(vipe_out: Path, case: str) -> tuple[np.ndarray, np.ndarray]:
    """VIPE depth and instance mask (0 = background) of frame 0 of the generated video."""
    from vipe.utils.io import read_depth_artifacts, read_instance_artifacts

    depth = _first(read_depth_artifacts(vipe_out / "depth" / f"{case}.zip")).astype(np.float32)
    mask = _first(read_instance_artifacts(vipe_out / "mask" / f"{case}.zip"))
    return depth, mask


def reference_frame0(dataset_root: Path, track: str) -> dict:
    """Released reference for source frame 0.

    Returns `depth` (point-map z), `background` (bool, from scale_anchor_mask.png), `color`
    (RGB 0-255) and `anchor_mask` (False when the dataset lacks scale_anchor_mask.png and
    `background` is just "not the subject").
    """
    import cv2

    root = Path(dataset_root) / "tracks" / track
    npz = np.load(root / "pointcloud" / "00000" / "foreground_1_view.npz")
    depth = np.asarray(npz["foreground_pointmap"][..., 2], dtype=np.float32)
    color = np.asarray(npz["color"], dtype=np.float32)
    if color.max() <= 1.0:
        color = color * 255.0

    anchor_mask = (root / ANCHOR_MASK).exists()
    path = root / ANCHOR_MASK if anchor_mask else root / "masks" / "00000.png"
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != depth.shape:
        mask = cv2.resize(mask, depth.shape[::-1], interpolation=cv2.INTER_NEAREST)
    background = mask > 127 if anchor_mask else mask <= 127
    return {"depth": depth, "background": background, "color": color, "anchor_mask": anchor_mask}


def frame0_scale(
    depth_gen: np.ndarray,
    mask_gen: np.ndarray,
    depth_ref: np.ndarray,
    background_ref: np.ndarray,
) -> dict:
    """Ruler ratio of the two VIPE runs: median generated / reference depth on shared background.

    Pixels used: finite positive depth in both runs, background in the reference
    (scale_anchor_mask.png) and background (instance label 0) in the generated run. When fewer
    than MIN_BACKGROUND_PIXELS remain, the generated run's segmentation is ignored.
    """
    import cv2

    if (
        depth_gen.shape != depth_ref.shape
    ):  # VIPE runs on the native video size; the benchmark is 832x480
        depth_gen = cv2.resize(depth_gen, depth_ref.shape[::-1], interpolation=cv2.INTER_NEAREST)
        mask_gen = cv2.resize(mask_gen, depth_ref.shape[::-1], interpolation=cv2.INTER_NEAREST)
    valid = np.isfinite(depth_gen) & np.isfinite(depth_ref) & (depth_gen > 0) & (depth_ref > 0)
    px = valid & background_ref & (mask_gen == 0)
    fallback = int(px.sum()) < MIN_BACKGROUND_PIXELS
    if fallback:
        px = valid & background_ref
    if int(px.sum()) == 0:
        raise ValueError("no reference background pixel with valid depth in both VIPE runs")
    return {
        "scale": float(np.median(depth_gen[px] / depth_ref[px])),
        "n_pixels": int(px.sum()),
        "fallback": bool(fallback),
    }


def frame0_rgb_mad(pred_video: Path, color_ref: np.ndarray) -> float | None:
    """Mean abs RGB difference (0-255) of generated vs source frame 0 (sanity check only)."""
    import cv2

    cap = cv2.VideoCapture(str(pred_video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if frame.shape[:2] != color_ref.shape[:2]:
        frame = cv2.resize(frame, color_ref.shape[1::-1], interpolation=cv2.INTER_AREA)
    return float(np.abs(frame.astype(np.float32) - color_ref).mean())


def anchored_trans_errors(rel_gen: np.ndarray, rel_target: np.ndarray, scale: float) -> np.ndarray:
    """Per-frame || t_gen / scale - t_target || for frame-0-relative c2w poses (N, 4, 4)."""
    return np.linalg.norm(rel_gen[:, :3, 3] / scale - rel_target[:, :3, 3], axis=-1)


def anchor_report(
    *,
    vipe_out: Path,
    case: str,
    dataset_root: Path,
    track: str,
    pred_video: Path,
    rel_gen: np.ndarray,
    rel_target: np.ndarray,
) -> dict:
    """What the camera-pose summary records for the anchored TransErr: errors, ruler, checks."""
    depth_gen, mask_gen = generated_frame0(vipe_out, case)
    ref = reference_frame0(dataset_root, track)
    ruler = frame0_scale(depth_gen, mask_gen, ref["depth"], ref["background"])
    errs = anchored_trans_errors(rel_gen, rel_target, ruler["scale"])
    mad = frame0_rgb_mad(pred_video, ref["color"])
    warnings = []
    if not ref["anchor_mask"]:
        warnings.append(
            f"no tracks/{track}/{ANCHOR_MASK} (first-release data): only the subject is "
            "excluded, so sky and other people count as background"
        )
    if ruler["fallback"]:
        warnings.append(
            f"fewer than {MIN_BACKGROUND_PIXELS} frame-0 pixels are background in both runs; "
            "ignored the generated run's segmentation"
        )
    if mad is not None and mad > FRAME0_RGB_MAD_WARN:
        warnings.append(
            f"generated frame 0 differs from the source frame 0 "
            f"(RGB MAD {mad:.1f} > {FRAME0_RGB_MAD_WARN}); "
            "the scale anchor assumes both show the same view"
        )
    return {
        "trans_err_per_frame": errs.tolist(),
        "trans_err_mean": float(errs.mean()),
        "trans_err_sum": float(errs.sum()),
        "frame0_scale": ruler["scale"],
        "frame0_scale_pixels": ruler["n_pixels"],
        "frame0_scale_fallback": ruler["fallback"],
        "frame0_rgb_mad": mad,
        "warnings": warnings,
    }
