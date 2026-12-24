"""Target camera trajectories, in the released units or in approximate metres.

The released reconstruction (point clouds, cameras, trajectories) is in VIPE-LyRA units, which are
not metres. Methods that read camera translations as metres must convert them with the
benchmark's per-track factor (data/metric_scale_moge2.json; see
scripts/data/estimate_metric_scale.py). Use the same factor for every such method.

    from retakebench.trajectory import load_target_c2w
    # (45, 4, 4) OpenCV camera-to-world, translations in approximate metres
    c2w = load_target_c2w("data/retakebench", track, trajectory, metric=True)

Depths or points used together with metric cameras must be multiplied by the same factor
(metric_scale(track)). Methods that render the released geometry along the released cameras need
no conversion: a common scale does not change what they render.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np

METRIC_SCALES = Path(__file__).with_name("data") / "metric_scale_moge2.json"


@cache
def _scales(path: str) -> dict[str, float]:
    return json.loads(Path(path).read_text())["tracks"]


def metric_scale(track: str, path: Path = METRIC_SCALES) -> float:
    """Factor that converts this track's released units to approximate metres."""
    scales = _scales(str(path))
    if track not in scales:
        raise KeyError(f"no metric scale for track {track!r} in {path}")
    return float(scales[track])


def load_target_c2w(
    dataset_root: str | Path,
    track: str,
    trajectory: str,
    *,
    metric: bool = False,
    scales_path: Path = METRIC_SCALES,
) -> np.ndarray:
    """Per-frame target camera-to-world poses (N, 4, 4), OpenCV axes, from `camera_path`.

    With metric=True the translations are multiplied by metric_scale(track), a similarity
    transform: rotations and orbit angles are unchanged.
    """
    path = Path(dataset_root) / "tracks" / track / "redirected" / trajectory / "trajectory.json"
    camera_path = json.loads(path.read_text())["camera_path"]
    c2w = np.zeros((len(camera_path), 4, 4))
    for i, entry in enumerate(camera_path):
        w2c = np.eye(4)
        w2c[:3, :] = np.asarray(entry["extrinsic"], dtype=np.float64)[:3]
        c2w[i] = np.linalg.inv(w2c)
    if metric:
        c2w[:, :3, 3] *= metric_scale(track, scales_path)
    return c2w


def load_target_intrinsics(dataset_root: str | Path, track: str, trajectory: str) -> np.ndarray:
    """Per-frame 3x3 intrinsics (pixels) of the target cameras, from `camera_path`."""
    path = Path(dataset_root) / "tracks" / track / "redirected" / trajectory / "trajectory.json"
    return np.stack(
        [
            np.asarray(e["intrinsic"], dtype=np.float64).reshape(3, 3)
            for e in json.loads(path.read_text())["camera_path"]
        ]
    )
