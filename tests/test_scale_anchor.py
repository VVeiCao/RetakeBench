"""Unit tests for the frame-0 scale anchor of TransErr (numpy only; no VIPE or GPU needed).

python -m pytest tests/test_scale_anchor.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metrics" / "camera_pose_metrics"))
from scale_anchor import (
    ANCHOR_MASK,
    MIN_BACKGROUND_PIXELS,
    anchored_trans_errors,
    frame0_scale,
    reference_frame0,
)


def _orbit(radius: float, n: int = 45, degrees: float = 120.0) -> np.ndarray:
    """Frame-0-relative c2w poses of an arc around a point `radius` in front of the camera."""
    poses = np.tile(np.eye(4), (n, 1, 1))
    for i, a in enumerate(np.radians(np.linspace(0.0, degrees, n))):
        poses[i, :3, :3] = [[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]
        poses[i, :3, 3] = [radius * np.sin(a), 0.0, radius * (1 - np.cos(a))]
    return poses


def test_ruler_mismatch_is_removed():
    target = _orbit(1.0)
    generated = _orbit(1.25)  # same path, measured by a ruler 1.25x longer
    raw = np.linalg.norm(generated[:, :3, 3] - target[:, :3, 3], axis=1).mean()
    assert raw > 0.1
    assert np.allclose(anchored_trans_errors(generated, target, 1.25), 0.0)


def test_under_translation_is_still_penalised():
    target = _orbit(1.0)
    generated = target.copy()
    generated[:, :3, 3] *= 0.5  # camera moved half as far; ruler identical (scale 1)
    err = anchored_trans_errors(generated, target, 1.0).mean()
    assert err > 0.2


def test_frame0_scale_uses_shared_background_only():
    rng = np.random.default_rng(0)
    ref = rng.uniform(1.0, 5.0, (48, 80)).astype(np.float32)
    gen = 1.3 * ref
    background = np.ones_like(ref, dtype=bool)
    background[10:30, 20:50] = False  # subject / sky in the reference anchor mask
    gen[~background] = 9.0 * ref[~background]  # must not influence the ratio
    mask_gen = np.zeros(ref.shape, np.uint8)
    mask_gen[0:5, :] = 2  # an instance in the generated run is excluded as well
    gen[0:5, :] = 7.0 * ref[0:5, :]
    r = frame0_scale(gen, mask_gen, ref, background)
    assert abs(r["scale"] - 1.3) < 1e-5
    assert not r["fallback"]
    assert r["n_pixels"] == background.sum() - 5 * 80


def test_frame0_scale_falls_back_to_reference_mask():
    ref = np.full((10, 10), 2.0, np.float32)
    gen = 2.0 * ref
    background = np.ones(ref.shape, bool)
    background[0, :] = False  # sky in the reference anchor mask
    gen[0, :] = 50.0
    mask_gen = np.full(ref.shape, 2, np.uint8)  # everything is an instance in the generated run
    r = frame0_scale(gen, mask_gen, ref, background)
    assert r["fallback"] and ref.size < MIN_BACKGROUND_PIXELS
    assert r["n_pixels"] == 90
    assert abs(r["scale"] - 2.0) < 1e-6


def test_reference_reads_anchor_mask_or_falls_back_to_subject():
    import cv2

    h, w = 48, 80
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "tracks" / "t"
        (root / "pointcloud" / "00000").mkdir(parents=True)
        (root / "masks").mkdir()
        np.savez(
            root / "pointcloud" / "00000" / "foreground_1_view.npz",
            foreground_pointmap=np.ones((h, w, 3), np.float32),
            color=np.zeros((h, w, 3), np.float32),
        )
        subject = np.zeros((h, w), np.uint8)
        subject[10:20, 10:20] = 255
        cv2.imwrite(str(root / "masks" / "00000.png"), subject)

        ref = reference_frame0(Path(tmp), "t")  # first-release data: subject only
        assert not ref["anchor_mask"] and (~ref["background"]).sum() == 100

        anchor = np.full((h, w), 255, np.uint8)
        anchor[10:20, 10:20] = 0  # subject
        anchor[0:5, :] = 0  # sky
        cv2.imwrite(str(root / ANCHOR_MASK), anchor)
        ref = reference_frame0(Path(tmp), "t")
        assert ref["anchor_mask"] and (~ref["background"]).sum() == 100 + 5 * w
