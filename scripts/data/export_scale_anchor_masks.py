#!/usr/bin/env python3
"""Build the frame-0 scale-anchor mask of every track (used by TransErr).

    tracks/<track>/scale_anchor_mask.png
        832x480, uint8, one per track, source frame 0.
        255 = static background: the pixels whose depth ratio sets the TransErr ruler factor.
        0   = excluded: the subject, every other person / animal / vehicle / ..., and the sky.

The excluded set is the union of
  * the subject:   tracks/<track>/masks/00000.png (released subject mask), and
  * every instance VIPE segmented on frame 0 of the source reconstruction, sky included:
    prepared/<track>/_vipe_output/mask/<name>.zip (00000.png, label 0 = background) and
    <name>.txt (label: phrase).
Both are needed. VIPE misses some subjects (six robots), and the subject mask covers neither
other people nor the sky. The sky has no usable depth, and VIPE on a generated video does
not reliably label it again, so it must be excluded on the reference side.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

MASK_NAME = "scale_anchor_mask.png"


def vipe_frame0(prepared_dir: Path) -> tuple[np.ndarray, dict[int, str]]:
    """Frame-0 instance label map (0 = background) and {label: phrase} of the source VIPE run."""
    mask_dir = prepared_dir / "_vipe_output" / "mask"
    zips = sorted(mask_dir.glob("*.zip"))
    if len(zips) != 1:
        raise FileNotFoundError(f"expected one VIPE instance-mask zip in {mask_dir}, found {zips}")
    with zipfile.ZipFile(zips[0]) as z:
        name = min(n for n in z.namelist() if n.endswith(".png"))
        labels = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_UNCHANGED)
    if labels is None or labels.ndim != 2:
        raise ValueError(f"{zips[0]}:{name} is not a single-channel label map")
    phrases = {}
    for line in zips[0].with_suffix(".txt").read_text().splitlines():
        if ":" in line:
            label, phrase = line.split(":", 1)
            phrases[int(label)] = phrase.strip().lower()
    return labels, phrases


def build_mask(subject_png: Path, prepared_dir: Path) -> tuple[np.ndarray, dict]:
    """scale_anchor_mask.png content (255 = background) and per-class area fractions."""
    subject = cv2.imread(str(subject_png), cv2.IMREAD_GRAYSCALE)
    if subject is None:
        raise FileNotFoundError(subject_png)
    subject = subject > 127
    instances, phrases = vipe_frame0(prepared_dir)
    if instances.shape != subject.shape:
        instances = cv2.resize(instances, subject.shape[::-1], interpolation=cv2.INTER_NEAREST)
    background = ~subject & (instances == 0)
    sky = np.isin(instances, [k for k, v in phrases.items() if v == "sky"])
    stats = {
        "background": float(background.mean()),
        "subject": float(subject.mean()),
        "sky": float((sky & ~subject).mean()),
        "other_instances": float(((instances != 0) & ~sky & ~subject).mean()),
        "vipe_misses_subject": bool((instances[subject] == 0).mean() > 0.5),
    }
    return np.where(background, 255, 0).astype(np.uint8), stats


def write_mask(track_dir: Path, prepared_dir: Path) -> dict:
    """Write <track_dir>/scale_anchor_mask.png from <track_dir>/masks/00000.png; return stats."""
    mask, stats = build_mask(track_dir / "masks" / "00000.png", prepared_dir)
    if not cv2.imwrite(str(track_dir / MASK_NAME), mask):
        raise OSError(f"could not write {track_dir / MASK_NAME}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/retakebench/tracks"),
        help="Tracks root holding <track>/masks/00000.png.",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=Path("reconstruction/retakebench/outputs/prepared_vipe_lyra_noopt"),
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Where <track>/scale_anchor_mask.png goes. Defaults to --dataset-root.",
    )
    parser.add_argument(
        "--track-list",
        type=Path,
        default=None,
        help="One track per line. Defaults to the folders in --dataset-root.",
    )
    parser.add_argument("--stats", type=Path, default=None, help="Optional per-track JSON report.")
    args = parser.parse_args()

    out_root = args.out_root or args.dataset_root
    if args.track_list is not None:
        tracks = [t.strip() for t in args.track_list.read_text().splitlines() if t.strip()]
    else:
        tracks = sorted(p.name for p in args.dataset_root.iterdir() if p.is_dir())
    report = {}
    for track in tracks:
        if out_root == args.dataset_root:
            stats = write_mask(args.dataset_root / track, args.prepared_root / track)
        else:
            mask, stats = build_mask(
                args.dataset_root / track / "masks" / "00000.png", args.prepared_root / track
            )
            (out_root / track).mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(out_root / track / MASK_NAME), mask):
                raise OSError(f"could not write {out_root / track / MASK_NAME}")
        report[track] = stats
        print(
            f"[scale_anchor_mask] {track}: background {100 * stats['background']:.1f}% "
            f"(sky {100 * stats['sky']:.1f}%, other instances "
            f"{100 * stats['other_instances']:.1f}%)"
        )
    if args.stats is not None:
        args.stats.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[ok] tracks={len(tracks)} -> {out_root}")


if __name__ == "__main__":
    main()
