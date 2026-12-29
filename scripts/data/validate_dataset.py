#!/usr/bin/env python3
"""Check a local copy of the RetakeBench data (huggingface.co/datasets/vveicao/RetakeBench).

    python scripts/data/validate_dataset.py --dataset-root data/retakebench

Every case listed in cases.jsonl must have the files the benchmark reads (see docs/data.md), with
45 PNG frames at 832x480 for the clip and every mask, and a 45-frame camera path.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":  # run in the retakebench environment, whichever Python started this script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "evaluation"))
    from env_utils import use_env

    use_env(["cv2"])

import cv2  # noqa: E402

TRACK_FILES = ("scale_anchor_mask.png", "pointcloud/00000/foreground_1_view.npz")
TRACK_FRAMES = ("frames", "masks")
CASE_FILES = ("trajectory.json", "prompt.txt")
N_FRAMES, SIZE = 45, (832, 480)


def check_frames(folder: Path) -> list[str]:
    errors = []
    for i in range(N_FRAMES):
        path = folder / f"{i:05d}.png"
        image = cv2.imread(str(path)) if path.is_file() else None
        if image is None:
            errors.append(f"missing {path}")
        elif image.shape[1::-1] != SIZE:
            errors.append(f"{path}: {image.shape[1]}x{image.shape[0]}, expected {SIZE[0]}x{SIZE[1]}")
    return errors


def validate(root: Path, expected_cases: int | None) -> list[str]:
    cases_path = root / "cases.jsonl"
    if not cases_path.exists():
        return [f"missing {cases_path}"]
    rows = [json.loads(line) for line in cases_path.read_text().splitlines() if line.strip()]
    errors = []
    if not expected_cases:  # partial download: check the tracks that are present
        rows = [r for r in rows if (root / "tracks" / r["track"]).is_dir()]
    if expected_cases and len(rows) != expected_cases:
        errors.append(f"cases.jsonl lists {len(rows)} cases, expected {expected_cases}")
    for track in sorted({r["track"] for r in rows}):
        for rel in TRACK_FILES:
            path = root / "tracks" / track / rel
            if not path.is_file():
                errors.append(f"missing {path}")
        for rel in TRACK_FRAMES:
            errors += check_frames(root / "tracks" / track / rel)
    for r in rows:
        case_dir = root / "tracks" / r["track"] / "redirected" / r["trajectory"]
        for name in CASE_FILES:
            path = case_dir / name
            if not path.is_file():
                errors.append(f"missing {path}")
            elif name == "trajectory.json":
                n = len(json.loads(path.read_text())["camera_path"])
                if n != N_FRAMES:
                    errors.append(f"{path}: {n} cameras, expected {N_FRAMES}")
        errors += check_frames(case_dir / "masks")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-root", type=Path, default=Path("data/retakebench"))
    ap.add_argument("--expected-cases", type=int, help="default: 83, or 4 for sample/; 0 to skip (partial download)")
    args = ap.parse_args()
    if args.expected_cases is None:
        args.expected_cases = 4 if args.dataset_root.resolve().name == "sample" else 83
    errors = validate(args.dataset_root, args.expected_cases)
    if errors:
        print(f"[fail] {len(errors)} problem(s):")
        for error in errors[:50]:
            print(f"  - {error}")
        return 1
    print(f"[ok] {args.dataset_root} has every file the benchmark reads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
