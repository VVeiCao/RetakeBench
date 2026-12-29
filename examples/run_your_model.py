#!/usr/bin/env python3
"""Template: run a video model on every RetakeBench case and save the videos where the evaluation looks.

    python examples/run_your_model.py --dataset-root data/retakebench --out outputs/predictions/static_camera

Replace generate() with a call to your model. As shipped it returns the source clip unchanged, i.e. a
camera that never moves; that is a quick way to test the evaluation end to end, and a lower bound.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

# Runs in your model's own environment: the case loader needs only NumPy, so the retakebench
# package does not have to be installed there.
if importlib.util.find_spec("retakebench") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retakebench.cases import Case, load_cases  # noqa: E402
from retakebench.frames import encode_video  # noqa: E402


def generate(source_frames: Path, target_c2w: np.ndarray, target_K: np.ndarray, prompt: str,
             out_path: Path) -> None:
    """Write a 45-frame 832x480 video that replays the source along target_c2w.

    source_frames: folder with the source clip, 00000.png ... 00044.png. If your model reads a video,
    encode_video(source_frames, "source.mp4") makes a lossless one.
    target_c2w: (45, 4, 4) OpenCV camera-to-world in the frame of the first source camera
    (target_c2w[0] is the identity). Use case.target_c2w(metric=True) instead if your model
    reads translations as metres.
    """
    encode_video(source_frames, out_path, lossless=False)  # placeholder: static camera


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-root", type=Path, default=Path("data/retakebench"))
    ap.add_argument("--source-root", type=Path, help="default: the dataset's own source frames")
    ap.add_argument("--out", type=Path, required=True, help="<method>/videos is created inside")
    args = ap.parse_args()

    videos = args.out / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    cases: list[Case] = load_cases(args.dataset_root, args.source_root)
    for i, case in enumerate(cases, 1):
        if case.source_frames is None:
            raise SystemExit(f"no source frames for {case.name}; see docs/data.md")
        generate(case.source_frames, case.target_c2w(), case.target_intrinsics(), case.prompt,
                 videos / case.output_name)
        print(f"[{i}/{len(cases)}] {case.output_name}")
    print(f"[ok] {len(cases)} videos in {videos}")


if __name__ == "__main__":
    main()
