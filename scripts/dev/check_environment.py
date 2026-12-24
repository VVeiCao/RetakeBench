#!/usr/bin/env python3
"""Check RetakeBench runtime environments."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import shutil
import sys


PROFILES = {
    # retakebench: data, inputs, SAM 3 masks, recognition judge, object metrics, viewer
    "main": ["numpy", "cv2", "tqdm", "yt_dlp", "trimesh", "viser", "retakebench", "torch", "imageio_ffmpeg",
             "sam3", "sam3.model_builder", "transformers", "accelerate", "bitsandbytes"],
    # retakebench-recon: ViPE camera recovery, building new cases
    "reconstruction": ["torch", "cv2", "open3d", "sgm", "diffsynth", "vipe", "moge"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="main",
        help="Environment profile to check.",
    )
    return parser.parse_args()


def check_modules(modules: list[str]) -> None:
    for module in modules:
        imported = importlib.import_module(module)
        version = getattr(imported, "__version__", "unknown")
        print(f"{module}: {version}")


def main() -> None:
    args = parse_args()
    print(f"python: {sys.executable}")
    print(f"profile: {args.profile}")
    check_modules(PROFILES[args.profile])
    if args.profile == "main":
        import torch
        from transformers import Qwen3VLForConditionalGeneration  # noqa: F401  (the recognition judge)

        print(f"cuda available: {torch.cuda.is_available()}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        candidate = Path(sys.executable).resolve().parent / "ffmpeg"
        if candidate.exists():
            ffmpeg = str(candidate)
    if not ffmpeg and args.profile == "main":
        imageio_ffmpeg = importlib.import_module("imageio_ffmpeg")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")
    print(f"ffmpeg: {ffmpeg}")


if __name__ == "__main__":
    main()
