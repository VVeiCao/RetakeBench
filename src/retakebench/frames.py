"""Clips and masks are PNG frames (tracks/<track>/frames/00000.png ...); these helpers list, encode and write them.

Encode a clip only when a model or tool needs a video file, and losslessly for model inputs: compressing
the source changes the results (see docs/data.md, Source frames).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def frame_paths(frames_dir: str | Path) -> list[Path]:
    """PNG frames of a folder in file-name order."""
    return sorted(p for p in Path(frames_dir).glob("*.png") if not p.name.startswith("."))


def ffmpeg_bin() -> str:
    beside_python = Path(sys.executable).parent / "ffmpeg"
    if beside_python.exists():
        return str(beside_python)
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        raise RuntimeError("ffmpeg not found; install it or `pip install imageio-ffmpeg`") from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_video(frames_dir: str | Path, out_path: str | Path, fps: float = 15, *, lossless: bool = True) -> Path:
    """Encode frames 00000.png, 00001.png, ... to an H.264 video.

    lossless=True stores RGB without loss (libx264rgb, crf 0): OpenCV, decord and PyAV decode the exact PNG
    pixels. lossless=False writes a yuv420p video that every player can show.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    codec = (["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"] if lossless
             else ["-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p"])
    cmd = [ffmpeg_bin(), "-y", "-loglevel", "error", "-framerate", str(fps),
           "-i", str(Path(frames_dir) / "%05d.png"), *codec, str(out_path)]
    subprocess.run(cmd, check=True)
    return out_path


def video_to_frames(video: str | Path, out_dir: str | Path, *, mask: bool = False) -> int:
    """Write a video as 00000.png, 00001.png, ...; mask=True writes binary masks (0/255). Returns the count."""
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mask:
            frame = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) > 127).astype("uint8") * 255
        cv2.imwrite(str(out_dir / f"{n:05d}.png"), frame)
        n += 1
    cap.release()
    if n == 0:
        raise RuntimeError(f"no frames in {video}")
    return n
