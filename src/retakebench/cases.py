"""Benchmark cases and the inputs a video model gets for each of them.

    from retakebench.cases import load_cases

    for case in load_cases("data/retakebench"):
        video = my_model(case.source_frames, case.target_c2w(), case.target_intrinsics(), case.prompt)
        save(video, f"my_method/videos/{case.output_name}")

Each case is one source clip (45 frames, 832x480, 15 fps) and one target camera path. Cameras are
OpenCV camera-to-world matrices in the coordinate frame of the first source camera, so the target
path starts at the source view (frame 0 is the identity) and the generated video must start there too.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retakebench.frames import frame_paths
from retakebench.trajectory import load_target_c2w, load_target_intrinsics, metric_scale


@dataclass(frozen=True)
class Case:
    track: str
    trajectory: str
    dataset_root: Path
    source_root: Path | None = None

    @property
    def name(self) -> str:
        """Case name used for file names: <track>_<trajectory>."""
        return f"{self.track}_{self.trajectory}"

    @property
    def output_name(self) -> str:
        """File name the evaluation expects for the generated video."""
        return f"{self.name}.mp4"

    @property
    def case_dir(self) -> Path:
        return self.dataset_root / "tracks" / self.track / "redirected" / self.trajectory

    @property
    def source_frames(self) -> Path | None:
        """Folder with the source clip as PNG frames: <dataset_root>/tracks/<track>/frames, or under
        source_root if given. retakebench.frames.encode_video turns it into a lossless video."""
        roots = [self.dataset_root]
        if self.source_root is not None:
            roots.insert(0, self.source_root)
        for root in roots:
            path = root / "tracks" / self.track / "frames"
            if frame_paths(path):
                return path
        return None

    @property
    def source_masks(self) -> Path:
        """Folder with the source subject masks as PNG frames (255 = subject)."""
        return self.dataset_root / "tracks" / self.track / "masks"

    @property
    def prompt(self) -> str:
        return (self.case_dir / "prompt.txt").read_text().strip()

    def target_c2w(self, metric: bool = False) -> np.ndarray:
        """(45, 4, 4) target camera-to-world poses. metric=True: translations in approximate metres."""
        return load_target_c2w(self.dataset_root, self.track, self.trajectory, metric=metric)

    def target_intrinsics(self) -> np.ndarray:
        """(45, 3, 3) target intrinsics in pixels at 832x480."""
        return load_target_intrinsics(self.dataset_root, self.track, self.trajectory)

    def metric_scale(self) -> float:
        """Factor from the released units to approximate metres (see docs/data.md, Metric scale)."""
        return metric_scale(self.track)


def load_cases(dataset_root: str | Path = "data/retakebench",
               source_root: str | Path | None = None) -> list[Case]:
    """The cases of <dataset_root>/cases.jsonl whose files are present, in file order.

    All 83 after a full download; fewer if only some tracks were downloaded.
    """
    dataset_root = Path(dataset_root)
    source_root = Path(source_root) if source_root is not None else None
    cases = []
    for line in (dataset_root / "cases.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            case = Case(row["track"], row["trajectory"], dataset_root, source_root)
            if case.case_dir.is_dir():
                cases.append(case)
    return cases
