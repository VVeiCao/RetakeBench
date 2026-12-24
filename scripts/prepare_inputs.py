#!/usr/bin/env python3
"""Write the inputs of every benchmark case into one folder per case, for any video model.

    python scripts/prepare_inputs.py --dataset-root data/retakebench --out inputs

inputs/
  cases.jsonl                    one line per case (name, output_name and the paths below)
  <case>/
    source.mp4                   source clip, 45 frames, 832x480, 15 fps (symlink)
    source_mask.mp4              source foreground mask (symlink)
    prompt.txt                   text prompt
    target_c2w.npy               (45, 4, 4) target camera-to-world, OpenCV, released units
    target_c2w_metric.npy        (45, 4, 4) the same with translations in approximate metres
    target_intrinsics.npy        (45, 3, 3) pixels at 832x480
    cameras.json                 the three arrays above as JSON lists

Cameras live in the frame of the first source camera: frame 0 of the target path is the identity,
so the generated video starts at the source view. Save the result as
<method>/videos/<output_name>, 45 frames at 832x480, then run scripts/evaluate.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":  # run in the retakebench environment if this Python has no NumPy
    sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
    from env_utils import use_env

    use_env(["numpy"])
if importlib.util.find_spec("retakebench") is None:  # works without installing the package
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from retakebench.cases import load_cases  # noqa: E402


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-root", type=Path, default=Path("data/retakebench"))
    ap.add_argument("--source-root", type=Path,
                    help="other folder with tracks/<track>/video.mp4 (default: the dataset's own clips)")
    ap.add_argument("--out", type=Path, default=Path("inputs"))
    args = ap.parse_args()

    cases = load_cases(args.dataset_root, args.source_root)
    if not cases:
        sys.exit(f"no case of {args.dataset_root}/cases.jsonl is present; see README, Data")
    missing = [c.name for c in cases if c.source_video is None]
    if missing:
        sys.exit(f"{len(missing)} of {len(cases)} cases have no source video tracks/<track>/video.mp4 "
                 f"(e.g. {missing[0]}); see docs/data.md")

    args.out.mkdir(parents=True, exist_ok=True)
    rows, no_scale = [], []
    for case in cases:
        d = args.out / case.name
        d.mkdir(exist_ok=True)
        link(case.source_video, d / "source.mp4")
        link(case.source_mask_video, d / "source_mask.mp4")
        (d / "prompt.txt").write_text(case.prompt + "\n")
        c2w, K = case.target_c2w(), case.target_intrinsics()
        try:  # benchmark tracks only; new cases from scale-up have no metric factor
            scale, c2w_m = case.metric_scale(), case.target_c2w(metric=True)
            np.save(d / "target_c2w_metric.npy", c2w_m)
        except KeyError:
            scale, c2w_m = None, None
            no_scale.append(case.track)
        np.save(d / "target_c2w.npy", c2w)
        np.save(d / "target_intrinsics.npy", K)
        (d / "cameras.json").write_text(json.dumps({
            "convention": "OpenCV camera-to-world, frame of the first source camera",
            "target_c2w": c2w.tolist(), "target_c2w_metric": None if c2w_m is None else c2w_m.tolist(),
            "metric_scale": scale, "target_intrinsics": K.tolist()}) + "\n")
        rows.append({"name": case.name, "output_name": case.output_name, "track": case.track,
                     "trajectory": case.trajectory, "dir": str(d.resolve()), "prompt": case.prompt})
    (args.out / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"[ok] {len(rows)} cases -> {args.out}/<case>/ (list: {args.out / 'cases.jsonl'})")
    if no_scale:
        print(f"[note] no metric scale for {len(set(no_scale))} track(s) outside the benchmark "
              f"(e.g. {no_scale[0]}): target_c2w_metric.npy is not written for them")
    elif len(rows) < 83:
        print(f"[note] {len(rows)} of the 83 benchmark cases are downloaded")


if __name__ == "__main__":
    main()
