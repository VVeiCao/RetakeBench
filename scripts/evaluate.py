#!/usr/bin/env python3
"""Evaluate one method's generated videos with the RetakeBench metrics.

    python scripts/evaluate.py --videos outputs/predictions/my_method/videos

Videos are named <track>_<trajectory>.mp4 (see scripts/prepare_inputs.py). Steps, each a separate
process, all written under --out (default outputs/eval/<method>):

  1. masks        SAM 3 segments the subject in every generated frame         retakebench
  2. recognition  Qwen3-VL-32B (4-bit) judges whether the subject is intact   retakebench
  3. object       D, R, cMaskIoU, R·cMaskIoU against the pseudo-GT target mask retakebench
  4. camera       ViPE recovers the camera path; RotErr and TransErr           retakebench-recon
  5. results      results.md / results.json / per_case.csv                    retakebench

The environments are found and used automatically: started from any other Python, the script
re-runs itself in retakebench, and the camera step calls retakebench-recon's Python directly.

A rerun with the same --out skips finished cases, so an interrupted run can simply be restarted.
--gpus 0,1,2,3 (or all) runs one process per GPU and then writes the results.

Every video must have 45 frames, one per target camera. Videos of another size are scaled to 832x480
first (ffmpeg, x264 crf 18), as the paper did for Gen3C's 1280x704 output.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
from env_utils import RECON_ENV, tool_python, use_env  # noqa: E402

METRICS = ROOT / "metrics"
JUDGE_ARGS = ["--version", "v12", "--model-id", "Qwen/Qwen3-VL-32B-Instruct", "--crop-mode", "bbox",
              "--load-in-4bit", "--n-frames", "45"]
N_FRAMES, SIZE = 45, (832, 480)


def run(cmd: list, *, cwd: Path | None = None, env: dict | None = None) -> None:
    cmd = [str(c) for c in cmd]
    print("\n$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def video_format(path: Path) -> tuple[int, int, int]:
    """(frames, width, height); frames counted by decoding when the header disagrees with N_FRAMES."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    n, w, h = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH,
                                         cv2.CAP_PROP_FRAME_HEIGHT))
    if n != N_FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        n = 0
        while cap.grab():
            n += 1
    cap.release()
    return n, w, h


def scale_to_benchmark(src: Path, dst: Path) -> None:
    """src -> dst at 832x480, every frame kept (same ffmpeg scaling as the paper's Gen3C videos)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
                    "-vf", f"scale={SIZE[0]}:{SIZE[1]},setpts=N/(15*TB)", "-r", "15", "-c:v", "libx264",
                    "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(tmp)], check=True)
    if video_format(tmp) != (N_FRAMES, *SIZE):
        tmp.unlink()
        sys.exit(f"scaling {src} to {SIZE[0]}x{SIZE[1]} did not keep its {N_FRAMES} frames")
    tmp.replace(dst)


def find_cases(videos: Path, dataset_root: Path, only: list[str]) -> tuple[list[tuple[str, str, Path]], dict]:
    """[(track, trajectory, video)] for the videos that match a dataset case, and {video: (w, h)} for the
    videos that have to be scaled to 832x480. Stops on videos without 45 frames."""
    known = {}
    for line in (dataset_root / "cases.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            known[f"{row['track']}_{row['trajectory']}"] = (row["track"], row["trajectory"])
    files = sorted(videos.glob("*.mp4"))
    unknown = [p.name for p in files if p.stem not in known]
    if unknown:
        sys.exit(f"{len(unknown)} video(s) do not match a case in {dataset_root}/cases.jsonl, "
                 f"e.g. {unknown[0]}. Name them <track>_<trajectory>.mp4.")
    only = {c.removesuffix(".mp4").replace("__", "_") for c in only}  # also the "case" ids of cases.jsonl
    cases = [(*known[p.stem], p) for p in files if not only or p.stem in only]
    if not cases:
        sys.exit(f"no matching .mp4 in {videos}")
    if len(cases) < len(known) and not only:
        print(f"[warn] {len(cases)} of {len(known)} cases have a video; the rest are not evaluated")
    wrong_length, resize = [], {}
    for _, _, p in cases:
        n, w, h = video_format(p)
        if n != N_FRAMES:
            wrong_length.append(f"{p.name}: {n} frames")
        elif (w, h) != SIZE:
            resize[p] = (w, h)
    if wrong_length:
        sys.exit(f"{len(wrong_length)} video(s) do not have {N_FRAMES} frames, e.g. {wrong_length[0]}.\n"
                 f"Each video needs exactly one frame per target camera (target_c2w[0] .. target_c2w[{N_FRAMES - 1}],"
                 f" starting at the source view).")
    if resize:
        p, (w, h) = next(iter(resize.items()))
        print(f"[fix] {len(resize)} video(s) are not {SIZE[0]}x{SIZE[1]} (e.g. {p.name}: {w}x{h}); "
              f"they are scaled to {SIZE[0]}x{SIZE[1]} before the metrics")
    return cases, resize


def visible_gpus() -> list[str]:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return [g.strip() for g in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                             text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def case_done(out: Path, key: str, method: str, steps: list[str]) -> bool:
    case = out / "metrics" / key
    return (("camera" not in steps or (case / "camera_pose_metrics" / "noopt" / method / "summary.json").exists())
            and ("object" not in steps or (case / "object_metrics" / "cascade" / method / "summary.json").exists()))


def run_on_gpus(args: argparse.Namespace, gpus: list[str], out: Path, method: str, keys: list[str]) -> None:
    """One evaluate.py process per GPU (--shard i/n, same --out); stops all of them if one fails."""
    n = len(gpus)
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--videos", str(args.videos.resolve()), "--dataset-root",
           str(args.dataset_root.resolve()), "--method", method, "--out", str(out), "--steps", *args.steps]
    for c in args.case:
        cmd += ["--case", c]
    if args.no_judge:
        cmd.append("--no-judge")
    for flag, value in (("--sam3-python", args.sam3_python), ("--vlm-python", args.vlm_python),
                        ("--recon-python", args.recon_python)):
        if value:
            cmd += [flag, value]
    procs = []
    for i, gpu in enumerate(gpus):
        log = logs / f"shard{i}of{n}_gpu{gpu}.log"
        procs.append((gpu, log, subprocess.Popen(cmd + ["--shard", f"{i}/{n}"], stdout=open(log, "w"),
                                                 stderr=subprocess.STDOUT,
                                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})))
    print(f"[eval] {method}: {len(keys)} cases on GPUs {','.join(gpus)} -> {out}\n       logs: {logs}", flush=True)
    last = -1
    try:
        while True:
            codes = [p.poll() for _, _, p in procs]
            failed = [(gpu, log) for (gpu, log, _), code in zip(procs, codes) if code not in (None, 0)]
            if failed:
                for _, _, p in procs:
                    if p.poll() is None:
                        p.terminate()
                gpu, log = failed[0]
                tail = "\n  ".join(log.read_text(errors="replace").splitlines()[-15:])
                sys.exit(f"[error] the process on GPU {gpu} failed ({log}):\n  {tail}\n"
                         "Fix it and run the same command again; finished cases are kept.")
            done = sum(case_done(out, k, method, args.steps) for k in keys)
            if done != last:
                print(f"[eval] {done}/{len(keys)} cases done", flush=True)
                last = done
            if all(code == 0 for code in codes):
                return
            time.sleep(30)
    except KeyboardInterrupt:
        for _, _, p in procs:
            p.terminate()
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--videos", type=Path, required=True, help="folder of <track>_<trajectory>.mp4")
    ap.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "retakebench")
    ap.add_argument("--method", help="name in the results (default: folder name above videos/)")
    ap.add_argument("--out", type=Path, help="output folder (default: outputs/eval/<method>)")
    ap.add_argument("--case", action="append", default=[], help="evaluate only this case (repeatable)")
    ap.add_argument("--gpus", help="GPUs to use, e.g. 0,1,2,3 or all: one process per GPU (default: one process)")
    ap.add_argument("--shard", default="0/1", help="i/n: evaluate every n-th case starting at i")
    ap.add_argument("--steps", nargs="+", default=["object", "camera"], choices=["object", "camera"])
    ap.add_argument("--no-judge", action="store_true",
                    help="skip the recognition judge: R then counts every detected frame (not the paper)")
    ap.add_argument("--sam3-python", help="Python for SAM 3 and the object metrics (default: $SAM3_PY, else this one)")
    ap.add_argument("--vlm-python", help="Python for the recognition judge (default: $VLM_PY, else this one)")
    ap.add_argument("--recon-python", help="Python for ViPE (default: $RECON_PY, else conda env retakebench-recon)")
    args = ap.parse_args()

    # this process: retakebench, unless SAM 3 / the judge are pointed elsewhere
    sam3_py = args.sam3_python or os.environ.get("SAM3_PY")
    vlm_py = args.vlm_python or os.environ.get("VLM_PY")
    needs = ["cv2"]
    if "object" in args.steps:
        needs += [] if sam3_py else ["sam3"]
        needs += [] if vlm_py or args.no_judge else ["transformers", "bitsandbytes"]
    use_env(needs)
    sam3_py, vlm_py = sam3_py or sys.executable, vlm_py or sys.executable
    recon_py = None
    if "camera" in args.steps:
        recon_py = tool_python(args.recon_python, env_var="RECON_PY", env_name=RECON_ENV, needs=["torch", "vipe"],
                               purpose="the camera step (ViPE)")
    print(f"[env] masks, judge, object metrics: {sam3_py}" + (f" (judge: {vlm_py})" if vlm_py != sam3_py else ""))
    if recon_py:
        print(f"[env] camera (ViPE): {recon_py}")

    videos, dataset_root = args.videos.resolve(), args.dataset_root.resolve()
    method = args.method or (videos.parent.name if videos.name == "videos" else videos.name)
    out = (args.out or ROOT / "outputs" / "eval" / method).resolve()

    cases, resize = find_cases(videos, dataset_root, args.case)
    if args.gpus:
        if args.shard != "0/1":
            sys.exit("use either --gpus or --shard")
        gpus = visible_gpus() if args.gpus == "all" else [g.strip() for g in args.gpus.split(",") if g.strip()]
        if not gpus:
            sys.exit("no GPU found for --gpus all")
        gpus = gpus[:len(cases)]
        if len(gpus) > 1:
            run_on_gpus(args, gpus, out, method, [f"{t}__{j}" for t, j, _ in cases])
            run([sys.executable, ROOT / "scripts" / "summarize_results.py", out])
            print(f"\n[ok] results: {out / 'results.md'}")
            return
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
    shard, n_shards = (int(x) for x in args.shard.split("/"))
    cases = cases[shard::n_shards]
    print(f"[eval] {method}: {len(cases)} cases -> {out}")
    if not cases:
        return

    # internal layout used by the metric scripts: <staged>/<method>/videos/<track>__<trajectory>.mp4
    staged = out / "inputs" / (f"shard{shard}of{n_shards}" if n_shards > 1 else "all")
    keys = []
    for track, trajectory, video in cases:
        key = f"{track}__{trajectory}"
        if video in resize:
            scale_to_benchmark(video, staged / method / "videos" / f"{key}.mp4")
        else:
            link(video, staged / method / "videos" / f"{key}.mp4")
        keys.append(key)
    case_list = staged / "cases.jsonl"
    case_list.write_text("".join(json.dumps({"case": k}) + "\n" for k in keys))
    mask_root = out / "masks" / "seeded_from_pt_box"
    recognition = out / "recognition"

    if "object" in args.steps:
        run([sam3_py, ROOT / "scripts" / "metrics" / "extract_propagated_masks_sam3.py",
             "--metrics-root", METRICS, "--pred-root", staged, "--dataset-root", dataset_root,
             "--out-base", out / "masks", "--methods", method])
        todo = [k for k in keys if not (recognition / f"scores_{k}.json").exists()]
        if not args.no_judge and todo:
            todo_list = staged / "judge_cases.jsonl"
            todo_list.write_text("".join(json.dumps({"case": k}) + "\n" for k in todo))
            run([vlm_py, METRICS / "object_metrics" / "recognition" / "eval_recognition.py", *JUDGE_ARGS,
                 "--methods", method, "--video-root", staged, "--mask-root", mask_root,
                 "--cases", todo_list, "--out-dir", recognition],
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})

    seed_env = {**os.environ, "VIPE_NO_OPT_INTR": "1", "RETAKEBENCH_METRIC_SEED": "0", "PYTHONHASHSEED": "0",
                "RETAKEBENCH_VIPE_ROOT": str(ROOT / "third_party" / "vipe")}
    for i, key in enumerate(keys, 1):
        track, trajectory = key.split("__", 1)
        case_out = out / "metrics" / key
        print(f"\n[{i}/{len(keys)}] {track}_{trajectory}")
        if "object" in args.steps:
            gt = case_out / "_gt" / "tracks" / track / "redirected" / trajectory / "mask.mp4"
            link(dataset_root / "tracks" / track / "redirected" / trajectory / "mask.mp4", gt)
            obj = case_out / "object_metrics"
            for name, script in (("detection", "detection/eval_detection.py"),
                                 ("localization", "localization/eval_localization.py")):
                script = METRICS / "object_metrics" / script
                run([sam3_py, script, "--pred_dir", mask_root / method, "--out_dir", obj / name / method,
                     "--dataset_root", case_out / "_gt", "--glob", f"{key}.mp4"], cwd=script.parent)
            cascade = METRICS / "object_metrics" / "overall" / "build_cascade.py"
            cmd = [sam3_py, cascade, "--detection_root", obj / "detection", "--localization_root",
                   obj / "localization", "--out_root", obj / "cascade", "--methods", method]
            if not args.no_judge:
                cmd += ["--recognition_cache", recognition]
            run(cmd, cwd=cascade.parent)
        cam = case_out / "camera_pose_metrics" / "noopt" / method
        if "camera" in args.steps and not (cam / "summary.json").exists():
            script = METRICS / "camera_pose_metrics" / "eval_camera_pose.py"
            run([recon_py, ROOT / "scripts" / "evaluation" / "run_seeded_metric.py", script,
                 "--pred_video", staged / method / "videos" / f"{key}.mp4", "--dataset_root", dataset_root,
                 "--output_dir", cam, "--keep_vipe_outputs"], cwd=script.parent, env=seed_env)

    if n_shards > 1:
        print(f"\n[ok] shard {shard}/{n_shards} done; when all shards are done run\n"
              f"     python scripts/summarize_results.py {out}")
        return
    run([sys.executable, ROOT / "scripts" / "summarize_results.py", out])
    print(f"\n[ok] results: {out / 'results.md'}")


if __name__ == "__main__":
    main()
