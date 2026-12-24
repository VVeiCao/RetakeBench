#!/usr/bin/env python3
"""Turn evaluation runs into the RetakeBench results table.

    python scripts/summarize_results.py outputs/eval/my_method [outputs/eval/other ...]

Reads, for every case of every run, <run>/metrics/<case>/camera_pose_metrics/noopt/<method>/summary.json
and <run>/metrics/<case>/object_metrics/cascade/<method>/summary.json, and averages the per-case values
over cases, as in the paper (RotErr: per-frame angle averaged over frames, in degrees):

  RotErr ↓  TransErr ↓  D ↑  R ↑  cMaskIoU ↑  R·cMaskIoU ↑

Each run gets results.md, results.json and per_case.csv; with several runs one table is printed for all.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

N_CASES = 83
COLUMNS = [  # (name, key in the per-case record, format, lower is better)
    ("RotErr", "rot_err", "{:.2f}", True),
    ("TransErr", "trans_err", "{:.3f}", True),
    ("D", "D", "{:.3f}", False),
    ("R", "R", "{:.3f}", False),
    ("cMaskIoU", "cIoU", "{:.3f}", False),
    ("R·cMaskIoU", "R_cIoU", "{:.3f}", False),
]


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def per_case(run: Path) -> dict[str, dict[str, dict]]:
    """{method: {case: record}}"""
    out: dict[str, dict[str, dict]] = {}
    for case_dir in sorted((run / "metrics").glob("*")):
        for p in case_dir.glob("camera_pose_metrics/noopt/*/summary.json"):
            s = load(p)
            rec = out.setdefault(p.parent.name, {}).setdefault(case_dir.name, {})
            rec["rot_err"] = math.degrees(sum(s["rot_err_rad_per_frame"]) / len(s["rot_err_rad_per_frame"]))
            rec["trans_err"] = s.get("trans_err_mean")
            rec["trans_err_raw"] = s.get("trans_err_raw_mean")
        for p in case_dir.glob("object_metrics/cascade/*/summary.json"):
            s = load(p)
            rec = out.setdefault(p.parent.name, {}).setdefault(case_dir.name, {})
            rec.update(D=s["detection_mean"], R=s["recognition_mean"], cIoU=s["cond_mask_iou_mean"],
                       R_cIoU=s["r_mask_iou_mean"], judge=bool(s.get("recognition_enabled")))
    return out


def mean(values: list) -> float | None:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else None


def summarize(run: Path) -> list[dict]:
    rows = []
    cases = per_case(run)
    for method, recs in sorted(cases.items()):
        row = {"method": method, "run": str(run), "cases": len(recs),
               "judge": all(r.get("judge", False) for r in recs.values() if "D" in r)}
        for name, key, _, _ in COLUMNS:
            vals = [r.get(key) for r in recs.values()]
            row[name] = mean(vals)
            row[f"{name}_cases"] = sum(v is not None for v in vals)
        rows.append(row)
        with open(run / "per_case.csv" if len(cases) == 1 else run / f"per_case_{method}.csv", "w",
                  newline="") as f:
            keys = ["case"] + [k for _, k, _, _ in COLUMNS] + ["trans_err_raw"]
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for case, r in sorted(recs.items()):
                w.writerow({"case": case, **r})
    return rows


def table(rows: list[dict]) -> str:
    head = "| Method | Cases | " + " | ".join(f"{n} {'↓' if lo else '↑'}" for n, _, _, lo in COLUMNS) + " |"
    lines = [head, "|---|:-:|" + ":-:|" * len(COLUMNS)]
    for r in rows:
        cells = [fmt.format(r[n]) if r[n] is not None else "–" for n, _, fmt, _ in COLUMNS]
        lines.append(f"| {r['method']} | {r['cases']} | " + " | ".join(cells) + " |")
    notes = []
    if any(r["cases"] != N_CASES for r in rows):
        notes.append(f"Only the full set of {N_CASES} cases is comparable with the paper.")
    if any(not r["judge"] for r in rows if r["D"] is not None):
        notes.append("Some runs have no recognition judge: R counts every detected frame as recognized, "
                     "so R, cMaskIoU and R·cMaskIoU are not comparable with the paper.")
    return "\n".join(lines + ([""] + notes if notes else []))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="output folders of scripts/evaluate.py")
    args = ap.parse_args()
    all_rows = []
    for run in args.runs:
        rows = summarize(run)
        if not rows:
            print(f"[warn] no metrics found under {run}/metrics")
            continue
        (run / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        (run / "results.md").write_text(table(rows) + "\n")
        all_rows += rows
    if all_rows:
        print(table(all_rows))


if __name__ == "__main__":
    main()
