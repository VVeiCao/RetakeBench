# Metrics

RetakeBench scores each generated video against the case's target camera path and pseudo
ground-truth target mask. CLIP, FID/FVD and VBench are not computed here.

## Camera accuracy

![camera accuracy](../assets/metrics_camera.gif)

ViPE recovers the camera path of the generated video. Both paths are expressed relative to their
first frame, which is why the generated video must start at the source view.

- **RotErr** (degrees, ↓): angle between generated and target rotation, averaged over frames.
- **TransErr** (↓): distance between generated and target camera positions, averaged over frames,
  in the units of the released reconstruction. The two ViPE runs (on the source video when the
  dataset was built, on the generated video now) fix their scale from a monocular depth prior, so
  their rulers differ by 10–25%. Frame 0 shows the same view in both videos, so the evaluator
  divides the generated translations by the median ratio of the two runs' frame-0 depths on static
  background (white in `scale_anchor_mask.png`: not the subject, other people, animals or vehicles,
  or the sky). Unlike a Sim(3) fit, this factor does not depend on the trajectory, so a camera that
  moves too little is still penalised.
- **TransErr-raw**: the same distance without the ruler factor (first release), kept in the
  per-case files for comparison.

## Object fidelity

![object fidelity](../assets/metrics_object.gif)

SAM 3 segments the subject in every generated frame, seeded from the first frame. On frames where
the pseudo ground-truth target mask contains the subject:

- **D** (↑): the subject is detected.
- **R** (↑): the subject is detected and the recognition judge (Qwen3-VL-32B-Instruct in 4-bit,
  prompt v12 in `metrics/object_metrics/recognition/prompts_v12.py`, bounding-box crops, all 45
  frames) finds it intact and recognizable.
- **cMaskIoU** (↑): mask IoU with the pseudo ground-truth mask, averaged over recognized frames.
- **R·cMaskIoU** (↑): mask IoU averaged over all frames, with frames that are not recognized
  counted as zero.

With `--no-judge` every detected frame counts as recognized, so R, cMaskIoU and R·cMaskIoU are not
comparable with the paper.

## Aggregation and output files

Every metric is computed per case and then averaged over cases. `scripts/evaluate.py --out <run>`
writes

```text
<run>/
  results.md, results.json        mean over cases, one row per method
  per_case.csv                    one row per case
  masks/seeded_from_pt_box/<method>/<case>.mp4        generated-video subject masks
  recognition/scores_<case>.json                      judge verdict per frame
  metrics/<case>/camera_pose_metrics/noopt/<method>/summary.json
  metrics/<case>/object_metrics/cascade/<method>/{summary.json, per_frame.csv}
```

Camera `summary.json` keys: `rot_err_*`, `trans_err_*`, `trans_err_raw_*`, `frame0_scale` (the
ruler factor) with `frame0_scale_pixels` and `frame0_scale_fallback`, `frame0_rgb_mad` (mean
absolute RGB difference between generated and source frame 0) and `warnings`, for example a
generated frame 0 that does not show the source view.
