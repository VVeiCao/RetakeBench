# Scale Up With New Videos

Scale-up starts from a user-prepared source RGB video and a matching foreground
mask. Large-scale video search, downloading, and filtering are outside this
repo; for that stage, refer to
[Animal-in-Motion](https://github.com/briannlongzhao/Animal-in-Motion), then
bring the selected source video and source mask here.

## Inputs

You need:

- one source RGB clip with a single main foreground subject, as a folder of PNG frames
  (`--input-frames`, preferred) or a video (`--input-video`)
- one source foreground mask, as a directory of 45 PNG masks (`--mask-dir`) or a video (`--mask-video`)
- one target trajectory, specified by yaw/pitch/roll/scale

The source RGB and source mask are resized/sampled into a 45-frame 832x480
clip. Wan generates `generated_prompt.txt` from the source clip during the run,
and the packaged case stores it as `prompt.txt`.

## Environments

The two environments from the README (the script runs each stage in the right one), plus the
SV4D 2.0 and Wan2.2-VACE-Fun-A14B checkpoints (about 90 GB):

```bash
bash scripts/models/download_reconstruction_checkpoints.sh required
```

## Concrete Sample Command

This uses the bear clip of the benchmark:

```bash
SAMPLE_TRACK=data/retakebench/tracks/bear_NnAlfavy2us_003_001_seq1

python scripts/pipeline/run_scale_up_case.py \
  --case-name bear_sample_scaleup \
  --input-frames $SAMPLE_TRACK/frames \
  --source-intrinsics $SAMPLE_TRACK/pointcloud/00000/foreground_1_view.npz \
  --mask-dir $SAMPLE_TRACK/masks \
  --yaw 120 \
  --pitch 0 \
  --roll 0 \
  --scale 1 \
  --workspace outputs/scale_up/bear_sample_scaleup \
  --gpu 0
```

`--source-intrinsics` reuses the released source intrinsics of a benchmark clip, so the new
reconstruction has the released scale. Leave it out for your own videos; the focal length is then
estimated from the frames.

## Generic Command

```bash
python scripts/pipeline/run_scale_up_case.py \
  --case-name my_case \
  --input-video /path/to/source_video.mp4 \
  --mask-video /path/to/source_mask.mp4 \
  --yaw 120 \
  --pitch 0 \
  --roll 0 \
  --scale 1 \
  --workspace outputs/scale_up/my_case \
  --gpu 0
```

For a folder of PNG frames, replace `--input-video` with `--input-frames /path/to/frames`.

For a directory of mask PNGs, replace `--mask-video` with:

```bash
--mask-dir /path/to/source_masks
```

For a custom camera path, replace the four trajectory flags with
`--trajectory-json /path/to/trajectory.json`.

## Output

The case is written in the benchmark layout, with the files the benchmark reads plus the full point
clouds and the target depth:

```text
outputs/scale_up/<case-name>/release/
  cases.jsonl                         one row per packaged case
  tracks/<case-name>/
    frames/*.png                      source clip (leave it out with --no-source-rgb)
    masks/*.png                       source subject masks
    scale_anchor_mask.png             frame-0 static background
    camera.json                       source cameras
    pointcloud/
      global_background.ply
      <frame>/foreground_1_view.{npz,ply}, foreground_5_views_aligned_smooth.{npz,ply}
    redirected/<trajectory>/
      trajectory.json, prompt.txt, masks/*.png, depth/*.png
```

Evaluate a method on it like on the benchmark:

```bash
python scripts/prepare_inputs.py --dataset-root outputs/scale_up/<case-name>/release --out inputs_new
python scripts/evaluate.py --videos <method>/videos --dataset-root outputs/scale_up/<case-name>/release
```
