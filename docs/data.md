# Data

[`vveicao/RetakeBench`](https://huggingface.co/datasets/vveicao/RetakeBench) holds the 83 cases
(62 source clips) and only the files the benchmark reads, 2.0 GB in total:

```text
data/retakebench/
  cases.jsonl                                   the 83 cases: track, trajectory, source intrinsics, YouTube id, frame ids, crop
  tracks/<track>/
    frames/00000.png ... 00044.png              source clip                    model input
    source_camera.json                          frame-0 source camera          model input (optional)
    masks/00000.png ... 00044.png               source subject masks           model input (frame 0 also seeds the metrics)
    scale_anchor_mask.png                       frame-0 static background      TransErr
    pointcloud/00000/foreground_1_view.npz      frame-0 point map              TransErr
    redirected/<trajectory>/
      trajectory.json                           target cameras                 model input, RotErr, TransErr
      prompt.txt                                text prompt                    model input
      masks/00000.png ... 00044.png             pseudo ground-truth masks      D, R, cMaskIoU
```

Clips and masks are 45 PNG frames at 832x480 (15 fps); masks are 0 or 255. Cameras are OpenCV, in the
frame of the first source camera, so every target path starts at the source view. Units are those of the
ViPE reconstruction, not metres (see [metric scale](#metric-scale)). Check a download with

```bash
python scripts/data/validate_dataset.py --dataset-root data/retakebench
```

`sample/` (0.5 GB) repeats this layout for two clips (4 cases) and adds what the point-cloud viewer
plays:

```text
data/retakebench/sample/tracks/<track>/
  camera.json                                   source cameras
  pointcloud/global_background.ply              static background point cloud
  pointcloud/<frame>/foreground_5_views_aligned_smooth.ply   subject point cloud, 45 frames
  redirected/<trajectory>/depth/00000.png ...   target depth
```

It is also a complete small dataset: `validate_dataset.py`, `prepare_inputs.py`,
`examples/run_your_model.py` and `evaluate.py` all take `--dataset-root data/retakebench/sample`.

## Source frames

The source clips are PNG frames. Feed your model these pixels: compressing the source to a lossy video
first changes the generated videos and the scores. If your model reads a video file, use the lossless
`source.mp4` that `scripts/prepare_inputs.py` makes from the frames, or call
`retakebench.frames.encode_video(frames_dir, "source.mp4")`; it decodes to the exact PNG pixels.
Do not re-encode the frames with default ffmpeg or OpenCV settings; they are lossy.

## Source camera

`source_camera.json` holds the source camera of frame 0: `intrinsic` (3x3, pixels at 832x480, the same in
all 45 frames) and `extrinsic_world_to_camera` (3x4). The evaluation does not need it.

## Rebuild the clips from YouTube

The clips are cut from public YouTube videos (ids and frame ids in `cases.jsonl`). The same clips can
be rebuilt from YouTube; they come out within a few intensity levels of the released ones because the
videos are re-encoded:

```bash
python scripts/data/download_original_videos.py --metadata data/retakebench/cases.jsonl --output-dir data/original_videos
python scripts/data/reconstruct_source_tracks.py --metadata data/retakebench/cases.jsonl \
  --video-dir data/original_videos --output-root data/rebuilt_sources
```

YouTube may ask for a login from servers; pass `--cookies-from-browser` or `--cookies`.

## Metric scale

Methods that render the released geometry along the released cameras need no conversion. Methods
that read camera translations as metres (for example models trained on metric camera rigs) should
use the benchmark's per-track factor, the same for every method:

```python
from retakebench.trajectory import load_target_c2w, metric_scale
c2w = load_target_c2w("data/retakebench", track, trajectory, metric=True)  # translations x metric_scale(track)
```

`scripts/prepare_inputs.py` writes these poses as `target_c2w_metric.npy`. The factors
(`src/retakebench/data/metric_scale_moge2.json`) are the median ratio of MoGe-2 metric depth to the
released depth on the subject in source frames 0, 22 and 44.
