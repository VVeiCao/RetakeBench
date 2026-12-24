# Data

[`vveicao/RetakeBench`](https://huggingface.co/datasets/vveicao/RetakeBench) holds the 83 cases
(62 source clips) and only the files the benchmark reads, 0.8 GB in total:

```text
data/retakebench/
  cases.jsonl                                   the 83 cases: track, trajectory, YouTube id, frame ids, crop
  tracks/<track>/
    video.mp4                                   source clip                    model input
    mask_video.mp4                              source subject mask            model input
    masks/00000.png                             frame-0 subject mask           seeds the generated-video masks
    scale_anchor_mask.png                       frame-0 static background      TransErr
    pointcloud/00000/foreground_1_view.npz      frame-0 point map              TransErr
    redirected/<trajectory>/
      trajectory.json                           target cameras                 model input, RotErr, TransErr
      prompt.txt                                text prompt                    model input
      mask.mp4                                  pseudo ground-truth mask       D, R, cMaskIoU
```

Videos are 45 frames at 832x480 and 15 fps. Cameras are OpenCV, in the frame of the first source
camera, so every target path starts at the source view. Units are those of the ViPE reconstruction,
not metres (see [metric scale](#metric-scale)). Check a download with

```bash
python scripts/data/validate_dataset.py --dataset-root data/retakebench
```

`sample/` (0.4 GB) repeats this layout for two clips (4 cases) and adds what the point-cloud viewer
plays:

```text
data/retakebench/sample/tracks/<track>/
  camera.json                                   source cameras
  pointcloud/global_background.ply              static background point cloud
  pointcloud/<frame>/foreground_5_views_aligned_smooth.ply   subject point cloud, 45 frames
  redirected/<trajectory>/depth.mp4             target depth
```

It is also a complete small dataset: `validate_dataset.py`, `prepare_inputs.py`,
`examples/run_your_model.py` and `evaluate.py` all take `--dataset-root data/retakebench/sample`.

## Source clips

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
