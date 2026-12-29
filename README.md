<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/retakebench_icon_dark.png">
    <img src="assets/retakebench_icon.png" width="150" alt="RetakeBench logo">
  </picture>
</p>

<h1 align="center">RetakeBench</h1>

<h3 align="center">Can Video Models Retake Dynamic Scenes from Extreme Viewpoints?</h3>

<p align="center">
  <a href="https://vveicao.github.io/">Wei Cao</a><sup>1</sup> ·
  <a href="https://haoz19.github.io/">Hao Zhang</a><sup>1</sup> ·
  <a href="https://tangjiapeng.github.io/">Jiapeng Tang</a><sup>2</sup> ·
  <a href="https://virtualhumans.mpi-inf.mpg.de/people/Xue.html">Yuxuan Xue</a><sup>3</sup> ·
  <a href="https://yulunwu0108.github.io/">Yulun Wu</a><sup>1</sup> ·
  <a href="https://www.yingying.li/">Yingying Li</a><sup>1</sup> ·
  <a href="https://ningyu1991.github.io/">Ning Yu</a><sup>4</sup> ·
  <a href="https://yaoyaoliu.web.illinois.edu/">Yaoyao Liu</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>University of Illinois Urbana-Champaign &nbsp;·&nbsp;
  <sup>2</sup>Technical University of Munich &nbsp;·&nbsp;
  <sup>3</sup>University of Tübingen &nbsp;·&nbsp;
  <sup>4</sup>Netflix
</p>

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/uiuc_dark.svg"><img src="assets/logos/uiuc.svg" height="40" alt="University of Illinois Urbana-Champaign"></picture>
  &nbsp;&nbsp;&nbsp;
  <img src="assets/logos/tum.svg" height="32" alt="Technical University of Munich">
  &nbsp;&nbsp;&nbsp;
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/logos/tuebingen_dark.svg"><img src="assets/logos/tuebingen.svg" height="44" alt="University of Tübingen"></picture>
  &nbsp;&nbsp;&nbsp;
  <img src="assets/logos/netflix.svg" height="36" alt="Netflix">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.41441"><img src="https://img.shields.io/badge/arXiv-2612.41441-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://retakebench.cvmlgroup.web.illinois.edu/"><img src="https://img.shields.io/badge/Project-Page-2563eb?style=for-the-badge" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/vveicao/RetakeBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-HuggingFace-ffcc4d?style=for-the-badge" alt="Dataset"></a>
</p>

<p align="center">
  <a href="#about">About</a> ·
  <a href="#install">Install</a> ·
  <a href="#data">Data</a> ·
  <a href="#benchmark-a-model">Benchmark a model</a> ·
  <a href="#visualize">Visualize</a> ·
  <a href="#build-new-cases">Build new cases</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center"><a href="assets/teaser.mp4"><img src="assets/teaser.webp" alt="Task: retake the real video along the new camera path. The real video, its 4D scene with the source and new camera paths, and the retakes of three video models" width="100%"></a></p>

## About

<p align="center"><a href="assets/motivation.mp4"><img src="assets/motivation.webp" alt="Higher CLIP and VBench scores, wrong retake: Method A misses the target view and its robot collapses, yet scores higher than Method B on nine of ten metrics. Key idea: without a ground-truth video, traditional metrics cannot tell a good retake from a bad one; RetakeBench builds a pseudo-4D ground truth from the real video and new metrics for camera accuracy and object fidelity." width="100%"></a></p>

<details>
<summary><b>How a retake is scored</b></summary>

<p align="center"><img src="assets/metrics_camera.gif" alt="Camera accuracy: does the recovered camera follow the target path?" width="100%"></p>
<p align="center"><img src="assets/metrics_object.gif" alt="Object fidelity: detect, recognize and locate the subject in every frame" width="100%"></p>

Definitions: [docs/metrics.md](docs/metrics.md).

</details>

## Install

```bash
git clone --recursive https://github.com/VVeiCao/RetakeBench.git
cd RetakeBench
bash scripts/env/create_all_envs.sh
```

## Data

[vveicao/RetakeBench](https://huggingface.co/datasets/vveicao/RetakeBench), 2.5 GB; accept its terms on the page once
(access is instant).

```bash
conda activate retakebench
hf download vveicao/RetakeBench --repo-type dataset --local-dir data/retakebench
```

File layout: [docs/data.md](docs/data.md).

**v1.1** (December 2026): the source clips and masks are PNG frames instead of mp4 videos; the cases, cameras and
metrics are unchanged. The source pixels differ from v1.0, so do not mix v1.0 and v1.1 scores in one table.

## Benchmark a model

```text
inputs/<case>/ ──▶ your model ──▶ <method>/videos/<case>.mp4 ──▶ evaluate.py ──▶ results.md
```

**1. Get the inputs** of the 83 cases:

```bash
python scripts/prepare_inputs.py --out inputs
```

Each `inputs/<case>/` holds the source clip as `source_frames/` (45 PNGs, 832x480) and as `source.mp4` (the
same pixels, losslessly encoded): use whichever your model reads. `cameras.json` has the 45 target cameras (the
first is the source camera) and `prompt.txt` the text prompt.

**2. Run your model** on each case, in its own environment, and save the video as
`outputs/predictions/<method>/videos/<case>.mp4`: 45 frames, one per target camera.

**3. Evaluate:**

```bash
python scripts/evaluate.py --videos outputs/predictions/<method>/videos --gpus all
```

`outputs/eval/<method>/results.md` holds the six metrics averaged over the 83 cases; `per_case.csv`, every case.

**4. Compare methods:**

```bash
python scripts/summarize_results.py outputs/eval/*
```

### Try it on two clips

On the dataset's `sample/` (two clips, 4 cases, 0.5 GB). [`examples/run_your_model.py`](examples/run_your_model.py)
loops over the cases in Python; as shipped it returns the source clip, a camera that never moves:

```bash
hf download vveicao/RetakeBench --repo-type dataset --include 'sample/**' --local-dir data/retakebench
python examples/run_your_model.py --dataset-root data/retakebench/sample \
    --out outputs/predictions/static_camera
python scripts/evaluate.py --dataset-root data/retakebench/sample \
    --videos outputs/predictions/static_camera/videos
```

## Visualize

```bash
hf download vveicao/RetakeBench --repo-type dataset --include 'sample/**' --local-dir data/retakebench
python scripts/visualization/serve_pointcloud_viser.py --dataset-root data/retakebench/sample \
    --port 8091
```

Open `http://localhost:8091`.

<p align="center"><a href="assets/viewer.mp4"><img src="assets/viewer.webp" alt="The 4D viewer on the sample bear case: the subject moves in the 4D scene while the new camera follows one path, then the other path is selected" width="100%"></a></p>

## Build new cases

From your own video and subject mask: [docs/scale_up.md](docs/scale_up.md).

<p align="center"><img src="assets/pipeline.gif" alt="Construction of the pseudo ground truth" width="100%"></p>

## Citation

```bibtex
@misc{cao2026retakebench,
  title         = {Can Video Models Retake Dynamic Scenes from Extreme Viewpoints?},
  author        = {Wei Cao and Hao Zhang and Jiapeng Tang and Yuxuan Xue and Yulun Wu and Yingying Li and Ning Yu and Yaoyao Liu},
  year          = {2026},
  eprint        = {2612.41441},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.41441},
}
```

## License

Code: [Apache-2.0](LICENSE). Dataset: [LICENSE-DATA.md](LICENSE-DATA.md). Third-party components keep
their own licenses. We build on [SAM 3](https://github.com/facebookresearch/sam3),
[ViPE](https://github.com/nv-tlabs/vipe), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio),
[SV4D](https://github.com/Stability-AI/generative-models) and the video collection design of
[Animal-in-Motion](https://github.com/briannlongzhao/Animal-in-Motion).
