<h1 align="center">WOLF</h1>

<p align="center"><strong>Monocular Visual-Wheel Odometry with SE(3)-Lifted Wheel Motion<br>
using Foundation Model-based Ground Surface Estimation</strong></p>

<p align="center">
Hyunho Song<sup>1,†</sup> · Hanjun Kim<sup>2,†</sup> · Minwoo Jung<sup>2</sup> · Ayoung Kim<sup>2,*</sup>
</p>

<p align="center">
<sup>1</sup>Department of Future Automotive Mobility<br>
<sup>2</sup>Department of Mechanical Engineering<br>
Seoul National University, Seoul, South Korea
</p>

<p align="center"><sup>†</sup>Equal contribution · <sup>*</sup>Corresponding author</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.14306">Paper</a> ·
  <a href="https://youtu.be/8s-18_oRzQ0">Video</a> ·
  <a href="#demos">Demos</a> ·
  <a href="DOCKER.md">Docker</a> ·
  <a href="DATA_PREPARATION.md">Data preparation</a> ·
  <a href="config/wolf/README.md">Configuration</a>
</p>

![WOLF Figure 1: ground-aware wheel motion and continuous ground-normal representation](assets/figures/wolf-overview.svg)

*Figure 1 from [our paper](https://arxiv.org/pdf/2612.14306): WOLF combines
SE(3)-lifted wheel motion with a continuous ground-normal representation.*

WOLF extends OKVIS2/OKVIS2-X with wheel measurements and observed ground
geometry. It combines SE(3) wheel integration, a path-based ground-normal
field and binary ground-contact constraints for vehicle state estimation.
The current TensorRT presets support **Metric3D small, large and giant2** and
**DA3 metric large**, alongside flat, planar and ROSE comparisons.

## Demos

### [Watch the full video on YouTube](https://youtu.be/8s-18_oRzQ0)

**MSC-RAD4R RURAL_B0 — elevation and vertical error across wheel models**

https://github.com/user-attachments/assets/29c6a6c7-69f8-406c-8bfa-16a03d9ee686

[Full video (1080p MP4, 22 s)](assets/demo/rural-b0-wheel-models.mp4) · 15× playback

**Complex Urban urban38 — trajectory comparison**

https://github.com/user-attachments/assets/14032ef9-3344-4c7c-85db-192564f1c354

[Full video (1080p MP4, 22 s)](assets/demo/urban38-odometry.mp4) · 85× playback

## Quick start

Use a Linux x86_64 host with Docker, an NVIDIA GPU and the NVIDIA Container
Toolkit; see [Docker setup](DOCKER.md) for requirements and model choices.

```bash
git clone --recurse-submodules https://github.com/Hyunho111/WOLF.git
cd WOLF
docker build --platform linux/amd64 -f docker/Dockerfile -t wolf:local .
docker build --platform linux/amd64 -f docker/Dockerfile --target model-tools -t wolf:model-tools .
python3 docker/prepare_model.py --model metric3d-small --output "$HOME/wolf-models/metric3d-small"
```

The last command downloads the pinned model source and weights, checks their
hashes, and builds a TensorRT engine on your GPU. It then runs an inference check
in both the preparation and WOLF runtime images. Use a **new asset directory**;
existing models and engines are never overwritten. The images share their GPU
libraries; model sources, weights and engines are stored outside them.
See [model assets and terms](MODEL_ASSETS.md).

Prepare a sequence using [DATA_PREPARATION.md](DATA_PREPARATION.md), then run:

```bash
mkdir -p "$HOME/wolf-results"
python3 docker/run_wolf.py \
  --preset cu_u21_wolf \
  --dataset /absolute/path/to/prepared/urban21/dataset \
  --output "$HOME/wolf-results/cu_u21_wolf_run1" \
  --model-root "$HOME/wolf-models/metric3d-small/Metric3D" \
  --engine-dir "$HOME/wolf-models/metric3d-small/engines" \
  --dry-run
```

Replace the dataset path, inspect the dry-run, and repeat without `--dry-run`
to execute. Use a new output directory and run one sequence/model at a time.
Results include the resolved configuration, `run.log` and trajectory CSVs.
List all 92 presets with `python3 docker/run_wolf.py --list-presets`.
See [Docker](DOCKER.md) for other models and [INSTALLATION.md](INSTALLATION.md)
for native installation.

## License

**WOLF additions and modifications are BSD-3-Clause**,
`Copyright (c) 2026 Hyunho Song`; see [LICENSE](LICENSE).

| Location / component | License |
| --- | --- |
| WOLF additions in `okvis_*`, `tools/`, `config/wolf/`, `docker/` | BSD-3-Clause |
| OKVIS2/OKVIS2-X in `okvis_*` | BSD-3-Clause |
| `external/brisk`, `external/ceres-solver`, `external/opengv`, `external/googletest` | BSD-3-Clause |
| `external/DBoW2` and derived code | BSD-style |
| `supereight2/` | BSD-3-Clause / MIT / Creative Commons |
| ROSE-derived code in `okvis_ceres/` | MIT |
| Metric3D and `patches/metric3d-local-tracked.patch` | BSD-2-Clause / Apache-2.0 |
| Depth Anything 3 | Apache-2.0 |

Per-file exceptions and separate model, dataset and media terms are listed in
[THIRD_PARTY.md](THIRD_PARTY.md).

## Citation

If you use WOLF, please cite [our paper](https://arxiv.org/pdf/2612.14306):

```bibtex
@misc{song2026wolf,
  title = {{WOLF}: Monocular Visual-Wheel Odometry with {SE(3)}-Lifted Wheel Motion using Foundation Model-based Ground Surface Estimation},
  author = {Hyunho Song and Hanjun Kim and Minwoo Jung and Ayoung Kim},
  year = {2026},
  eprint = {2612.14306},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.14306}
}
```

## Acknowledgements

We thank the authors of [OKVIS2-X](https://github.com/ethz-mrl/okvis2-x),
[Metric3D](https://github.com/YvanYin/Metric3D),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3),
[ROSE](https://github.com/rpl-cmu/rose),
[Complex Urban](https://sites.google.com/view/complex-urban-dataset/home) and
[MSC-RAD4R](https://mscrad4r.github.io/home/).
The original OKVIS2-X documentation is preserved in [README_UPSTREAM.md](README_UPSTREAM.md).
