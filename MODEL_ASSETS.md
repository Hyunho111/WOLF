# Model sources and TensorRT assets

WOLF uses Metric3D small/large/giant2 or DA3 metric large. Model source trees,
weights and serialized engines are supplied separately.

Model source terms include BSD-2-Clause for Metric3D and Apache-2.0 for Depth
Anything 3. Original third-party portions retain their notices, including
Meta/DINO/timm-derived backbones in the Metric3D patch. The selected
DA3METRIC-LARGE model card specifies Apache-2.0; source licenses do not by
themselves establish checkpoint or engine redistribution rights. See
[THIRD_PARTY.md](THIRD_PARTY.md) and [DOCKER.md](DOCKER.md).

## Pinned sources

[environment/sources.json](environment/sources.json)
records exact dependency/model commits and the existing Metric3D tracked patch.
Use these source repositories and commits:

| Model source | Repository | Commit |
| --- | --- | --- |
| Metric3D | https://github.com/YvanYin/Metric3D | `eb5b6fac0dc155e4e52f576e304fbf11655ff339` |
| Depth Anything 3 | https://github.com/ByteDance-Seed/Depth-Anything-3 | `2c21ea849ceec7b469a3e62ea0c0e270afc3281a` |

Use new directories. From the WOLF root, set paths for the new source trees:

```bash
export WOLF_ROOT="$PWD"
export METRIC3D_ROOT=/path/to/new/Metric3D
export DA3_ROOT=/path/to/new/Depth-Anything-3

(
  set -e
  mkdir -- "$METRIC3D_ROOT"  # refuses an existing destination
  git -C "$METRIC3D_ROOT" init
  git -C "$METRIC3D_ROOT" fetch --no-tags --depth=1 https://github.com/YvanYin/Metric3D.git eb5b6fac0dc155e4e52f576e304fbf11655ff339
  git -C "$METRIC3D_ROOT" checkout --detach FETCH_HEAD
  git -C "$METRIC3D_ROOT" apply --check "$WOLF_ROOT/patches/metric3d-local-tracked.patch"
  git -C "$METRIC3D_ROOT" apply "$WOLF_ROOT/patches/metric3d-local-tracked.patch"

  mkdir -- "$DA3_ROOT"  # refuses an existing destination
  git -C "$DA3_ROOT" init
  git -C "$DA3_ROOT" fetch --no-tags --depth=1 https://github.com/ByteDance-Seed/Depth-Anything-3.git 2c21ea849ceec7b469a3e62ea0c0e270afc3281a
  git -C "$DA3_ROOT" checkout --detach FETCH_HEAD
)
```

The included Metric3D patch supplies attention fallbacks in
`mono/model/backbones/ViT_DINO.py`, `ViT_DINO_reg.py`, its training copy and
changes to `requirements_v2.txt`. Apply the exact patch to the pinned source.
Its requirements file is not a complete runtime dependency lock; use
[INSTALLATION.md](INSTALLATION.md) for TensorRT execution dependencies.
The original source license is retained in
[patches/METRIC3D_LICENSE](patches/METRIC3D_LICENSE).

The WOLF DA3 worker uses the `src` package. The optional streaming workflow's
`da3_streaming/loop_utils/salad` submodule is not needed by this worker; its
source pin is included in the source manifest for reference.

## Use existing engines

| Preset suffix | Existing engine | Shape (H × W) |
| --- | --- | --- |
| `wolf` | `metric3d_small_616x1064_fp16.engine` | 616 × 1064 |
| `ml` | `metric3d_large_616x1064_fp16.engine` | 616 × 1064 |
| `mg` | `metric3d_giant2_616x1064_fp16.engine` | 616 × 1064 |
| `da3l` | `da3_da3metric-large_560x1280_fp16.engine` | 560 × 1280 |

Select the corresponding directory using `--engine-dir`, the model repository
using `--model-root` and its Python using `--model-python`, as described in
[config/wolf/README.md](config/wolf/README.md). The existing engine sizes and
SHA256 hashes are in
[environment/models.json](environment/models.json).
These identify the reference engine files; they are not download locations or proof
of compatibility on another GPU/TensorRT version. The original engine build
GPU and build-time TensorRT version remain unverified.

The source/weight/data terms and any engine distribution must be checked for
the specific delivered artifacts. No model weights, engines or dataset files
are included in this repository.

## Prepare new engines

The Docker workflow creates one selected engine from verified official weights:

```bash
python3 docker/prepare_model.py --model metric3d-small --output "$HOME/wolf-models/metric3d-small"
```

Build `wolf:local` and `wolf:model-tools` first as described in [DOCKER.md](DOCKER.md).
Choose `metric3d-small`, `metric3d-large`, `metric3d-giant2` or `da3-large`.
[environment/model-assets.json](environment/model-assets.json) pins source commits,
weight revisions, URLs, sizes and SHA256 hashes. This is separate from the
reference engine identities in [environment/models.json](environment/models.json).

The command downloads only the selected model, verifies its source patch and
weights, then runs ONNX export and TensorRT generation in a container with no
network. Missing inference parameters or unexpected Metric3D keys stop export
and are recorded. The pinned model's unused training mask token is the sole
allowed missing key; its initialized value and inference calculation are unchanged.
DA3 accepts only a verified local
checkpoint directory. Engine inference is checked through the production worker
runner in both preparation and runtime images. Output names and resolutions
match the preset catalog. A probe is not an accuracy evaluation.

The output directory must be new. Source, weights, ONNX, engine, logs and
`engine-manifest.json` are retained there. Generation does not overwrite the
reference assets or claim that a newly generated engine has their old hash.
Rebuilt FP16 engines can also differ numerically; the preparation checks do not
certify bit-identical outputs or matching trajectory accuracy.
Model variants differ substantially in memory and export time; prepare one at a
time. No minimum VRAM guarantee is implied.

For native export, install the matching runtime described in INSTALLATION.md
and the additional packages in `docker/requirements-export.txt` into that model's
Python environment, preserving its NumPy/Torch/TensorRT versions. Then use:

```bash
python3 tools/prepare_model.py --phase download --model metric3d-small --output /absolute/path/to/new/assets
python3 tools/prepare_model.py --phase build --model metric3d-small --output /absolute/path/to/new/assets --model-python /absolute/path/to/model-venv/bin/python
```

The native helper disables Hugging Face online lookup during build; unlike the
Docker wrapper, it does not isolate the host network. Export dependencies are
not part of the minimal runtime installation. The older all-variant Metric3D
build script remains available for already prepared model trees. The DA3 build
script requires `DA3_CKPT` to name a verified local checkpoint directory.
