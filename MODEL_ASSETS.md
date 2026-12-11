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

## Engine regeneration

If regeneration is needed, use a new engine directory to preserve existing assets:

```bash
METRIC3D_PYTHON=/path/to/metric3d-venv/bin/python METRIC3D_ROOT="$METRIC3D_ROOT" \
  ENGINE_DIR=/path/to/new/metric3d-engines bash tools/build_metric3d_tensorrt_engines.sh
DA3_PYTHON=/path/to/da3-venv/bin/python DA3_ROOT="$DA3_ROOT" \
  ENGINE_DIR=/path/to/new/da3-engines bash tools/build_depth_anything3_tensorrt_engine.sh
```

Metric3D export expects `weight/metric_depth_vit_{small,large,giant2}_800k.pth`
under its source root; the DA3 wrapper uses `depth-anything/DA3METRIC-LARGE`.
Weights must be obtained separately under their own terms. Export dependencies are not installed by these commands or by the TensorRT
runtime environment. Verify export dependencies and engine compatibility on the
target system; these wrappers do not guarantee portability across GPUs.
