# Docker build and execution

Use a Linux x86_64 host with Docker/BuildKit, Python 3, a CUDA 12.8-compatible
NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The host does not need a CUDA toolkit or model Python environment.

GPU memory depends on the selected model and resolution; a minimum VRAM
requirement has not been established. Engine generation can use more memory
than inference. Start with Metric3D small and run one model/sequence at a time.

## Build the images

From a checkout with recursively populated submodules:

```bash
git submodule update --init --recursive
docker build --platform linux/amd64 -f docker/Dockerfile --build-arg BUILD_JOBS=4 -t wolf:local .
docker build --platform linux/amd64 -f docker/Dockerfile --target model-tools --build-arg BUILD_JOBS=4 -t wolf:model-tools .
docker run --rm --gpus all --network none --entrypoint bash wolf:local /opt/WOLF/docker/check.sh
```

The default `runtime` target includes the executable, vocabulary, launchers,
configurations and runtime libraries. The C++ compiler, CUDA development toolkit
and intermediate build files stay in the builder stage. Runtime packages are
selected from the executable's installed library dependencies; their package
resources and licenses remain installed.

Both worker environments share one PyTorch 2.9.0/cu128 and TensorRT 10.15.1.29
installation. Metric3D uses NumPy 2.2.6; DA3 uses NumPy 1.26.4. CUDA math libraries
used by the executable are supplied by the pinned PyTorch NVIDIA dependencies.
The `model-tools` image adds ONNX and model-loading dependencies on shared base
layers. Docker's displayed sizes include shared layers; do not add both image
sizes to estimate total disk usage. Inspect `docker system df -v` for usage.
Build cache is separate and can retain builder files even though the final
runtime image does not contain them. No automatic cache/image deletion is performed.

Reduce `BUILD_JOBS` if the compiler exhausts host RAM. Ubuntu downloads use HTTPS,
certificate/package-signature verification, five retries and a locked APT cache.
Rerun a failed build after fixing network connectivity; dependency failures stop
the build. System packages and transitive Python dependencies are not fully
hash-locked. `check.sh` checks linkage, application startup, both Python
environments, source notices and a small CUDA operation; it does not run a dataset.

## Prepare one model

```bash
python3 docker/prepare_model.py --model metric3d-small --output "$HOME/wolf-models/metric3d-small"
```

This command performs three steps, stopping on any failure:

1. Download the pinned source and official weights, apply the Metric3D patch
   when applicable, and verify SHA256 hashes. Only this step has network access.
2. With network disabled, export ONNX and build the FP16 engine on the selected
   GPU. Only verified local weights are accepted; no remote fallback is used.
3. Load the engine through the production worker runner in both the model-tools
   and runtime images and execute a finite-output GPU probe.

The output must not exist. A failed attempt is kept for inspection; use a new
output path for a retry. Logs, source/weight identities, engine hash, GPU/runtime
versions and inference-check results are saved beside the engine. ONNX and timing
cache files also remain there, outside the Docker image. `--image` and
`--runtime-image` select custom image tags. Preparation runs as the calling UID/GID.
A finite-output probe checks basic engine execution, not trajectory accuracy.

| `--model` | Source subdirectory | Engine in `engines/` | Preset suffix |
| --- | --- | --- | --- |
| `metric3d-small` | `Metric3D` | `metric3d_small_616x1064_fp16.engine` | `wolf` |
| `metric3d-large` | `Metric3D` | `metric3d_large_616x1064_fp16.engine` | `ml` |
| `metric3d-giant2` | `Metric3D` | `metric3d_giant2_616x1064_fp16.engine` | `mg` |
| `da3-large` | `Depth-Anything-3` | `da3_da3metric-large_560x1280_fp16.engine` | `da3l` |

Build only the model you need. Not every sequence has every model preset.
Weights and model sources retain their own terms; see [MODEL_ASSETS.md](MODEL_ASSETS.md).
Engines are specific to their build GPU/platform/runtime; see
[NVIDIA engine compatibility](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html).
For a different target system, preserve the original assets and prepare a new engine.

## Run WOLF

Prepare the sequence following [DATA_PREPARATION.md](DATA_PREPARATION.md).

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

Replace the dataset path, check the printed command, and repeat without
`--dry-run`. `--prepare-only` writes configuration without running WOLF.
The output must be new and its parent must exist. That parent is mounted
writable: use a dedicated results directory, not your home or dataset directory.
Use letters, numbers, underscores, dots and hyphens for the output directory name.
Mount paths cannot contain commas or control characters.

The runner uses `wolf:local` by default; `--image` selects another tag.
`--list-presets` lists all supported configurations. For `flat`, `planar` and
`rosem`, omit `--model-root` and `--engine-dir` because no learned model is used.
Existing compatible engines can still be supplied instead of generating new ones.
Datasets, sources and engines are mounted read-only; inference runs headlessly
with no network and no privileged mode. Inspect `run.log` and final trajectory
CSVs; process exit status alone does not certify a complete dataset run.

## Licenses

The images retain WOLF and bundled dependency notices. WOLF's BSD-3-Clause
terms do not replace model, upstream, CUDA/TensorRT or system-package terms.
See [THIRD_PARTY.md](THIRD_PARTY.md), including DBoW2's redistribution condition.
Weights, engines and datasets are not bundled; model preparation downloads them
from their original sources under their applicable terms.
