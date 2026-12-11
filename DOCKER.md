# Docker build and execution

Run these commands on a **Linux x86_64 host** with BuildKit-enabled Docker, Python 3, an NVIDIA
driver compatible with CUDA 12.8, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The host does not need a CUDA toolkit or model Python environment.

GPU memory requirements depend on the model, input size and runtime; a minimum
VRAM requirement has not been established. Use an engine compatible with the
selected GPU and TensorRT version. Engine export can require more memory than
execution. Run one sequence/model at a time.

## Build

From a checkout with recursively populated submodules:

```bash
git submodule update --init --recursive
docker build --platform linux/amd64 -f docker/Dockerfile \
  --build-arg BUILD_JOBS=4 -t wolf:local .
docker run --rm wolf:local --list-presets
docker run --rm --gpus all --network none \
  --entrypoint bash wolf:local /opt/WOLF/docker/check.sh
```

The image builds the existing `cmake/WolfRuntime.cmake` profile with Ubuntu
22.04, CUDA 12.8.1 and CMake 3.28.1. Two separate Python environments contain
PyTorch 2.9.0/cu128 and TensorRT 10.15.1.29, plus the packages pinned in
`docker/requirements-*.txt`. Reduce `BUILD_JOBS` if the compiler exhausts host
RAM. Building requires network access and space for CUDA, two Python
environments, the source and the C++ build; this is a development image.
APT packages and transitive Python dependencies are not fully hash-locked.

`check.sh` checks libraries, imports and GPU visibility; it does not load an
engine or run the estimator. Complete these checks on the target host before
running a sequence. An end-to-end Docker run has not yet been validated.

Ubuntu packages are downloaded over HTTPS with certificate and package-signature
verification. If the base image lacks CA certificates, only their bootstrap uses
its original repositories before switching the Ubuntu URLs to HTTPS. APT retries
failed downloads up to five times and keeps downloaded packages in a locked
BuildKit cache. If a download fails, check host connectivity and rerun the same
build command; the cache can reuse packages already downloaded. Persistent
failures stop the build. Do not skip a failed dependency installation.

## Run an existing TensorRT engine

Prepare the sequence as described in [DATA_PREPARATION.md](DATA_PREPARATION.md).
Obtain the selected model source and an existing compatible engine using
[MODEL_ASSETS.md](MODEL_ASSETS.md). They are mounted, not downloaded by the image.
For Metric3D small:

```bash
mkdir -p "$HOME/wolf-results"
python3 docker/run_wolf.py \
  --preset cu_u21_wolf \
  --dataset /absolute/path/to/prepared/urban21/dataset \
  --output "$HOME/wolf-results/cu_u21_wolf_run1" \
  --model-root /absolute/path/to/Metric3D \
  --engine-dir /absolute/path/to/metric3d-engines \
  --dry-run
```

Replace the paths. Check the printed command, then repeat without `--dry-run`.
`--prepare-only` writes the resolved configuration without running the estimator.
The output directory must be new and its parent must exist. Use a dedicated
parent such as `$HOME/wolf-results`: that whole parent is writable in the
container, so avoid using your home or dataset directory as the parent.
The output directory name may contain
letters, numbers, underscores, dots and hyphens. Mount paths cannot contain
commas or control characters. The wrapper accepts `--image` for a different
local image tag and `--list-presets` to list the existing configurations.

| Preset suffix | Model source directory | Engine in `--engine-dir` |
| --- | --- | --- |
| `wolf` | Metric3D | `metric3d_small_616x1064_fp16.engine` |
| `ml` | Metric3D | `metric3d_large_616x1064_fp16.engine` |
| `mg` | Metric3D | `metric3d_giant2_616x1064_fp16.engine` |
| `da3l` | Depth-Anything-3 (containing `src/`) | `da3_da3metric-large_560x1280_fp16.engine` |
| `flat`, `planar`, `rosem` | Not required; omit model arguments | Not required |

Use a supported preset from the list; not every sequence has every variant.
The wrapper selects the appropriate Python environment from the existing preset
catalog. Datasets, model sources and engines are mounted read-only. Results are
written to the selected parent directory as the calling host UID/GID. The
container runs headlessly, with no network and no privileged mode. Inspect
`run.log` and the trajectory CSVs to confirm completion; a zero exit status
alone does not certify a complete run.

The supplied image is for the current **TensorRT execution path**, not training,
Torch fallback or engine export. TensorRT engines are generally specific to
their build platform, GPU and TensorRT version; see
[NVIDIA engine compatibility](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html).
The original engines' build GPU/version is not independently established, so
successful dependency imports do not prove that an engine will load. Preserve
existing engines; any separately needed export should use a new directory.

## Licenses

WOLF's BSD-3-Clause terms do not replace upstream code, model, CUDA/TensorRT or
system-package terms. The image retains the source notices. See
[THIRD_PARTY.md](THIRD_PARTY.md), including DBoW2's redistribution notification
condition, before redistributing source or a built image. Weights, engines and
datasets are supplied separately under their applicable terms.
