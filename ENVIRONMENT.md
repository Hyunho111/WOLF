# Build and model environments

Use [DOCKER.md](DOCKER.md) for container execution or
[INSTALLATION.md](INSTALLATION.md) for native installation.
The build targets Ubuntu 22.04 x86_64, GCC 11, CMake 3.28.1, CUDA 12.8 and
system OpenCV 4.5.4. Python's OpenCV wheel is separate from the C++ dependency.

## Estimator build

Start with a fresh build directory. For a native system with the NVIDIA driver
installed, use the corresponding local library paths:

```bash
cmake -S . -B build -C cmake/WolfRuntime.cmake \
  -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
  -DCUDA_cuda_driver_LIBRARY=/usr/lib/x86_64-linux-gnu/libcuda.so
cmake --build build --target okvis_app_synchronous -j4
```

The runtime profile selects Release, apps/tests ON, ROS2/RealSense OFF,
`USE_NN=OFF`, `USE_GPU=ON`, `USE_CUDA=ON`, `USE_COLIDMAP=ON`, timing ON,
static libraries and bundled BRISK/DBoW2/Ceres. `USE_NN=OFF` disables the
upstream LibTorch networks, not WOLF's Python model worker. CUDA is required
by this profile. Keep `small_voc.yml.gz` beside the executable.

The dependency pins and patches are in
[environment/sources.json](environment/sources.json). During configuration,
`external/CMakeLists.txt` copies the included DBoW2/OpenGV CMake patches onto
those dependency files. Native installation can link against the toolkit stub
as shown in INSTALLATION; the stub must never replace the real runtime driver.

## Model environments

Use separate Python 3.10 environments for Metric3D and DA3. Select the exact
interpreter with `--model-python`; do not activate both environments together.

| Component | Metric3D | DA3 |
| --- | --- | --- |
| PyTorch | 2.9.0+cu128 | 2.9.0+cu128 |
| torchvision | 0.24.0+cu128 | 0.24.0+cu128 |
| TensorRT Python runtime | 10.15.1.29 | 10.15.1.29 |
| NumPy | 2.2.6 | 1.26.4 |
| opencv-python | 4.11.0.86 | 4.11.0.86 |

[environment/models.json](environment/models.json) retains model package
versions and engine sizes/SHA256. The Docker runtime requirements cover TensorRT
execution; the optional `model-tools` target adds the export dependencies in
`docker/requirements-export.txt`. See [DOCKER.md](DOCKER.md) for engine preparation.

## Model and engine paths

For Metric3D, provide its interpreter, repository root and engine directory.
For DA3, provide its interpreter, the Depth-Anything-3 root containing `src/`,
and the DA3 engine directory. For example:

```bash
python3 tools/run_wolf.py --preset cu_u21_da3l \
  --dataset /path/to/prepared/urban21/dataset \
  --output /path/to/new/run-output \
  --model-python /path/to/da3-venv/bin/python \
  --model-root /path/to/Depth-Anything-3 \
  --engine-dir /path/to/da3-engines --dry-run
```

Remove `--dry-run` after confirming the paths. A dry run does not load an engine.
The estimator launches the fixed TensorRT backend. DA3 uses
`tools/model_launchers/run_da3.sh`, with `DA3_PYTHON` and `DA3_ROOT` supplied by
the launcher; Metric3D uses the selected interpreter directly. Use the model
sources and included Metric3D patch specified in [MODEL_ASSETS.md](MODEL_ASSETS.md).

Engine build GPU and TensorRT version are not established by a file hash or by
the installed runtime version. Use engines compatible with the target system;
export to a new directory if regeneration is necessary.
