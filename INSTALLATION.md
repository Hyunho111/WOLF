# Native installation

Use Ubuntu 22.04 x86_64 with Python 3.10 and an NVIDIA GPU/driver compatible
with CUDA 12.8. For container installation, see [DOCKER.md](DOCKER.md).
Model sources, weights and compatible TensorRT engines are supplied separately;
see [MODEL_ASSETS.md](MODEL_ASSETS.md).

## System dependencies

Run the following as root in the installation environment. A container needs
a mounted `/proc` and working devices. Stop on any failed command or nonempty
`dpkg --audit` output.

```bash
mountpoint -q /proc
apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl gnupg build-essential git pkg-config strace \
  python3-dev python3-venv python3-pip \
  libatlas-base-dev libeigen3-dev libgoogle-glog-dev libgflags-dev \
  libsuitesparse-dev libboost-dev libboost-filesystem-dev \
  libopencv-dev libgeographic-dev libpcl-dev libtbb-dev
dpkg --audit
curl --fail --location \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
  --output /tmp/cuda-keyring_1.1-1_all.deb
dpkg -i /tmp/cuda-keyring_1.1-1_all.deb
apt-get update
apt-get install -y --no-install-recommends \
  cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-driver-dev-12-8 cuda-libraries-dev-12-8
dpkg --audit
python3 -m venv /opt/wolf-build-tools
/opt/wolf-build-tools/bin/python -m pip install --index-url https://pypi.org/simple pip==25.3
/opt/wolf-build-tools/bin/python -m pip install --index-url https://pypi.org/simple cmake==3.28.1
export PATH=/opt/wolf-build-tools/bin:/usr/local/cuda/bin:$PATH
```

APT packages and transitive Python dependencies are not completely hash-locked.
The commands use Ubuntu's package repositories and NVIDIA's CUDA repository.

## Build the estimator

From the WOLF repository root, initialize dependencies with
`git submodule update --init --recursive` and use a fresh build directory:

```bash
cmake -S . -B build -C cmake/WolfRuntime.cmake \
  -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
  -DCUDA_cuda_driver_LIBRARY=/usr/local/cuda/lib64/stubs/libcuda.so
cmake --build build --target okvis_app_synchronous -j4
ldd build/okvis_app_synchronous
```

The CUDA stub is a link input only. Never add it to the runtime library path;
execution requires the real NVIDIA driver. Keep `small_voc.yml.gz` beside the
executable. If dependency paths differ on your system, adjust the two CMake
library paths; do not reuse an unrelated CMake cache.

## Model Python environments

These environments support the TensorRT workers, not model training or export.
Use one interpreter per model invocation. From the WOLF repository root:

```bash
for model in metric3d da3; do
  py=/opt/wolf-${model}/bin/python
  python3 -m venv "/opt/wolf-${model}"
  "$py" -m pip install --index-url https://pypi.org/simple pip==25.3
  "$py" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.9.0+cu128 torchvision==0.24.0+cu128
  numpy_version=2.2.6
  worker=metric3d_ground_normal_worker.py
  if [ "$model" = da3 ]; then
    numpy_version=1.26.4
    worker=depth_anything3_ground_normal_worker.py
  fi
  "$py" -m pip install --index-url https://pypi.org/simple \
    "numpy==${numpy_version}" opencv-python==4.11.0.86 tensorrt-cu12==10.15.1.29
  "$py" -m pip check
  "$py" -I -B -c 'import numpy,cv2,torch,torchvision,tensorrt; print(numpy.__version__,cv2.__version__,torch.__version__,torchvision.__version__,tensorrt.__version__); print(torch.cuda.is_available())'
  "$py" -I -B -c 'import runpy,sys; runpy.run_path(sys.argv[1],run_name="installation_check")' "$PWD/tools/$worker"
  "$py" -B "tools/$worker" --help
done
```

Imports and `--help` do not load an engine or run inference. Verify the selected
engine on the target GPU and runtime before using a dataset. Package versions
and engine identities are in [environment/models.json](environment/models.json).
