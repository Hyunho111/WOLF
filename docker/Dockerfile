# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97 AS builder
ARG BUILD_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive
COPY docker/apt_install.sh /tmp/apt_install.sh
RUN --mount=type=cache,id=wolf-jammy-amd64-apt,target=/var/cache/apt,sharing=locked \
    bash /tmp/apt_install.sh ca-certificates build-essential git pkg-config \
      python3-dev python3-venv python3-pip \
      libatlas-base-dev libeigen3-dev libgoogle-glog-dev libgflags-dev \
      libsuitesparse-dev libboost-dev libboost-filesystem-dev \
      libopencv-dev libgeographic-dev libpcl-dev libtbb-dev
RUN python3 -m venv /opt/wolf-build-tools \
    && /opt/wolf-build-tools/bin/python -m pip install --no-cache-dir \
       --index-url https://pypi.org/simple pip==25.3 cmake==3.28.1
ENV PATH=/opt/wolf-build-tools/bin:/usr/local/cuda/bin:${PATH}
WORKDIR /src
COPY . /src
RUN cmake -S . -B build -C cmake/WolfRuntime.cmake \
       -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
       -DCUDA_cuda_driver_LIBRARY=/usr/local/cuda/lib64/stubs/libcuda.so \
    && cmake --build build --target okvis_app_synchronous -j${BUILD_JOBS} \
    && python3 docker/collect_runtime.py /src /wolf-runtime

FROM nvidia/cuda:12.8.1-base-ubuntu22.04@sha256:001469ea0f3dec85a1ca929aeea3b58ae369d4c11228b10aec1f642bb6ca7a6f AS python-runtime
ENV DEBIAN_FRONTEND=noninteractive
COPY docker/apt_install.sh /tmp/apt_install.sh
COPY --from=builder /wolf-runtime/docker/runtime-packages.txt /tmp/runtime-packages.txt
RUN --mount=type=cache,id=wolf-jammy-amd64-apt,target=/var/cache/apt,sharing=locked \
    bash /tmp/apt_install.sh python3 python3-venv python3-pip ca-certificates \
      $(cat /tmp/runtime-packages.txt)
# Shared GPU stack. Only NumPy differs between the two worker environments.
RUN python3 -m pip install --no-cache-dir --index-url https://pypi.org/simple pip==25.3 \
    && python3 -m pip install --no-cache-dir --index-url https://pypi.org/simple numpy==1.26.4 \
    && python3 -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 \
       torch==2.9.0+cu128 torchvision==0.24.0+cu128 \
    && python3 -m pip install --no-cache-dir --index-url https://pypi.org/simple \
       opencv-python==4.11.0.86 tensorrt-cu12==10.15.1.29 \
    && python3 -m venv --system-site-packages /opt/wolf-metric3d \
    && /opt/wolf-metric3d/bin/python -m pip install --no-cache-dir --index-url https://pypi.org/simple numpy==2.2.6 \
    && python3 -m venv --system-site-packages /opt/wolf-da3 \
    && /opt/wolf-metric3d/bin/python -m pip check \
    && /opt/wolf-da3/bin/python -m pip check \
    && python3 -c 'import pathlib; p=pathlib.Path("/usr/local/lib/python3.10/dist-packages/nvidia"); paths=sorted(str(x) for x in p.glob("*/lib")); assert paths; pathlib.Path("/etc/ld.so.conf.d/wolf-cuda.conf").write_text("\n".join(paths)+"\n")' \
    && ldconfig
WORKDIR /opt/WOLF
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 QT_QPA_PLATFORM=offscreen HOME=/tmp
COPY --from=builder /wolf-runtime /opt/WOLF

FROM python-runtime AS model-tools
RUN --mount=type=cache,id=wolf-jammy-amd64-apt,target=/var/cache/apt,sharing=locked \
    bash /tmp/apt_install.sh git
COPY docker/requirements-export.txt /tmp/requirements-export.txt
RUN python3 -m pip install --no-cache-dir --index-url https://pypi.org/simple \
      -r /tmp/requirements-export.txt \
    && /opt/wolf-metric3d/bin/python -m pip check \
    && /opt/wolf-da3/bin/python -m pip check
ENTRYPOINT ["python3", "/opt/WOLF/tools/prepare_model.py"]
CMD ["--help"]

# The final/default target contains no C++ build tree or export-only packages.
FROM python-runtime AS runtime
ENTRYPOINT ["python3", "/opt/WOLF/tools/run_wolf.py"]
CMD ["--help"]
