# syntax=docker/dockerfile:1
# Build from the WOLF repository root with populated submodules.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97

ARG BUILD_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive
RUN --mount=type=cache,id=wolf-jammy-amd64-apt,target=/var/cache/apt,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && if [ ! -s /etc/ssl/certs/ca-certificates.crt ]; then \
         apt-get -o Acquire::Retries=5 update \
         && apt-get -o Acquire::Retries=5 -o APT::Keep-Downloaded-Packages=true \
              install -y --no-install-recommends ca-certificates; \
       fi \
    && find /etc/apt -type f \( -name sources.list -o -name '*.list' -o -name '*.sources' \) \
         -exec sed -i \
           -e 's|http://archive\.ubuntu\.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' \
           -e 's|http://security\.ubuntu\.com/ubuntu|https://security.ubuntu.com/ubuntu|g' {} + \
    && apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 -o APT::Keep-Downloaded-Packages=true \
         install -y --no-install-recommends \
      ca-certificates build-essential git pkg-config \
      python3-dev python3-venv python3-pip \
      libatlas-base-dev libeigen3-dev libgoogle-glog-dev libgflags-dev \
      libsuitesparse-dev libboost-dev libboost-filesystem-dev \
      libopencv-dev libgeographic-dev libpcl-dev libtbb-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/wolf-build-tools \
    && /opt/wolf-build-tools/bin/python -m pip install --no-cache-dir \
       --index-url https://pypi.org/simple pip==25.3 cmake==3.28.1
ENV PATH=/opt/wolf-build-tools/bin:/usr/local/cuda/bin:${PATH}

COPY docker/requirements-metric3d.txt docker/requirements-da3.txt /tmp/wolf-requirements/
RUN for model in metric3d da3; do \
      python3 -m venv /opt/wolf-${model} \
      && /opt/wolf-${model}/bin/python -m pip install --no-cache-dir \
         --index-url https://pypi.org/simple pip==25.3 \
      && /opt/wolf-${model}/bin/python -m pip install --no-cache-dir \
         --index-url https://download.pytorch.org/whl/cu128 \
         torch==2.9.0+cu128 torchvision==0.24.0+cu128 \
      && /opt/wolf-${model}/bin/python -m pip install --no-cache-dir \
         --index-url https://pypi.org/simple \
         -r /tmp/wolf-requirements/requirements-${model}.txt \
      && /opt/wolf-${model}/bin/python -m pip check \
      || exit 1; \
    done

WORKDIR /opt/WOLF
COPY . /opt/WOLF
RUN test -s external/ceres-solver/CMakeLists.txt \
    && test -s external/brisk/CMakeLists.txt \
    && test -s external/DBoW2/CMakeLists.txt \
    && test -s external/opengv/CMakeLists.txt \
    && test -s external/googletest/CMakeLists.txt \
    && test -s supereight2/CMakeLists.txt \
    && cmake -S . -B build -C cmake/WolfRuntime.cmake \
       -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
       -DCUDA_cuda_driver_LIBRARY=/usr/local/cuda/lib64/stubs/libcuda.so \
    && cmake --build build --target okvis_app_synchronous -j${BUILD_JOBS} \
    && test -s build/small_voc.yml.gz

# CUDA's stub library is a build input only; never put it on LD_LIBRARY_PATH.
# Model sources, engines and datasets are mounted separately at runtime.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 QT_QPA_PLATFORM=offscreen HOME=/tmp
ENTRYPOINT ["python3", "/opt/WOLF/tools/run_wolf.py"]
CMD ["--help"]
