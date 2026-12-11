#!/usr/bin/env bash
set -euo pipefail
: "${METRIC3D_ROOT:?Set METRIC3D_ROOT to the model repository}"
: "${METRIC3D_PYTHON:?Set METRIC3D_PYTHON to the model environment Python}"
TOOLS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="${ENGINE_DIR:-$TOOLS_DIR/metric3d_trt_engines}"
INPUT_H="${INPUT_H:-616}"
INPUT_W="${INPUT_W:-1064}"
OPSET="${OPSET:-17}"
WORKSPACE_MIB="${WORKSPACE_MIB:-8192}"
TRT_PRECISION="${TRT_PRECISION:-fp16}" # fp16|fp32
TIMING_CACHE="${ENGINE_DIR}/metric3d_timing.cache"

mkdir -p "${ENGINE_DIR}"

if [[ "${TRT_PRECISION}" != "fp16" && "${TRT_PRECISION}" != "fp32" ]]; then
  echo "[ERR] TRT_PRECISION must be fp16 or fp32"
  exit 2
fi

build_one() {
  local variant="$1"
  local cfg="mono/configs/HourglassDecoder/vit.raft5.${variant}.py"
  local ckpt="weight/metric_depth_vit_${variant}_800k.pth"
  local onnx_out="${ENGINE_DIR}/metric3d_${variant}_${INPUT_H}x${INPUT_W}.onnx"
  local engine_out="${ENGINE_DIR}/metric3d_${variant}_${INPUT_H}x${INPUT_W}_${TRT_PRECISION}.engine"

  echo "[INFO] Export ONNX for ${variant}"
  "$METRIC3D_PYTHON" "$TOOLS_DIR/metric3d_export_onnx.py" \
    --metric3d_root "${METRIC3D_ROOT}" \
    --cfg_file "${cfg}" \
    --ckpt_file "${ckpt}" \
    --output_onnx "${onnx_out}" \
    --input_h "${INPUT_H}" \
    --input_w "${INPUT_W}" \
    --opset "${OPSET}" \
    --device cuda \
    --modify_vit_sampling 1 \
    --normalize_input_inside_model 0

  echo "[INFO] Build TensorRT engine for ${variant} (TensorRT Python API)"
  local fp16_flag=0
  if [[ "${TRT_PRECISION}" == "fp16" ]]; then
    fp16_flag=1
  fi

  "$METRIC3D_PYTHON" "$TOOLS_DIR/build_trt_engine_from_onnx.py" \
    --onnx "${onnx_out}" \
    --engine "${engine_out}" \
    --workspace_mib "${WORKSPACE_MIB}" \
    --fp16 "${fp16_flag}" \
    --timing_cache "${TIMING_CACHE}" \
    --verbose 0

  echo "[OK] ${engine_out}"
}

build_one "small"
build_one "large"
build_one "giant2"

echo "[DONE] Engines in ${ENGINE_DIR}"
ls -lh "${ENGINE_DIR}"/*.engine
