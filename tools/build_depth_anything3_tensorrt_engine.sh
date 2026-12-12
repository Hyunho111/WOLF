#!/usr/bin/env bash
set -euo pipefail
: "${DA3_ROOT:?Set DA3_ROOT to the model repository}"
: "${DA3_PYTHON:?Set DA3_PYTHON to the model environment Python}"
TOOLS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DA3_MODEL="${DA3_MODEL:-da3metric-large}"
: "${DA3_CKPT:?Set DA3_CKPT to a verified local checkpoint directory (see MODEL_ASSETS.md)}"
ENGINE_DIR="${ENGINE_DIR:-$TOOLS_DIR/da3_trt_engines}"
INPUT_H="${INPUT_H:-560}"
INPUT_W="${INPUT_W:-1280}"
OPSET="${OPSET:-17}"
WORKSPACE_MIB="${WORKSPACE_MIB:-8192}"
TRT_PRECISION="${TRT_PRECISION:-fp16}" # fp16|fp32
TIMING_CACHE="${ENGINE_DIR}/da3_timing.cache"

mkdir -p "${ENGINE_DIR}"
if [[ "${TRT_PRECISION}" != "fp16" && "${TRT_PRECISION}" != "fp32" ]]; then
  echo "[ERR] TRT_PRECISION must be fp16 or fp32"
  exit 2
fi

onnx_out="${ENGINE_DIR}/da3_${DA3_MODEL}_${INPUT_H}x${INPUT_W}.onnx"
engine_out="${ENGINE_DIR}/da3_${DA3_MODEL}_${INPUT_H}x${INPUT_W}_${TRT_PRECISION}.engine"

echo "[INFO] Export DA3 ONNX"
"$DA3_PYTHON" "$TOOLS_DIR/depth_anything3_export_onnx.py" \
  --metric3d_root "${DA3_ROOT}" \
  --cfg_file "${DA3_MODEL}" \
  --ckpt_file "${DA3_CKPT}" \
  --output_onnx "${onnx_out}" \
  --input_h "${INPUT_H}" \
  --input_w "${INPUT_W}" \
  --opset "${OPSET}" \
  --device cuda

echo "[INFO] Build TensorRT engine (DA3)"
fp16_flag=0
if [[ "${TRT_PRECISION}" == "fp16" ]]; then
  fp16_flag=1
fi

"$DA3_PYTHON" "$TOOLS_DIR/build_trt_engine_from_onnx.py" \
  --onnx "${onnx_out}" \
  --engine "${engine_out}" \
  --workspace_mib "${WORKSPACE_MIB}" \
  --fp16 "${fp16_flag}" \
  --timing_cache "${TIMING_CACHE}" \
  --verbose 0

echo "[OK] ${engine_out}"
ls -lh "${engine_out}"
