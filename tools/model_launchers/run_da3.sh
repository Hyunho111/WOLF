#!/usr/bin/env bash
# DA3 requires its own Python environment (including omegaconf for torch).
set -euo pipefail
: "${DA3_PYTHON:?Set DA3_PYTHON to the DA3 environment Python executable}"
: "${DA3_ROOT:?Set DA3_ROOT to the Depth-Anything-3 repository}"
TOOLS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$DA3_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$DA3_PYTHON" "$TOOLS_DIR/depth_anything3_ground_normal_worker.py" \
  --metric3d_root "$DA3_ROOT/src" \
  --cfg_file da3metric-large --ckpt_file depth-anything/DA3METRIC-LARGE \
  --da3_model_name da3metric-large --input_h 560 --input_w 1280 "$@"
