#!/usr/bin/env bash
# Usage: run_metric3d.sh <small|large|giant2> [worker arguments...]
set -euo pipefail
BACKBONE="${1:?backbone: small|large|giant2}"; shift
case "$BACKBONE" in small|large|giant2) ;; *) echo "bad backbone $BACKBONE" >&2; exit 2;; esac
: "${METRIC3D_PYTHON:?Set METRIC3D_PYTHON to the model environment Python executable}"
: "${METRIC3D_ROOT:?Set METRIC3D_ROOT to the Metric3D repository}"
TOOLS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$METRIC3D_PYTHON" "$TOOLS_DIR/metric3d_ground_normal_worker.py" \
  --metric3d_root "$METRIC3D_ROOT" \
  --cfg_file "mono/configs/HourglassDecoder/vit.raft5.${BACKBONE}.py" \
  --ckpt_file "$METRIC3D_ROOT/weight/metric_depth_vit_${BACKBONE}_800k.pth" \
  --input_h 616 --input_w 1064 "$@"
