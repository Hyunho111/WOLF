#!/usr/bin/env bash
# Dependency/GPU visibility check only; does not load an engine or run WOLF.
set -euo pipefail
cd /opt/WOLF
test -x build/okvis_app_synchronous
test -s build/small_voc.yml.gz
link_report=$(ldd build/okvis_app_synchronous)
printf '%s\n' "$link_report"
if [[ "$link_report" == *'not found'* ]]; then
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for model in metric3d da3; do
  py="/opt/wolf-${model}/bin/python"
  "$py" -m pip check
  "$py" -I -B -c 'import numpy,cv2,torch,torchvision,tensorrt; print(numpy.__version__,cv2.__version__,torch.__version__,torchvision.__version__,tensorrt.__version__); assert torch.cuda.is_available(), "CUDA is not available"'
  worker=metric3d_ground_normal_worker.py
  if [[ "$model" == da3 ]]; then
    worker=depth_anything3_ground_normal_worker.py
  fi
  "$py" -B "tools/$worker" --help
done
python3 tools/run_wolf.py --list-presets
