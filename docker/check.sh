#!/usr/bin/env bash
# Dependency/GPU kernel check; engine preparation separately probes its engine.
set -euo pipefail
cd /opt/WOLF
test -x build/okvis_app_synchronous
test -s build/small_voc.yml.gz
link_report=$(ldd build/okvis_app_synchronous)
printf '%s\n' "$link_report"
if [[ "$link_report" == *'not found'* ]]; then
  exit 1
fi
set +e
usage_output=$(build/okvis_app_synchronous 2>&1)
usage_status=$?
set -e
printf '%s\n' "$usage_output"
[[ "$usage_status" == 1 && "$usage_output" == *'Usage:'* ]]
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for model in metric3d da3; do
  py="/opt/wolf-${model}/bin/python"
  "$py" -m pip check
  "$py" -I -B -c 'import numpy,cv2,torch,torchvision,tensorrt; print(numpy.__version__,cv2.__version__,torch.__version__,torchvision.__version__,tensorrt.__version__); print({m.__name__:m.__file__ for m in [numpy,cv2,torch,tensorrt]}); assert torch.cuda.is_available(), "CUDA is not available"; assert torch.arange(16, device="cuda").sum().item() == 120'
  worker=metric3d_ground_normal_worker.py
  if [[ "$model" == da3 ]]; then
    worker=depth_anything3_ground_normal_worker.py
  fi
  "$py" -B "tools/$worker" --help
done
python3 -B - <<'PY'
import json
from pathlib import Path
import subprocess
paths = []
for name in ['metric3d', 'da3']:
    command = ['/opt/wolf-' + name + '/bin/python', '-I', '-B', '-c',
               'import json,numpy,torch,tensorrt; print(json.dumps([numpy.__version__,numpy.__file__,torch.__file__,tensorrt.__file__]))']
    paths.append(json.loads(subprocess.check_output(command)))
assert paths[0][0] == '2.2.6' and paths[1][0] == '1.26.4', paths
assert paths[0][1] != paths[1][1] and paths[0][2:] == paths[1][2:], paths
assert not Path('/opt/WOLF/build/CMakeCache.txt').exists()
assert not list(Path('/opt/WOLF/build').glob('*.a'))
for name in ['LICENSE', 'THIRD_PARTY.md', 'patches/METRIC3D_LICENSE',
             'external/DBoW2/LICENSE.txt', 'licenses/ROSE_LICENSE']:
    assert (Path('/opt/WOLF') / name).is_file(), name
print('Shared GPU libraries, separate NumPy versions and source notices verified.')
PY
python3 tools/run_wolf.py --list-presets
