# WOLF runtime presets

The launcher composes 92 supported combinations from **four shared input files**.
There is no complete YAML file per sequence. The existing preset names cover
14 Complex Urban sequences and six MSC sequences, including WOLF, three model
variants and the flat, planar and ROSE comparisons.

| File | Edit here for |
| --- | --- |
| `common.json` | Shared OKVIS2-X camera, IMU, frontend, estimator and output settings; wheel enable |
| `calibrations.json` | Four camera/extrinsic calibration groups, including IMU/body transforms |
| `profiles.json` | Vehicle geometry/input, method, model/engine and two spline-support profiles |
| `sequences.json` | One registry selecting profiles and supported variants for each sequence |

The inputs use JSON so the launcher needs only the Python standard library.
They retain the C++ reader's parameter names. `tools/wolf_config.py` combines
non-overlapping sections and rejects duplicate parameter entries. The launcher
writes ordinary OpenCV YAML as `<output>/okvis2.yaml`; the estimator's input
format is OpenCV YAML. Edit a shared profile once to affect all
sequences that select it. Add a registry entry and the appropriate calibration
for a new sequence; do not copy a complete YAML.

The normal profiles preserve the existing differences: `sparse` uses
`knot_ds_m: 2.0` / `match_s_epsilon_m: 15.0`; `dense` uses `0.5` / `5.0`.
These names describe spline support, not different model inference modes.
Calibration groups are not universal vehicle calibrations. In particular,
`cu_alternate` selects the second CU calibration, and MSC rural/urban have
separate intrinsics. The MSC profiles keep speed input and the 150 feature
threshold. Repetitions share numerical settings and fixed seeds.

Numerical constants for the WOLF calculation are defined in
`okvis_common/include/okvis/WolfRuntimeConstants.hpp`. Count uncertainty is
internal state; MSC speed input derives it from speed uncertainty, sample
interval and distance resolution. The C++ reader ignores unknown keys.

Compared with the [upstream OKVIS2-X config](https://github.com/ethz-mrl/OKVIS2-X/blob/38043e4afe56d9b32a98434cc74e723737dd2bce/config/euroc/okvis2.yaml),
the union of public parameter names is 86: its 63 names plus 23 additions.
Arrays count as one entry; a generated preset contains 77–85 entries. IMU
settings, including required fields when IMU use is false, remain in the shared
inputs. The reader also supports optional path-slope priors, contact-point
offsets, MSC speed-unit conversion and comparison uncertainty settings.

WOLF uses depth-plane fitting, height-based gating and analytic cached wheel
preintegration. Input-validity and uncertainty safeguards include the
low-camera-height fallback. Wheel-cache refresh thresholds are 0.05 and 0.025;
grade/camber uncertainty floors are 1.0/0.25 degrees, with 1.5 degrees for
missing-band uncertainty. The ROSE comparison uses `rose_minus`, without slip
or wheel-dimension estimation. `wheel_factor_model: rose` is not accepted.

Use `tools/run_campaign.sh` to resolve `@TOKEN@` paths. The C++ reader does not
expand tokens or environment variables. Each invocation requires a new output
directory and records hashes of all four inputs plus the rendered YAML in
`run.json`. Normal trajectory outputs remain `okvis2-vio_trajectory.csv` and
`okvis2-vio-final_trajectory.csv`; no scoring tools or metric files are supplied.

```bash
bash tools/run_campaign.sh --list-presets

bash tools/run_campaign.sh \
  --preset cu_u21_ml \
  --dataset /data/urban21_euroc_format/dataset \
  --output /results/cu_u21_ml_run1 \
  --binary ./build/okvis_app_synchronous \
  --model-python /envs/metric3d/bin/python \
  --model-root /models/Metric3D \
  --engine-dir /models/metric3d_engines \
  --dry-run
```

After checking the printed command, repeat without `--dry-run` to execute.
`--prepare-only` writes the configuration and command without launching.
Existing output paths are refused, including prepared directories; repeat with
a new output path, or execute the full `env ...` line printed by the launcher
from the `cwd` recorded in `run.json`. This applies `environment_overrides`
(including DA3's `DA3_PYTHON`/`DA3_ROOT`); the `command` array in `run.json` alone omits this environment setup.
Use a new directory for every repetition. A zero process exit is
recorded as `exited`; it does not certify estimator completion or accuracy.
Inspect the log and outputs. This CLI accepts one explicit run, rather than a
campaign list. Model-free `flat`, `planar` and `rosem` omit the three model flags.

For `cu_u21_da3l`, use the DA3 Python environment (including `omegaconf`), the
Depth-Anything-3 repository root, and the directory of DA3 engines. The launcher
adds that repository's `src` to `PYTHONPATH`. Choose exactly one model Python
environment for each invocation. Specifying a venv executable preserves the
venv path even when it is a symlink.

## Model and confidence selection

All active model presets use the fixed TensorRT backend; there is no `metric3d_backend` configuration key. The model configurations, inference math, input dimensions and engine names are retained.

| Preset suffix | Model | Existing engine filename |
| --- | --- | --- |
| wolf | Metric3D small | `metric3d_small_616x1064_fp16.engine` |
| ml | Metric3D large | `metric3d_large_616x1064_fp16.engine` |
| mg | Metric3D giant2 | `metric3d_giant2_616x1064_fp16.engine` |
| da3l | DA3 metric large | `da3_da3metric-large_560x1280_fp16.engine` |

Selection is stored under `models` in `profiles.json`, using these
`ground_normal_parameters` keys:
`python_executable`, `worker_script`, `metric3d_root`, `metric3d_cfg_file`,
`metric3d_ckpt_file`, `metric3d_trt_engine_file`,
`metric3d_input_h`, `metric3d_input_w`. Each model profile also specifies the model
environment, engine filename and additional launch environment.

The Metric3D worker uses model-predicted depth and normal confidence. Missing
or malformed depth confidence uses a fixed value of 1.0. Wheel-cache refresh
thresholds are fixed internally at 0.05 for control-point changes and 0.025 for
starting-body rotation changes. They have no environment-variable overrides.
Other system/library environment is inherited. WOLF uses depth plane fitting with per-frame uncertainty, look-ahead
normal observations and binary contact constraints. Component-disable, depth
scale correction and uniform-confidence variants are not included.

Model assets are supplied separately. Existing engines can be reused in their
compatible GPU/TensorRT environment. To rebuild using the unchanged export
settings:

```bash
METRIC3D_PYTHON=/envs/metric3d/bin/python METRIC3D_ROOT=/models/Metric3D \
  ENGINE_DIR=/models/metric3d_engines bash tools/build_metric3d_tensorrt_engines.sh
DA3_PYTHON=/envs/da3/bin/python DA3_ROOT=/models/Depth-Anything-3 \
  ENGINE_DIR=/models/da3_engines bash tools/build_depth_anything3_tensorrt_engine.sh
```

The internal C++ launcher passes one common argument list to both workers.
Its `--depth_max_m` value is accepted without use by Metric3D; DA3 uses it
for depth clipping. C++ patch-depth validation uses the same fixed 120 m
limit. This shared-interface argument is retained deliberately and is not a
public YAML tuning key.

The export wrappers retain fp16, opset 17, 8192 MiB workspace and the original
input sizes. They require the selected model Python; they do not activate or
choose an environment automatically.

## Build profile

```bash
cmake -S . -B build -C cmake/WolfRuntime.cmake
cmake --build build --target okvis_app_synchronous -j16
```

The initial cache selects the WOLF runtime features, including `USE_NN=OFF`
and `BUILD_ROS2=OFF`. It does not install dependencies or change the upstream
CMake defaults. The bundled upstream CNN assets are not included.
See [INSTALLATION.md](../../INSTALLATION.md) for dependency installation.
When multiple dependency installations are present, inspect `CMakeCache.txt`;
automatic discovery can select a different OpenCV installation. Use
`-DOpenCV_DIR=/path/to/opencv4/cmake` and, when necessary,
`-DCUDA_cuda_driver_LIBRARY=/path/to/libcuda.so` to select the intended
installed dependencies. The runtime profile does not pin machine paths.

## MSC geometry and preparation boundary

MSC presets cover URBAN_A0, URBAN_A1, URBAN_H0, RURAL_A0, RURAL_A1 and RURAL_B0,
with wolf, planar, flat and rosem arms. The stored IONIQ AE vehicle
geometry uses a 2.70 m wheelbase and 1.564 m rear track. `wheel_base` denotes the
rear track, while `vehicle_wheelbase_m` denotes the longitudinal wheelbase.
The body origin is the rear axle centre on the ground. The platform CAD chain
places the camera 1.580 m ahead of that axle, 0.30 m to the left, and 1.69 m above
the ground. Camera-to-IMU translation is [0.06, 0.30, 0.00] m; camera rotation,
intrinsics and distortion are retained from the sequence/category calibration.
The configuration preserves this geometry; it is not estimated from trajectory
accuracy or ground truth.

Use the prepared **speed** dataset: `wheel0/speed.csv` beside the camera data.
Materialize any named MSC preset using `--prepare-only`.
Use `msc_rad4r_bag_to_euroc.py` and `msc_rad4r_bag_to_speed.py` for MSC raw-bag
preparation, and `prepare_complex_urban_okvis_mono.py` for Complex Urban.
The retained `msc_counts_to_speed_csv.py` is a TEST-ONLY reconstruction from
quantized counts, not the MSC speed-input preparation path. The count-domain
`msc_wheel_stop_gate.py` and geometry helper `msc_bag_camera_height.py` are
separate utilities; see [DATA_PREPARATION.md](../../DATA_PREPARATION.md).
WOLF consumes the speed input before the additional wheel corrections used for
external baseline exports; do not substitute those external baseline files.
An end-to-end conversion from a newly downloaded raw bag has not been validated.

See the [WOLF README](../../README.md), [license](../../LICENSE) and
[third-party notices](../../THIRD_PARTY.md) for usage and attribution.
Model observations are consumed directly from the live worker.

## Camera tags and fixed plane fitting

The four calibration groups use `camera_type: gray` and `slam_use: okvis`.
Explanatory text is kept outside these values so it cannot activate depth or
virtual-camera flags through suffix matching. The general upstream RGB-D and
virtual-camera APIs remain available for their separate applications.

Plane fitting uses an internal 2–12 m ray-depth band, at least 200 pixels and a
0.3 m RMS residual gate. A rejected fit drops the observation; there is no
head-normal fallback option. Accepted fits whose uncertainty band split is
unavailable still use the 1.5 degree uncertainty fallback. These constants are
in `WolfRuntimeConstants.hpp`. Model-free comparison profiles do not require
model settings; model profiles select one of the four supported models.
