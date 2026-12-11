# WOLF input preparation

Run these commands from the repository root. Use the preset for the matching
sequence: camera calibration, wheel geometry and camera height are sequence
specific. List the available presets with:

```bash
python3 tools/run_wolf.py --list-presets
```

## Python environment

The Complex Urban preparation script uses the Python standard library.
The MSC bag converters require `numpy`, `opencv-python` and `rosbags` in the
same Python environment. The preprocessing checks used Python 3.10,
NumPy 2.2.6, OpenCV 4.11.0.86 and rosbags 0.11.1. This is a tested combination,
not a complete environment specification for model inference or estimator builds.
Set `DATA_PYTHON` to that environment's Python executable.

## Complex Urban

Extract the sequence's image and sensor archives first. Build a fresh input
directory from its timestamp-named left images (`image/stereo_left/*.png`),
IMU CSV and `sensor_data/encoder.csv`. Use the original Bayer images without
demosaicing or rectification; do not substitute a differently processed image set.

Choose the IMU file by its contents, not an assumed filename. The accepted
17-column order is `timestamp, qx, qy, qz, qw, ex, ey, ez, gx, gy, gz, ax, ay,
az, mx, my, mz`; timestamps are nanoseconds, gyroscope values rad/s and
acceleration values m/s². An already compatible seven-column file
(`timestamp, gx, gy, gz, ax, ay, az`) is also accepted. The original distribution
filename of the IMU CSV has not been verified; set `CU_IMU_CSV` to the file you
have checked against this layout.

The preparation script rewrites CSV files and creates `.bak` backups by default,
preserving any existing backup. Work in a new destination, with existing parent
directories. The commands below copy the input files:

```bash
export DATA_PYTHON=/path/to/python
export CU_IMAGES=/path/to/urban19/image/stereo_left
export CU_IMU_CSV=/path/to/sequence_imu.csv
export CU_DATASET=/path/to/new/urban19-prepared
export CU_ENCODER=/path/to/urban19/sensor_data/encoder.csv

(
  set -e
  mkdir -- "$CU_DATASET"  # fails if the destination already exists
  mkdir -p -- "$CU_DATASET/cam0/data" "$CU_DATASET/imu0"
  cp -a -- "$CU_IMAGES/." "$CU_DATASET/cam0/data/"
  cp -- "$CU_IMU_CSV" "$CU_DATASET/imu0/data.csv"
  "$DATA_PYTHON" tools/prepare_complex_urban_okvis_mono.py \
    "$CU_DATASET" --encoder-csv "$CU_ENCODER"
)
```

The tool sorts image filenames into `cam0/data.csv`, converts a 17-column IMU
record to timestamp plus gyro/acceleration columns, and copies timestamp,
left count and right count from the encoder CSV into `wheel0/data.csv`.
An already compatible seven-column IMU file is left unchanged. CU presets use
the default `wheel_input_mode: counts`; encoder values are counts, not metres
per second.

For an existing EuRoC-format directory, make a separate copy and run the same
preparation command on that copy. The tool does not extract a raw bag or verify
sensor synchronization. Check the converted input layout before running WOLF.

## MSC-RAD4R

Use a ROS1 sequence bag containing `/camera_array/left/image_raw`, `/imu/data`,
`/wheel_left`, `/wheel_right` and `/fix`. Choose a fresh output directory:

```bash
export DATA_PYTHON=/path/to/python
export MSC_BAG=/path/to/URBAN_A0.bag
export MSC_DATASET=/path/to/new/MSC_URBAN_A0/dataset

"$DATA_PYTHON" tools/msc_rad4r_bag_to_euroc.py \
  "$MSC_BAG" "$MSC_DATASET" --right-scale 1.0
"$DATA_PYTHON" tools/msc_rad4r_bag_to_speed.py \
  "$MSC_BAG" "$MSC_DATASET" --hold-s 1.0 --max-hold-mps 1.5
```

Run both commands. The first writes grayscale images, camera/IMU CSVs and a
legacy synthetic-count file. Passing `--right-scale 1.0` disables the
whole-sequence right-wheel scale estimate in that converter. Keep the default
grayscale output for the supplied MSC presets.

The second command creates **`wheel0/speed.csv`**, which the MSC presets read
because they explicitly set **`wheel_input_mode: speed`**. It uses the bag's
wheel speeds without left/right scale correction, a trailing five-sample median,
and the causal held-speed stop gate. It does not integrate or round speeds into
encoder counts. Do not substitute the first command's `wheel0/data.csv` or
apply the separate count-domain stop gate to this speed file.

`tools/msc_counts_to_speed_csv.py` is explicitly a TEST-ONLY reconstruction
from quantized counts, and `tools/msc_wheel_stop_gate.py` operates on counts.
Neither replaces the speed-input procedure above for the supplied MSC presets.
The separate count-domain utility accepts input/output count CSV paths and
`--hold-s` (held-count duration, default 1.0 s), `--resid-mm` (allowed count
residual distance, default 1.0 mm), and optional `--max-hold-mps` (maximum held
speed eligible for freezing; no such speed limit when omitted). These options
belong to `msc_wheel_stop_gate.py`, not to the official MSC speed conversion.

For the supplied **RURAL_A0** configuration, add `--vmax 30` to both conversion
commands to apply its recorded spike-handling setting. This setting is specific
to that sequence. Use the matching `msc_rural_a0_*` preset.

The bag converter also writes `imu0/imu_full.csv` and `global_pose.csv` (local ENU
positions from `/fix`, with identity rotation). These are conversion outputs;
`global_pose.csv` is not a complete ground-truth attitude record. Scoring and
paper plotting tools are not included in this package.

## Prepared input layout

```text
dataset/
  cam0/data.csv       # timestamp [ns], filename
  cam0/data/*.png
  imu0/data.csv       # timestamp [ns], gyro xyz [rad/s], acceleration xyz [m/s²]
  wheel0/data.csv     # CU: timestamp [ns], left count, right count
  wheel0/speed.csv    # MSC: timestamp [ns], left speed [m/s], right speed [m/s]
```

`tools/run_wolf.py --preset ... --dataset ... --output ...` uses these prepared
inputs. Model-backed presets additionally require `--model-python`,
`--model-root` and `--engine-dir`; `--dry-run` validates paths without loading a
model or running the estimator. Neither a successful dry run nor these
preprocessing checks establishes full-sequence estimator reproduction.

Use image paths without whitespace. Keep the estimator binary and Python
model workers from the same version.

Full dataset re-conversion has not been validated. Existing dataset files are
not redistributed.
