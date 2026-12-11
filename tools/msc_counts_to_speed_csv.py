#!/usr/bin/env python3
"""TEST-ONLY: derive wheel0/speed.csv from an existing counts file (wheel0/data.csv, 1 count = 1 mm) so the
speed input mode of OKVIS2-wheel can be validated against the counts mode WITHOUT the original bag.

usage: msc_counts_to_speed_csv.py <counts_dataset_dir> <out_dataset_dir>
  v(t_k) = 0.001 * (count_k - count_{k-1}) / (t_k - t_{k-1})   (first sample: 0)
Because the counts were rounded to 1 mm, v carries +-0.1 m/s quantisation at 10 ms; integrating it back
reproduces the counts to <= 1 mm. This file is NOT a proper speed input for results (the real one comes from the
bag via msc_rad4r_bag_to_speed.py, with causal despike and the speed gate); it only proves the adapter is lossless.
The other sensors (cam0, imu0, global_pose.csv) are symlinked from the source dataset.
"""
import sys, os, numpy as np
from pathlib import Path
src = Path(sys.argv[1]); dst = Path(sys.argv[2])
(dst / "wheel0").mkdir(parents=True, exist_ok=True)
for f in ("cam0", "imu0", "global_pose.csv"):
    link = dst / f
    if not link.exists():
        os.symlink(os.path.realpath(src / f), link)
w = np.loadtxt(src / "wheel0/data.csv", delimiter=",", skiprows=1)
t = w[:, 0].astype(np.int64); ts = t / 1e9
vL = np.zeros(len(t)); vR = np.zeros(len(t))
dt = np.diff(ts); ok = dt > 0
vL[1:][ok] = 0.001 * np.diff(w[:, 1])[ok] / dt[ok]
vR[1:][ok] = 0.001 * np.diff(w[:, 2])[ok] / dt[ok]
with open(dst / "wheel0/speed.csv", "w") as f:
    f.write("#timestamp[ns],v_left[m/s],v_right[m/s]\n")
    for k in range(len(t)):
        f.write(f"{t[k]},{vL[k]:.6f},{vR[k]:.6f}\n")
sL = np.sum(vL[1:] * dt); sR = np.sum(vR[1:] * dt)
print(f"speed.csv (TEST): {len(t)} rows | reintegrated L {sL:.3f} m vs counts {w[-1,1]/1000:.3f} | R {sR:.3f} vs {w[-1,2]/1000:.3f}")
