#!/usr/bin/env python3
"""MSC-RAD4R wheel SPEED file for the OKVIS2-wheel speed input mode (wheel_input_mode: speed).

usage: msc_rad4r_bag_to_speed.py <sequence.bag> <euroc_dataset_dir> [--vmax V] [--hold-s 1.0] [--max-hold-mps 1.5]
       writes <euroc_dataset_dir>/wheel0/speed.csv  (#timestamp[ns],v_left[m/s],v_right[m/s])

Pipeline (2026-09-15, owner decisions; every step is CAUSAL and GT-free):
  1. read /wheel_left, /wheel_right (TwistStamped twist.linear.x, vendor per-wheel speed, ~100 Hz)
  2. assert identical left/right timestamps
  3. NO left/right scale correction (RIGHT_SCALE = 1.0)
  4. optional --vmax V: samples outside [0, V] m/s are sensor glitches -> hold the last valid value
  5. causal despike: TRAILING 5-sample median  v'[i] = median(v[i-4..i])  (no future samples)
  6. speed stop gate: if the vendor value is held (identical float) for >= --hold-s seconds AND the held value is
     <= --max-hold-mps, the wheel is stopped -> v = 0 from that moment until the value changes. Left/right independent.
The estimator integrates v*dt itself; nothing here is integrated, rounded or filtered non-causally.
"""
import sys, numpy as np
from pathlib import Path
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

def arg(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default

bag = Path(sys.argv[1]); dst = Path(sys.argv[2])
VMAX = arg("--vmax", None) if "--vmax" in sys.argv else None
HOLD_S = arg("--hold-s", 1.0)
MAX_HOLD = arg("--max-hold-mps", 1.5)
(dst / "wheel0").mkdir(parents=True, exist_ok=True)

ts = get_typestore(Stores.ROS1_NOETIC)
wl, wr = [], []
with Reader(bag) as r:
    conns = [c for c in r.connections if c.topic in ("/wheel_left", "/wheel_right")]
    for conn, _, raw in r.messages(connections=conns):
        m = ts.deserialize_ros1(raw, conn.msgtype)
        # header stamp (same clock as cam0/imu0 and as the counts converter); the bag record time differs L/R by up to 0.35 ms
        t = int(m.header.stamp.sec) * 10**9 + int(m.header.stamp.nanosec)
        (wl if conn.topic == "/wheel_left" else wr).append((t, float(m.twist.linear.x)))
wl.sort(); wr.sort()
n = min(len(wl), len(wr)); wl, wr = wl[:n], wr[:n]
tl = np.array([x[0] for x in wl], dtype=np.int64); tr = np.array([x[0] for x in wr], dtype=np.int64)
assert np.array_equal(tl, tr), "left/right wheel timestamps differ"
wl = np.array([[x[0], x[1]] for x in wl], dtype=float); wr = np.array([[x[0], x[1]] for x in wr], dtype=float)
t_s = tl.astype(float) / 1e9

def process(v):
    v = v.copy()
    stats = {}
    if VMAX is not None:
        bad = (v < 0.0) | (v > VMAX)
        for i in np.flatnonzero(bad):
            v[i] = v[i - 1] if i > 0 else 0.0
        stats["glitch_replaced"] = int(bad.sum())
    # causal trailing median (window 5)
    o = v.copy()
    for i in range(len(v)):
        o[i] = np.median(v[max(0, i - 4):i + 1])
    v = o
    # speed hold gate (causal): identical value for >= HOLD_S and held value <= MAX_HOLD -> 0
    out = v.copy(); start = 0; frozen = 0; events = []
    for i in range(1, len(v)):
        if v[i] != v[i - 1]:
            if frozen and events and events[-1][2] is None:
                events[-1][2] = t_s[i]
            start = i
            continue
        if t_s[i] - t_s[start] >= HOLD_S and abs(v[i]) <= MAX_HOLD:
            if not (events and events[-1][2] is None):
                events.append([t_s[start], float(v[i]), None])
            out[i] = 0.0; frozen += 1
    if events and events[-1][2] is None:
        events[-1][2] = t_s[-1]
    stats["frozen_samples"] = frozen
    stats["stops"] = [(round(a - t_s[0], 1), round(b - a, 1), round(h, 2)) for a, h, b in events]
    return out, stats

vL, sL = process(wl[:, 1]); vR, sR = process(wr[:, 1])
with open(dst / "wheel0/speed.csv", "w") as f:
    f.write("#timestamp[ns],v_left[m/s],v_right[m/s]\n")
    for k in range(n):
        f.write(f"{tl[k]},{vL[k]:.6f},{vR[k]:.6f}\n")
dt = np.diff(t_s)
print(f"speed.csv: {n} rows | RIGHT_SCALE 1.0 | vmax {VMAX} | trailing median 5 | gate hold>={HOLD_S}s, held<={MAX_HOLD} m/s "
      f"| dist(end-of-interval, as OKVIS speed mode) L {np.sum(vL[1:]*dt):.3f} m R {np.sum(vR[1:]*dt):.3f} m "
      f"| (start-of-interval L {np.sum(vL[:-1]*dt):.3f} R {np.sum(vR[:-1]*dt):.3f}) | L {sL} | R {sR}")
