#!/usr/bin/env python3
"""MSC-RAD4R wheel channel: freeze the odometry when the vendor speed value is being held.

The dataset's /wheel_left,/wheel_right topics publish a DERIVED speed at 100 Hz. The rim carries 4 pulses per
revolution (~0.5 m apart), so when the vehicle stops no new pulse arrives and the publisher holds its last value
forever -- the channel cannot express zero (measured: URBAN_E0 freezes at 0.3614 m/s for 7.86 s and 0.5795 m/s for
4.54 s, injecting phantom travel).

Detector (GT-free, causal, online-realizable): the converted counts are 1 count = 1 mm, so a held speed makes the
count sequence an exact linear ramp within +-0.5 mm of quantization. Fit a line over the running hold and require
max|residual| <= RESID_MM. Once such a hold has lasted HOLD_S, freeze the counts from that moment on.

HOLD_S = 1.0 s is derived from the sensor, not from GT: with a pulse every ~0.5 m, any speed above 0.5 m/s must
produce a pulse within 1.0 s, so a hold longer than that proves the vehicle is below 0.5 m/s. The first 1.0 s of
each stop is deliberately left untouched -- a causal detector cannot know sooner.

Usage: msc_wheel_stop_gate.py <in wheel0/data.csv> <out wheel0/data.csv> [--hold-s 1.0] [--resid-mm 1.0]
"""
import sys, numpy as np

HOLD_S = float(sys.argv[sys.argv.index("--hold-s") + 1]) if "--hold-s" in sys.argv else 1.0
RESID_MM = float(sys.argv[sys.argv.index("--resid-mm") + 1]) if "--resid-mm" in sys.argv else 1.0
MAX_HOLD_MPS = float(sys.argv[sys.argv.index("--max-hold-mps") + 1]) if "--max-hold-mps" in sys.argv else None
src, dst = sys.argv[1], sys.argv[2]

w = np.loadtxt(src, delimiter=",", skiprows=1)
t = w[:, 0] / 1e9
cols = [w[:, 1].copy(), w[:, 2].copy()]
frozen = np.zeros(len(t), bool)

for c in cols:
    start = 0                      # index where the current candidate hold began
    held_from = None               # index from which we are freezing
    off = 0.0                      # accumulated frozen counts to subtract
    out = c.copy()
    for i in range(1, len(t)):
        # residual of a straight-line fit over [start, i]
        k = slice(start, i + 1)
        if i - start >= 2:
            A = np.polyfit(t[k], c[k], 1)
            resid = np.max(np.abs(np.polyval(A, t[k]) - c[k]))
        else:
            resid = 0.0
        if resid > RESID_MM:       # the ramp broke -> the value changed -> not a hold any more
            start = i
            held_from = None
        elif t[i] - t[start] >= HOLD_S:
            if held_from is None:
                # 2026-09-15 (owner): optional cap on the held speed. A vendor hold is the speed at the LAST pulse
                # before the wheel stopped, bounded by sqrt(2*a*0.5 m) (~1.4 m/s at 2 m/s^2); a ramp steeper than
                # MAX_HOLD_MPS is therefore genuine constant-speed driving, not a hold -> do not freeze.
                slope_mps = abs(A[0]) / 1000.0 if i - start >= 2 else 0.0
                if MAX_HOLD_MPS is None or slope_mps <= MAX_HOLD_MPS:
                    held_from = i
        if held_from is not None and i > held_from:
            off += c[i] - c[i - 1]
            frozen[i] = True
        out[i] = c[i] - off
    c[:] = out

hdr = open(src).readline().strip()
with open(dst, "w") as f:
    f.write(hdr + "\n")
    for i in range(len(t)):
        f.write("%d,%d,%d\n" % (w[i, 0], round(cols[0][i]), round(cols[1][i])))
raw_m = (w[-1, 1] - w[0, 1]) / 1000.0
new_m = (cols[0][-1] - cols[0][0]) / 1000.0
print("%s -> %s | hold>=%.1fs, resid<=%.1fmm | frozen %d/%d samples (%.1f s) | left travel %.1f -> %.1f m (-%.2f m)"
      % (src, dst, HOLD_S, RESID_MM, frozen.sum(), len(t), frozen.sum() * np.median(np.diff(t)), raw_m, new_m, raw_m - new_m))
