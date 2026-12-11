#!/usr/bin/env python3
"""MSC-RAD4R: build the full EuRoC layout from the sequence bag ALONE (images + IMU + wheel + RTK GT).
Usage (gdown venv python, has rosbags/cv2): msc_rad4r_bag_to_euroc.py <bag> <out_dataset_dir> [--max N]
Topics: /camera_array/left/image_raw, /imu/data, /wheel_left, /wheel_right, /fix (RTK NavSatFix).
Wheel: twist.linear.x = speed [m/s] -> synthetic counts, 1 count = 1 mm (encoder_resolution 1000, diameter 1/pi m),
right wheel divided by RIGHT_SCALE (straight-segment median vR/vL, recomputed per sequence).
GT: RTK lat/lon/alt -> local ENU at the first fix, written as 13-col global_pose.csv (identity rotation)."""
import sys, math, numpy as np
from pathlib import Path
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
import cv2
bag=Path(sys.argv[1]); dst=Path(sys.argv[2]); mx=int(sys.argv[sys.argv.index("--max")+1]) if "--max" in sys.argv else 0
ts=get_typestore(Stores.ROS1_NOETIC)
COLOR="--color" in sys.argv   # 2026-09-24: write 3-channel BGR PNGs (t12); default keeps the grayscale conversion
encs=set()
for d in ("cam0/data","imu0","wheel0"): (dst/d).mkdir(parents=True, exist_ok=True)
def st(m): return int(m.header.stamp.sec)*1_000_000_000+int(m.header.stamp.nanosec)
imu=[]; wl=[]; wr=[]; rtk=[]; cam=[]
with Reader(bag) as r:
    topics={c.topic for c in r.connections}
    need={"/camera_array/left/image_raw","/imu/data","/wheel_left","/wheel_right","/fix"}
    missing=need-topics; assert not missing, f"bag lacks topics: {missing}"
    conns=[c for c in r.connections if c.topic in need]
    n_img=0
    for conn,_,raw in r.messages(connections=conns):
        m=ts.deserialize_ros1(raw, conn.msgtype); t=st(m)
        if conn.topic=="/imu/data": imu.append((t,m.angular_velocity.x,m.angular_velocity.y,m.angular_velocity.z,m.linear_acceleration.x,m.linear_acceleration.y,m.linear_acceleration.z,m.orientation.w,m.orientation.x,m.orientation.y,m.orientation.z))
        elif conn.topic=="/wheel_left": wl.append((t,m.twist.linear.x))
        elif conn.topic=="/wheel_right": wr.append((t,m.twist.linear.x))
        elif conn.topic=="/fix": rtk.append((t,m.latitude,m.longitude,m.altitude,m.status.status))
        else:
            if mx and n_img>=mx: continue
            enc=m.encoding; buf=np.frombuffer(m.data,np.uint8); encs.add(enc)
            if COLOR:
                # 2026-09-24 (t12): keep the colour. bgr8 as-is, rgb8 -> BGR, bayer -> demosaic (OpenCV RG naming), mono8 -> 1 ch.
                if enc=="bgr8": img=buf.reshape(m.height,m.width,3).copy()
                elif enc=="rgb8": img=cv2.cvtColor(buf.reshape(m.height,m.width,3), cv2.COLOR_RGB2BGR)
                elif enc=="mono8": img=buf.reshape(m.height,m.width)
                elif enc.startswith("bayer"): img=cv2.cvtColor(buf.reshape(m.height,m.width), cv2.COLOR_BayerRG2BGR)
                else: raise SystemExit(f"unhandled encoding {enc}")
            elif enc=="bgr8": img=cv2.cvtColor(buf.reshape(m.height,m.width,3), cv2.COLOR_BGR2GRAY)
            elif enc=="rgb8": img=cv2.cvtColor(buf.reshape(m.height,m.width,3), cv2.COLOR_RGB2GRAY)
            elif enc=="mono8": img=buf.reshape(m.height,m.width)
            elif enc.startswith("bayer"): img=cv2.cvtColor(buf.reshape(m.height,m.width), cv2.COLOR_BayerRG2GRAY)
            else: raise SystemExit(f"unhandled encoding {enc}")
            cv2.imwrite(str(dst/"cam0/data"/f"{t}.png"), img); cam.append(t); n_img+=1
imu=np.array(sorted(imu)); wl=np.array(sorted(wl)); wr=np.array(sorted(wr)); rtk=np.array(sorted(rtk), dtype=object); cam=np.array(sorted(cam),dtype=np.int64)
with open(dst/"cam0/data.csv","w") as f:
    f.write("#timestamp [ns],filename\n"); [f.write(f"{t},{t}.png\n") for t in cam]
k=np.concatenate([[True],np.diff(imu[:,0])>0]); imu=imu[k]
with open(dst/"imu0/data.csv","w") as f:
    f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
    for r_ in imu: f.write(f"{int(r_[0])},{r_[1]:.8f},{r_[2]:.8f},{r_[3]:.8f},{r_[4]:.8f},{r_[5]:.8f},{r_[6]:.8f}\n")
# full IMU record (adds the AHRS orientation quaternion published by the Xsens MTi-630) for later use
with open(dst/"imu0/imu_full.csv","w") as f:
    f.write("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z,q_w,q_x,q_y,q_z\n")
    for r_ in imu: f.write(f"{int(r_[0])},"+",".join(f"{v:.8f}" for v in r_[1:11])+"\n")
VMAX=float(sys.argv[sys.argv.index("--vmax")+1]) if "--vmax" in sys.argv else None
def despike(v):
    if VMAX is not None:
        # 2026-09-14 (review item 2): samples outside [0, VMAX] are sensor glitches (vendor bursts of 40 m/s while
        # driving at 5-10 m/s). Mark them invalid and hold the last valid value, so a burst of >=3 consecutive
        # glitches can no longer survive the median filter below and be integrated into phantom travel.
        v=v.copy(); bad=(v<0.0)|(v>VMAX)
        for i in np.flatnonzero(bad): v[i]=v[i-1] if i>0 else 0.0
        print(f"despike: {int(bad.sum())} samples outside [0,{VMAX}] m/s replaced by the last valid value")
    v=np.clip(v,0.0,40.0); o=v.copy()
    for i in range(2,len(v)-2): o[i]=np.median(v[i-2:i+3])
    return o
tl=wl[:,0].astype(np.int64); vl=despike(wl[:,1]); tr=wr[:,0].astype(np.int64); vr=despike(wr[:,1])
n=min(len(tl),len(tr)); tl,vl,tr,vr=tl[:n],vl[:n],tr[:n],vr[:n]
assert np.array_equal(tl,tr), "left/right wheel timestamps differ -- index pairing would misalign the wheels"   # 2026-09-14 review item 3
wz=np.interp(tl.astype(float), imu[:,0].astype(float), imu[:,3])
if "--right-scale" in sys.argv:
    # 2026-09-14: fixed value (1.0 = raw vendor speeds, no L/R calibration). The default below is a
    # whole-sequence statistic (offline self-calibration, ledger 09-13n) kept only for reproducing t8.
    RS=float(sys.argv[sys.argv.index("--right-scale")+1])
else:
    m=(np.abs(wz)<0.01)&(vl>2.0)&(vr>2.0); RS=float(np.median(vr[m]/vl[m])) if m.sum()>200 else 1.0
vr=vr/RS
def counts(t,v):
    dt=np.diff(t)/1e9; return np.round(np.concatenate([[0.0],np.cumsum(v[:-1]*dt)])*1000.0).astype(np.int64)
cl,cr=counts(tl,vl),counts(tr,vr)
with open(dst/"wheel0/data.csv","w") as f:
    f.write("#timestamp[ns],left_count,right_count\n")
    for i in range(n): f.write(f"{tl[i]},{cl[i]},{cr[i]}\n")
lat=np.radians(np.array([r_[1] for r_ in rtk],dtype=float)); lon=np.radians(np.array([r_[2] for r_ in rtk],dtype=float)); alt=np.array([r_[3] for r_ in rtk],dtype=float); tg=np.array([r_[0] for r_ in rtk],dtype=np.int64)
a=6378137.0; e2=6.69437999014e-3; N=a/np.sqrt(1-e2*np.sin(lat[0])**2); M=a*(1-e2)/(1-e2*np.sin(lat[0])**2)**1.5
x=(lon-lon[0])*(N+alt[0])*np.cos(lat[0]); y=(lat-lat[0])*(M+alt[0]); z=alt-alt[0]
with open(dst/"global_pose.csv","w") as f:
    for i in range(len(tg)): f.write(f"{tg[i]},1,0,0,{x[i]:.4f},0,1,0,{y[i]:.4f},0,0,1,{z[i]:.4f}\n")
path=float(np.sum(np.hypot(np.diff(x),np.diff(y))))
print(f"image encodings seen: {sorted(encs)} | colour={COLOR}")
print(f"cam0 {len(cam)} imgs | imu0 {len(imu)} rows {1e9/np.median(np.diff(imu[:,0])):.0f} Hz | wheel0 {n} rows, dist L {cl[-1]/1000:.1f} m R {cr[-1]/1000:.1f} m, right_scale {RS:.4f}"
      f" | GT {len(tg)} rows, path {path:.0f} m, z span {z.max()-z.min():.1f} m, fix status {int(np.median([r_[4] for r_ in rtk]))}")
