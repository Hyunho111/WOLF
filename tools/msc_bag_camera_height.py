#!/usr/bin/env python3
"""Measure camera height above ground for an MSC-RAD4R sequence, from the bag's LiDAR alone (no GT).
Fits the ground plane in the LiDAR frame (RANSAC + SVD refine) over N frames, then converts to camera height using
the sequence's camera-LiDAR extrinsic (t_cl = LiDAR position in camera frame; camera y is down).
Usage: msc_bag_camera_height.py <bag> <CALIBRATION_CAMERA_LIDAR.txt> [n_frames]"""
import sys, re, numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
bag, calib = sys.argv[1], sys.argv[2]
NF = 14 if calib == "--offset" else (int(sys.argv[3]) if len(sys.argv)>3 else 14)
# calib may be a CALIBRATION_CAMERA_LIDAR.txt path, or "--offset <m>" giving the LiDAR-above-camera height
# directly (used for the URBAN category, whose author calibration file is no longer on disk: its value 0.315 m is
# the one measured in 2026-09-08j, LiDAR 1.885 m -> camera 1.570 m, and is category-level per the dataset design).
if calib == "--offset":
    t_cl = np.array([0.0, -float(sys.argv[3]), 0.0]); NF = int(sys.argv[4]) if len(sys.argv) > 4 else 14
else:
    txt=open(calib).read()
    nums=[float(x) for x in re.findall(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", txt)]
    R_cl=np.array(nums[:9]).reshape(3,3); t_cl=np.array(nums[9:12])
ts=get_typestore(Stores.ROS1_NOETIC); rng=np.random.default_rng(0); hs=[]
with Reader(bag) as r:
    conns=[c for c in r.connections if c.topic=="/ouster/points"]; total=conns[0].msgcount if conns else 0
    step=max(1,total//NF); i=0
    for conn,_,raw in r.messages(connections=conns):
        i+=1
        if i % step: continue
        m=ts.deserialize_ros1(raw, conn.msgtype)
        off={f.name:f.offset for f in m.fields}; ps=m.point_step; n=m.width*m.height
        buf=np.frombuffer(m.data, dtype=np.uint8).reshape(n, ps)
        P=np.column_stack([buf[:,off[c]:off[c]+4].copy().view(np.float32).ravel() for c in ("x","y","z")]).astype(float)
        P=P[np.isfinite(P).all(1)]; d=np.linalg.norm(P,axis=1)
        G=P[(d>3)&(d<20)&(P[:,2]<-1.0)&(np.abs(P[:,1])<5)]
        if len(G)<300: continue
        best=None
        for _ in range(300):
            s=G[rng.choice(len(G),3,replace=False)]; nn=np.cross(s[1]-s[0],s[2]-s[0]); L=np.linalg.norm(nn)
            if L<1e-9: continue
            nn/=L; dd=-nn@s[0]; inl=np.abs(G@nn+dd)<0.06
            if best is None or inl.sum()>best[0]: best=(inl.sum(),inl)
        Gi=G[best[1]]; c=Gi.mean(0); nv=np.linalg.svd(Gi-c)[2][2]; nv=nv if nv[2]>0 else -nv
        hs.append(abs(-nv@c))
        if len(hs)>=NF: break
hs=np.array(hs); h_l=float(np.median(hs)); h_c=h_l + float(t_cl[1])   # camera y is down: LiDAR above camera by -t_cl[1]
print(f"frames {len(hs)} | LiDAR height {h_l:.3f} m (p10 {np.percentile(hs,10):.3f}, p90 {np.percentile(hs,90):.3f})")
print(f"t_cl (LiDAR in camera frame) = {np.round(t_cl,4).tolist()}  ->  camera height = {h_c:.3f} m")
