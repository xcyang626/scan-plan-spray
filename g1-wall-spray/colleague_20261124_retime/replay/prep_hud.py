#!/usr/bin/env python3
"""Precompute HUD arrays at 100 Hz (isaaclab env: h5py)."""
import os
import numpy as np
import h5py

RET = "/home/yang/桌面/scan-plan-spray/g1-wall-spray/colleague_20261124_retime/trajectory_retimed_kinematics.hdf5"
ORIG = "/home/yang/文档/xwechat_files/wxid_17b0g8k9vrk922_b4da/msg/file/2026-11/trajectory.hdf5"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hud_100hz.npz")
T0, T1 = 35.0, 135.0

with h5py.File(RET, "r") as f:
    t = f["time_s"][:]
    on = f["spray_on"][:].astype(bool)
    tcp = f["tcp_xyz_m"][:][::10]
    imp = f["impact_xyz_m"][:][::10]
    ax = f["spray_axis"][:][::10]
    hact = f["height_actual_m"][:][::10]
    htar = f["height_target_m"][:][::10]
    phase = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["phase"][:]][::10])
    tq = f["time_warp_original_s"][:]
with h5py.File(ORIG, "r") as f:
    to = f["time_s"][:]
    roll = f["tool_roll_about_spray_axis_rad"][:]
    bb = f["gun_body_below_wrist_m"][:]
    bo = f["gun_outlet_below_wrist_m"][:]

tout = np.arange(0.0, 170.0 + 1e-9, 0.01)
old = tout.copy()
ins = (tout >= T0) & (tout <= T1)
old[ins] = np.interp(tout[ins], tq[35000:135000], to[35000:135000])
np.savez(OUT, t=tout, on=on[::10], tcp=tcp, imp=imp, ax=ax, hact=hact, htar=htar,
         phase=phase, roll=np.interp(old, to, roll), bb=np.interp(old, to, bb),
         bo=np.interp(old, to, bo))
print("wrote", OUT, "n", len(tout), "on", int(on[::10].sum()))
