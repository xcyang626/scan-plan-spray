#!/usr/bin/env python3
"""Build the full 38-DoF qpos at 100 Hz for the retimed T3 trajectory.

Run with the isaaclab python (h5py + scipy):
  ~/miniconda3/envs/isaaclab/bin/python prep_qpos.py
"""
import os
import numpy as np
import h5py
from scipy.ndimage import map_coordinates

ORIG = "/home/yang/文档/xwechat_files/wxid_17b0g8k9vrk922_b4da/msg/file/2026-11/trajectory.hdf5"
RET = "/home/yang/桌面/scan-plan-spray/g1-wall-spray/colleague_20261124_retime/trajectory_retimed_kinematics.hdf5"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qpos_retimed_100hz.npz")
T0, T1 = 35.0, 135.0

with h5py.File(ORIG, "r") as f:
    t = f["time_s"][:]
    qpos = f["qpos"][:]
    on = f["spray_on"][:].astype(bool)
    phase = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["phase"][:]])
with h5py.File(RET, "r") as f:
    tq = f["time_warp_original_s"][:]
    tcp1k = f["tcp_xyz_m"][:]
    imp1k = f["impact_xyz_m"][:]
    onr = f["spray_on"][:].astype(bool)

i0, i1 = np.where(on)[0][[0, -1]]
tout = np.arange(0.0, 170.0 + 1e-9, 0.01)
old = tout.copy()
ins = (tout >= T0) & (tout <= T1)
old[ins] = np.interp(tout[ins], tq[i0:i1 + 1], t[i0:i1 + 1])

def ic(arr, told):
    idx = told / 0.001
    flat = arr.reshape(len(arr), -1)
    out = np.stack([map_coordinates(flat[:, j], [idx], order=3, mode="nearest")
                    for j in range(flat.shape[1])], 1)
    return out.reshape((len(told),) + arr.shape[1:])

q100 = ic(qpos, old)
tcp100 = tcp1k[::10][:len(tout)]
imp100 = imp1k[::10][:len(tout)]
on100 = onr[::10][:len(tout)]
ph100 = np.array([phase[k] for k in np.clip(np.searchsorted(t, old, side="right") - 1, 0, len(t))])
np.savez(OUT, t=tout, qpos=q100, tcp=tcp100, impact=imp100, spray_on=on100, phase=ph100)
print("wrote", OUT, q100.shape, "finite", np.all(np.isfinite(q100)),
      "base z", q100[:, 2].min(), q100[:, 2].max())
