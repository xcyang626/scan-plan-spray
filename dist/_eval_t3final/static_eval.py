#!/usr/bin/env python3
"""新策略包：参考动作库/规划轨迹静态评估（不需要 mjlab）。

口径沿用 t3 喷涂既有评价体系：
- 喷嘴点 = wrist_roll_r_link + R * nozzle_offset_wrist([0,0.1,0])
- 喷雾轴 = R * nozzle_axis_wrist([0,0,-1])；alpha = 90 - angle(axis, +x)
- 站距 = wall_x - nozzle_x
- 平滑 = |dq|/dt、动作二阶差分；限位裕量按 URDF
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

PKG = Path("/home/yang/桌面/scan-plan-spray/dist/t3_spray_supermimic_fullbody_20261123")
NEW = Path("/home/yang/桌面/scan-plan-spray/dist/_inspect_t3final/t3_spray_final_policy_20261124")

def rot_wxyz(q):
    # q: (N,4) wxyz -> (N,3,3)
    w,x,y,z = q.T
    return np.stack([
        np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],-1),
        np.stack([2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],-1),
        np.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],-1),
    ],1)

def urdf_limits():
    import xml.etree.ElementTree as ET
    out={}
    for j in ET.parse(PKG/"tiangong3_urdf/urdf/tiangong3.urdf").getroot().iter("joint"):
        if j.get("type")!="revolute": continue
        lim=j.find("limit")
        if lim is not None: out[j.get("name")]=(float(lim.get("lower")),float(lim.get("upper")))
    return out

def pct(x, p):
    return float(np.percentile(x, p))

def main():
    meta = json.loads((NEW/"trajectory/motion/plan_0p7x1p0_35cm.json").read_text())
    d = np.load(NEW/"trajectory/motion/plan_0p7x1p0_35cm.npz")
    plan = np.load(NEW/"trajectory/plan/trajectory.npz")
    wall_x = float(meta["wall_x"]); off = np.asarray(meta["nozzle_offset_wrist"], float)
    n = np.array([1.0,0.0,0.0])
    fps = float(d["fps"]); T = d["joint_pos"].shape[0]
    print(f"motion: {T} frames @ {fps} Hz = {T/fps:.2f} s, joints {d['joint_pos'].shape[1]}, bodies {d['body_pos_w'].shape[1]}")
    print(f"plan:   {plan['q'].shape[0]} points, {float(plan['t_wp'][-1]):.2f} s")
    print("motion keys:", ", ".join(d.files))

    names = meta["joint_names"]; wname = meta["wrist_body"]
    bi = list(meta["body_names"]).index(wname)
    R = rot_wxyz(d["body_quat_w"][:, bi])
    wrist_p = d["body_pos_w"][:, bi]
    noz = wrist_p + np.einsum("nij,j->ni", R, off)
    axis = np.einsum("nij,j->ni", R, np.array([0.0,0.0,-1.0]))
    alpha = 90.0 - np.degrees(np.arccos(np.clip(axis @ n, -1, 1)))
    standoff = wall_x - noz[:,0]

    # 与 npz 里生成器存的喷嘴/角核对
    noz_err_self = np.linalg.norm(noz - d["nozzle_pos_w"], axis=1)
    alpha_err_self = np.abs(alpha - d["angle_ref_deg"])

    # 与规划器原始 nozzle_xyz 对齐（按时间线性插值）
    t = np.arange(T)/fps
    tp = plan["t_wp"]; pxyz = plan["nozzle_xyz"]
    ref = np.stack([np.interp(t, tp, pxyz[:,k]) for k in range(3)],1)
    plan_err = np.linalg.norm(noz - ref, axis=1)

    q = d["joint_pos"]; qd = d["joint_vel"]
    dt = 1.0/fps
    dq = np.abs(np.diff(q,axis=0))/dt
    ddq = np.abs(np.diff(q,2,axis=0))/dt**2
    lim = urdf_limits()
    margins=[]
    for i,nm in enumerate(names):
        if nm in lim:
            lo,hi = lim[nm]; margins.append(min(q[:,i].min()-lo, hi-q[:,i].max()))
    rootz = d["root_pos_w"][:,2]
    # 脚踝高度（最低脚）
    foot_idx = [list(meta["body_names"]).index(x) for x in ("ankle_roll_l_link","ankle_roll_r_link")]
    footz = d["body_pos_w"][:, foot_idx, 2]

    out = {
      "frames": int(T), "duration_s": round(T/fps,2), "fps": fps, "joints": int(q.shape[1]),
      "nozzle_vs_stored_mm": {"max": float(noz_err_self.max()*1000), "mean": float(noz_err_self.mean()*1000)},
      "alpha_vs_stored_deg": {"max": float(alpha_err_self.max())},
      "nozzle_vs_plan_mm": {"mean": float(plan_err.mean()*1000), "p95": pct(plan_err,95)*1000, "max": float(plan_err.max()*1000)},
      "alpha_deg": {"min": float(alpha.min()), "mean": float(alpha.mean()), "p05": pct(alpha,5)},
      "alpha_ge60_ratio": float((alpha>=60).mean()),
      "standoff_m": {"mean": float(standoff.mean()), "min": float(standoff.min()), "max": float(standoff.max())},
      "standoff_dev_mm": {"p95": pct(np.abs(standoff-0.35),95)*1000, "max": float(np.abs(standoff-0.35).max()*1000)},
      "joint_vel_rad_s": {"max": float(np.abs(qd).max()), "p99": pct(np.abs(qd),99)},
      "joint_dq_rad_s": {"max": float(dq.max()), "p99": pct(dq,99)},
      "joint_ddq_rad_s2": {"p99": pct(ddq,99), "max": float(ddq.max())},
      "joint_limit_margin_rad": float(min(margins)),
      "root_z_m": {"min": float(rootz.min()), "max": float(rootz.max())},
      "foot_min_z_m": {"min": float(footz.min()), "max": float(footz.max())},
      "coverage": {"u_m": [float((wall_x*0+noz[:,1]).min()), float(noz[:,1].max())],
                   "v_m": [float(noz[:,2].min()), float(noz[:,2].max())]},
      "path_len_m": float(d["path_s"][-1]),
      "speed_mps": float(d["path_s"][-1]/(T/fps)),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (NEW/"static_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
