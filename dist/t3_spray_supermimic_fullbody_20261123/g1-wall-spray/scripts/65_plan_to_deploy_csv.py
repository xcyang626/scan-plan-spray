# -*- coding: utf-8 -*-
"""计划 -> 部署 CSV (含逐帧站高) —— 供 make_stand_arm_100_action.py 直通生成.

列: time_s, stand_height_target_m, waist_yaw/roll/pitch_joint, 右臂 7 关节.
站高取 trajectory.npz 的 pelvis(逐帧), 时间取 t_wp. 动作直通(不改时序/不钳位).

用法:
  python3 scripts/65_plan_to_deploy_csv.py --plan station/t3_plans/<plan> \
      --out <deploy_dir>/tiangong3_joint_trajectory_10.csv
"""
import argparse
import json
import os

import numpy as np

WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM = ["shoulder_pitch_r_joint", "shoulder_roll_r_joint",
       "shoulder_yaw_r_joint", "elbow_pitch_r_joint", "elbow_yaw_r_joint",
       "wrist_pitch_r_joint", "wrist_roll_r_joint"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = os.path.abspath(a.plan)
    d = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    q = d["q"].astype(float)
    t = d["t_wp"].astype(float)
    pz = d["pelvis"].astype(float)
    n = len(q)
    if len(t) != n or len(pz) != n:
        raise SystemExit(f"长度不一致 q{n} t{len(t)} pz{len(pz)}")
    if abs(t[0]) > 1e-9:
        t = t - t[0]
    if np.any(np.diff(t) <= 0):
        raise SystemExit("t_wp 非严格递增")
    if not np.all(np.isfinite(q)):
        raise SystemExit("q 含非有限值")
    cols = ["time_s", "stand_height_target_m", *WAIST, *ARM]
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(cols) + "\n")
        for i in range(n):
            vals = [f"{t[i]:.6f}", f"{pz[i]:.6f}"] + \
                   [f"{v:.6f}" for v in q[i]]
            f.write(",".join(vals) + "\n")
    # 摘要
    dq = np.abs(np.diff(q, axis=0)).max(1) if n > 1 else np.zeros(1)
    dur = float(t[-1])
    print(f"[65] {n} 点 {dur:.2f}s 站高 {pz.min():.3f}~{pz.max():.3f} "
          f"腰 yaw {np.degrees(np.ptp(q[:,0])):.1f}° 最大步 {dq.max():.4f} rad "
          f"({dq.max()/(np.median(np.diff(t))):.2f} rad/s @中位dt)")
    print(f"[65] 列: {cols}")
    print("[65] out", out)


if __name__ == "__main__":
    main()