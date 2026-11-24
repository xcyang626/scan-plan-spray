# -*- coding: utf-8 -*-
"""把外部 10 关节 CSV 转成本项目的计划目录 + MuJoCo qpos(38 维), 供 22 回放.

支持两种列序:
  A) 本项目/vendor: time, waist_yaw, waist_roll, waist_pitch, arm7
  B) 外部(2026-11-05): time, waist_yaw, arm7, waist_roll, waist_pitch,
     stand_height_target_m, base_height_actual_m

输出:
  <out>/trajectory.npz             q/pelvis/t_wp/wall_xyz/kind (22 读取)
  <out>/trajectory_meta.json
  <out>/ufo_motion/view/wall_spray_motion.npz   qpos(38)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiangong3_kinematics as T3
import importlib.util as _su

_sp = _su.spec_from_file_location(
    "ns24", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "24_nozzle_nullspace.py"))
NS = _su.module_from_spec(_sp)
_sp.loader.exec_module(NS)
NS.O_USE = np.zeros(3)

ARM = ["shoulder_pitch_r_joint", "shoulder_roll_r_joint",
       "shoulder_yaw_r_joint", "elbow_pitch_r_joint",
       "elbow_yaw_r_joint", "wrist_pitch_r_joint", "wrist_roll_r_joint"]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]


def load_csv(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    names = list(rows[0].keys())
    t = np.array([float(r["time_s"]) for r in rows])
    q = np.zeros((len(rows), 10))
    for k, n in enumerate(WAIST):
        q[:, k] = [float(r[n]) for r in rows]
    for k, n in enumerate(ARM):
        q[:, 3 + k] = [float(r[n]) for r in rows]
    if "stand_height_target_m" in names:
        pz = np.array([float(r["stand_height_target_m"]) for r in rows])
    elif "base_height_actual_m" in names:
        pz = np.array([float(r["base_height_actual_m"]) for r in rows])
    else:
        pz = np.full(len(rows), 0.99)
    return t, q, pz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--base-yaw-deg", type=float, default=0.0)
    a = ap.parse_args()

    t, q, pz = load_csv(a.csv)
    if np.any(np.diff(t) <= 0):
        raise SystemExit("time_s 不是严格递增")
    n = int(round(t[-1] * a.fps)) + 1
    t30 = np.arange(n) / a.fps
    t30 = t30[t30 <= t[-1] + 1e-9]
    q30 = np.column_stack([np.interp(t30, t, q[:, k]) for k in range(10)])
    pz30 = np.interp(t30, t, pz)

    leg = T3.leg_ik(pz30)
    qleg, ok = leg["q"], leg["ok"]
    if not np.all(ok):
        bad = np.where(~ok)[0]
        raise SystemExit(f"腿 IK 不可达: {len(bad)} 帧, 骨盆高 "
                         f"{pz30[bad].min():.3f}~{pz30[bad].max():.3f}m")
    q6 = np.zeros((len(pz30), 6))
    q6[:, 0] = qleg[:, 0]; q6[:, 1] = qleg[:, 1]
    q6[:, 3] = qleg[:, 2]; q6[:, 4] = qleg[:, 3]
    h_fk = T3.leg_pelvis_h_fk(q6)
    err_mm = float(np.abs(h_fk - pz30).max() * 1000)

    T = len(t30)
    qpos = np.zeros((T, 38))
    qpos[:, 2] = h_fk
    psi = np.deg2rad(a.base_yaw_deg)
    qpos[:, 3] = np.cos(0.5 * psi); qpos[:, 6] = np.sin(0.5 * psi)
    for off in (7, 13):
        qpos[:, off] = qleg[:, 0]
        qpos[:, off + 1] = qleg[:, 1] if off == 13 else -qleg[:, 1]
        qpos[:, off + 3] = qleg[:, 2]
        qpos[:, off + 4] = qleg[:, 3]
    qpos[:, 19:22] = q30[:, 0:3]
    qpos[:, 31:38] = q30[:, 3:10]

    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q30, pz30)
    wall = pn + 0.40 * an
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "trajectory.npz"),
             q=q30, pelvis=pz30, t_wp=t30,
             wall_xyz=wall, rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw,
             nozzle_axis=an, kind=np.array(["stroke"] * T),
             spray_angle=np.full(T, 90.0), pitch_deg=np.zeros(T),
             yaw_deg=np.zeros(T), dir=np.ones(T, int))
    meta = {"method": "external_csv_to_plan", "source_csv": os.path.abspath(a.csv),
            "fps": a.fps, "n_points": T, "duration_s": float(t30[-1]),
            "base_yaw_deg": a.base_yaw_deg,
            "pelvis_m": [float(pz30.min()), float(pz30.max())],
            "leg_roundtrip_err_mm": err_mm,
            "stations": {"base": {"x": 0.0, "y": 0.0}}}
    json.dump(meta, open(os.path.join(a.out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    d = os.path.join(a.out, "ufo_motion", "view")
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "wall_spray_motion.npz"), qpos=qpos)

    print(f"rows {len(t)} -> {T} @ {a.fps:g}Hz, {t30[-1]:.2f}s")
    print(f"pelvis {pz30.min():.3f}~{pz30.max():.3f} m, 腿闭环 {err_mm:.3f} mm")
    print(f"hand xyz min {np.round(pn.min(0),3)} max {np.round(pn.max(0),3)}")
    print(f"out {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
