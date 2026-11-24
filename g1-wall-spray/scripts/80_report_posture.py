# -*- coding: utf-8 -*-
"""80 = 计划姿态体检: 逐行 肩/肘/腕/枪口高度 + 肘弯曲角 + 肘相对肩-腕线的方向.

用 MuJoCo 模型做几何核对(需 ~/miniconda3/envs/mujoco/bin/python):
  ~/miniconda3/envs/mujoco/bin/python scripts/80_report_posture.py <plan_dir>

指标含义(给人看):
  * 肘-腕/肘-肩: 肘比手腕/肩高还是低; 人喷高处时肘应低于手(甚至低于肩).
  * 肘弯曲角: 肩-肘-腕夹角, 越小越"夹紧".
  * 肘方向: 肘相对肩-腕连线偏向哪(下=低肘, 外=外展).
"""
import os
import sys

import mujoco
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(BASE, "models/tiangong3_airbrush_mjcf/tiangong3_airbrush_scene.xml")
JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
          "shoulder_pitch_r_joint", "shoulder_roll_r_joint",
          "shoulder_yaw_r_joint", "elbow_pitch_r_joint", "elbow_yaw_r_joint",
          "wrist_pitch_r_joint", "wrist_roll_r_joint"]
STAND_Z = 1.01663


def main():
    plan = os.path.abspath(sys.argv[1])
    d = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    q, pz = d["q"], d["pelvis"]
    kind, h = d["kind"].astype(str), d["wall_h"]
    m = mujoco.MjModel.from_xml_path(SCENE)
    dd = mujoco.MjData(m)
    adr = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
           for n in JOINTS]
    sh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "shoulder_yaw_r_link")
    el = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "elbow_yaw_r_link")
    wr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wrist_roll_r_link")
    print(f"{'行':>5s} {'肩z':>5s} {'肘z':>5s} {'腕z':>5s} {'肘-腕':>6s} "
          f"{'肘-肩':>6s} {'肘角':>5s}  肘方向(肩→腕线的法向)")
    for hh in sorted(set(np.round(h[kind == "stroke"], 2)), reverse=True):
        idx = np.where((kind == "stroke") & (np.abs(h - hh) < 5e-4))[0][::8]
        zs, ze, zw, ang, ndir = [], [], [], [], []
        for i in idx:
            dd.qpos[:] = 0
            for k, a in enumerate(adr):
                dd.qpos[a] = q[i, k]
            m.body_pos[1][2] = pz[i]
            mujoco.mj_forward(m, dd)
            ps, pe, pw = dd.xpos[sh].copy(), dd.xpos[el].copy(), dd.xpos[wr].copy()
            zs.append(ps[2]); ze.append(pe[2]); zw.append(pw[2])
            v1, v2 = ps - pe, pw - pe
            c = float(v1 @ v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9)
            ang.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
            dv = pw - ps
            dirn = dv / max(np.linalg.norm(dv), 1e-9)
            off = pe - ps
            n = off - dirn * float(dirn @ off)
            ndir.append(n / max(np.linalg.norm(n), 1e-9))
        nd = np.mean(ndir, 0)
        print(f"{hh:5.2f} {np.mean(zs):5.2f} {np.mean(ze):5.2f} {np.mean(zw):5.2f} "
              f"{(np.mean(ze) - np.mean(zw)) * 100:+5.0f}c {(np.mean(ze) - np.mean(zs)) * 100:+5.0f}c "
              f"{np.mean(ang):5.0f}°  ({nd[0]:+.2f},{nd[1]:+.2f},{nd[2]:+.2f})")


if __name__ == "__main__":
    main()
