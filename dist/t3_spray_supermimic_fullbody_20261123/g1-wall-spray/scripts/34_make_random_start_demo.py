# -*- coding: utf-8 -*-
"""随机初始双臂位姿 -> 3s 最小 jerk 起步 -> 原喷涂计划, 生成 22 可回放的演示目录."""
import argparse
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiangong3_kinematics as T3

FPS = 30.0


def min_jerk(u):
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="原喷涂计划目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--q0", type=float, nargs=7, required=True,
                    help="右臂随机初始 q")
    ap.add_argument("--left-q", type=float, nargs=7, default=[0, 0, 0, 0, 0, 0, 0],
                    help="左臂随机初始 q(保持不动)")
    ap.add_argument("--approach-s", type=float, default=3.0)
    a = ap.parse_args()

    tj = np.load(os.path.join(a.plan, "trajectory.npz"), allow_pickle=True)
    q = tj["q"].astype(float); t = tj["t_wp"].astype(float)
    pz = tj["pelvis"].astype(float)
    wall = tj["wall_xyz"].astype(float); kind = tj["kind"].astype(str)
    n_app = max(2, int(round(a.approach_s * FPS)))
    s = min_jerk(np.linspace(0, 1, n_app))
    q0 = np.asarray(a.q0, float)
    q_app = np.zeros((n_app, 10))
    q_app[:, :3] = q[0, :3]
    q_app[:, 3:] = q0[None, :] + s[:, None] * (q[0, 3:][None, :] - q0[None, :])
    # 去掉与喷涂首帧重复的最后一个 approach 点
    q_full = np.vstack([q_app[:-1], q])
    t_full = np.concatenate([np.linspace(0, a.approach_s, n_app)[:-1],
                             a.approach_s + t])
    pz_full = np.concatenate([np.full(n_app - 1, pz[0]), pz])
    wall_full = np.vstack([np.tile(wall[0], (n_app - 1, 1)), wall])
    kind_full = np.concatenate([np.array(["start"] * (n_app - 1)), kind])
    ang = np.concatenate([np.full(n_app - 1, 90.0),
                          tj["spray_angle"].astype(float)])
    pitch = np.concatenate([np.zeros(n_app - 1), tj["pitch_deg"].astype(float)])
    yaw = np.concatenate([np.zeros(n_app - 1), tj["yaw_deg"].astype(float)])
    dr = np.concatenate([np.ones(n_app - 1, int), tj["dir"].astype(int)])

    leg = T3.leg_ik(pz_full); qleg = leg["q"]
    q6 = np.zeros((len(pz_full), 6)); q6[:, 0] = qleg[:, 0]; q6[:, 1] = qleg[:, 1]
    q6[:, 3] = qleg[:, 2]; q6[:, 4] = qleg[:, 3]
    qpos = np.zeros((len(pz_full), 38)); qpos[:, 2] = T3.leg_pelvis_h_fk(q6)
    qpos[:, 3] = 1.0
    for off in (7, 13):
        qpos[:, off] = qleg[:, 0]
        qpos[:, off + 1] = qleg[:, 1] if off == 13 else -qleg[:, 1]
        qpos[:, off + 3] = qleg[:, 2]; qpos[:, off + 4] = qleg[:, 3]
    qpos[:, 24:31] = np.asarray(a.left_q, float)[None, :]
    qpos[:, 19:22] = q_full[:, :3]
    qpos[:, 31:38] = q_full[:, 3:]

    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "trajectory.npz"),
             q=q_full, pelvis=pz_full, t_wp=t_full, wall_xyz=wall_full,
             kind=kind_full, spray_angle=ang, pitch_deg=pitch, yaw_deg=yaw,
             dir=dr)
    json.dump({"method": "random_start_demo", "approach_s": a.approach_s,
               "q0_right": a.q0, "left_q": a.left_q,
               "n_points": len(q_full), "duration_s": float(t_full[-1]),
               "stations": {"base": {"x": 0.0, "y": 0.0}}},
              open(os.path.join(a.out, "trajectory_meta.json"), "w",
                   encoding="utf8"), ensure_ascii=False, indent=1)
    d = os.path.join(a.out, "ufo_motion", "view"); os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "wall_spray_motion.npz"), qpos=qpos)
    print(f"demo {len(q_full)} points {t_full[-1]:.2f}s -> {a.out}")


if __name__ == "__main__":
    main()
