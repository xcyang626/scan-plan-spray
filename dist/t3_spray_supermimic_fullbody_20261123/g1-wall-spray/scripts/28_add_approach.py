# -*- coding: utf-8 -*-
"""在 27 的完整动作前加“当前位置 -> 起始点”的启动段.

27 的动作链是: 起始点 -> 轨迹开始点 -> 走线 -> 轨迹末端点 -> 起始点.
这里再补最前面的: 机器人当前位置(q_init, 默认站姿 q=0) -> 起始点,
5 次最小 jerk, 首尾速度/加速度为 0. 之后直接复用 27 的 q/t.
"""
import argparse
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _su

_sp = _su.spec_from_file_location(
    "ns24", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "24_nozzle_nullspace.py"))
NS = _su.module_from_spec(_sp)
_sp.loader.exec_module(NS)
NS.O_USE = np.zeros(3)


def _mj(n):
    u = np.linspace(0.0, 1.0, n)
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--approach-s", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--initial-q", type=float, nargs=10, default=None,
                    help="机器人当前/启动 q; 默认全 0 站姿")
    a = ap.parse_args()

    src = os.path.abspath(a.src)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    meta_src = json.load(open(os.path.join(src, "trajectory_meta.json"),
                              encoding="utf8"))
    q = tj["q"].astype(float)
    t = tj["t_wp"].astype(float)
    pz = tj["pelvis"].astype(float)
    pz0 = float(np.median(pz))
    q_start = q[0].copy()                 # 27 的第一帧 = 起始点
    q_init = (np.zeros(10) if a.initial_q is None
              else np.asarray(a.initial_q, float))
    if q_init.shape != (10,):
        raise SystemExit("--initial-q 需要 10 个数")
    q_init = np.clip(q_init, NS.JLO_S, NS.JHI_S)
    n_app = int(round(a.approach_s * a.fps)) + 1
    s = _mj(n_app)
    q_app = q_init[None, :] + s[:, None] * (q_start - q_init)[None, :]
    t_app = np.linspace(0.0, a.approach_s, n_app)

    q_full = np.vstack([q_app, q[1:]])
    t_full = np.concatenate([t_app, a.approach_s + t[1:]])
    pz_full = np.concatenate([np.full(n_app, pz0), pz[1:]])
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_full, pz_full)
    hvec = R @ NS.E_Y

    wall = tj["wall_xyz"].astype(float)
    wu = tj["wall_u"].astype(float); wh = tj["wall_h"].astype(float)
    kind = tj["kind"].astype(str); cls = tj["cls"].astype(str)
    zone = tj["zone"].astype(str)
    pos = tj["pos_err"].astype(float); axerr = tj["axis_err"].astype(float)
    ik = tj["ik_ok"].astype(bool); sang = tj["spray_angle"].astype(float)
    pitch = tj["pitch_deg"].astype(float); yaw = tj["yaw_deg"].astype(float)
    dr = tj["dir"].astype(int)

    # q_app[-1] 就是 27 的 q[0] (起始点); q_full 接 q[1:], 所以墙点/标签
    # 也从 27 的 [1:] 接, 不能重复 wall[0], 否则长度会多 1.
    # 起步/回落/approach 的墙点固定用第一个喷涂点, 不用手点;
    # 手点路径只用于动作, 不再画到墙外/地面.
    wall_full = np.vstack([np.tile(wall[0], (n_app, 1)), wall[1:]])
    wu_full = np.concatenate([np.full(n_app, wu[0]), wu[1:]])
    wh_full = np.concatenate([np.full(n_app, wh[0]), wh[1:]])
    kind_full = np.concatenate([np.array(["approach"] * n_app), kind[1:]])
    cls_full = np.concatenate([np.array(["gray"] * n_app), cls[1:]])
    zone_full = np.concatenate([np.array(["home"] * n_app), zone[1:]])
    pos_full = np.concatenate([np.zeros(n_app), pos[1:]])
    axerr_full = np.concatenate([np.zeros(n_app), axerr[1:]])
    hand_full = np.zeros(len(q_full))
    ik_full = np.concatenate([np.ones(n_app, bool), ik[1:]])
    sang_full = np.concatenate([np.full(n_app, 90.0), sang[1:]])
    pitch_full = np.concatenate([np.zeros(n_app), pitch[1:]])
    yaw_full = np.concatenate([np.zeros(n_app), yaw[1:]])
    dir_full = np.concatenate([np.ones(n_app, int), dr[1:]])

    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=wu_full, wall_h=wh_full, wall_xyz=wall_full,
             kind=kind_full, cls=cls_full, zone=zone_full,
             rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw, nozzle_axis=an,
             hand_down_vec=hvec, q=q_full, pelvis=pz_full,
             pos_err=pos_full, axis_err=axerr_full, hand_down_err=hand_full,
             ik_ok=ik_full, spray_angle=sang_full,
             pitch_deg=pitch_full, yaw_deg=yaw_full, dir=dir_full,
             row_heights=tj["row_heights"], row_params=tj["row_params"],
             uniform_stroke_u=tj["uniform_stroke_u"], u_robot=tj["u_robot"],
             t_wp=t_full)
    dq = np.linalg.norm(np.diff(q_full, axis=0), axis=1)
    meta = dict(meta_src)
    sr = dict(meta.get("start_return", {}))
    sr.update({"approach_s": float(a.approach_s),
               "approach_points": int(n_app),
               "initial_q": [float(v) for v in q_init],
               "start_point_q": [float(v) for v in q_start],
               "sequence": "initial -> start_point -> trajectory_start -> spray -> "
                           "trajectory_end -> start_point"})
    meta.update({
        "method": "nullspace_start_return_with_approach",
        "start_return": sr,
        "n_points": int(len(q_full)),
        "duration_s": float(t_full[-1]),
        "q_adj_max_rad": float(dq.max()) if len(dq) else 0.0,
        "q_jumps_gt06": int((np.abs(np.diff(q_full, axis=0)).max(1) > 0.6).sum()),
        "action_limited": False,
    })
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[28] 启动 {a.approach_s:.1f}s/{n_app}点 (q_init -> 起始点) + "
          f"27 动作 {len(q)-1}点 -> {len(q_full)}点 {t_full[-1]:.1f}s")
    print(f"[28] q 相邻最大 {dq.max():.3f}rad, q>0.6 {meta['q_jumps_gt06']}")
    print(f"[28] 输出 {out}")


if __name__ == "__main__":
    main()
