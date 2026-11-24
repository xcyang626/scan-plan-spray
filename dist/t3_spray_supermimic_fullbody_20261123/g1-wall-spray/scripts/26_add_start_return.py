# -*- coding: utf-8 -*-
"""在已有手版喷涂轨迹前后加"起步 / 回位"段, 生成完整动作序列.

原则:
  - 起步/回位是**规划动作**的一部分, 不是导出端的限制器/渐变;
  - 起步: q_home -> 第一个喷涂点 q[0], 5 次最小 jerk, 首尾速度/加速度为 0;
  - 回位: 最后一个喷涂点 q[-1] -> q_home, 同样 5 次最小 jerk;
  - 中间喷涂段原样保留 (q 与 t_wp 不改);
  - 输出新的 trajectory.npz + trajectory_meta.json, 后续 05/07/21/22/25 直接复用.

用法:
  python scripts/26_add_start_return.py \
      --src station/t3_plans/plan_20261102_hand_wrist_b5 \
      --out station/t3_plans/plan_20261103_hand_start_return \
      --pre-s 2.5 --post-s 2.5
"""
import argparse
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
NS.O_USE = np.zeros(3)          # 手版: 跟踪点 = 腕心


def _min_jerk(n):
    u = np.linspace(0.0, 1.0, n)
    s = 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pre-s", type=float, default=2.5)
    ap.add_argument("--post-s", type=float, default=2.5)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--home-q", type=float, nargs=10, default=None,
                    help="回位 q(10); 默认全 0 = 站姿/手臂自然下垂")
    a = ap.parse_args()

    src = os.path.abspath(a.src)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    meta_src = json.load(open(os.path.join(src, "trajectory_meta.json"),
                              encoding="utf8"))
    q = tj["q"].astype(float)
    n = len(q)
    t_src = (tj["t_wp"].astype(float) if "t_wp" in tj
             else np.arange(n, dtype=float) * 0.36)
    pz = (tj["pelvis"].astype(float) if "pelvis" in tj
          else np.full(n, 0.99))
    pz0 = float(np.median(pz))

    q_home = (np.zeros(10) if a.home_q is None
              else np.asarray(a.home_q, float))
    if q_home.shape != (10,):
        raise SystemExit("--home-q 需要 10 个数")

    # 起步/回位点数: 30Hz 采样, 含端点; 中间喷涂段用源 q[1:] 接上, 避免重复点
    n_pre = int(round(a.pre_s * a.fps)) + 1
    n_post = int(round(a.post_s * a.fps)) + 1
    t_pre = np.linspace(0.0, a.pre_s, n_pre)
    t_post = a.pre_s + t_src[-1] + np.linspace(0.0, a.post_s, n_post)
    s_pre = _min_jerk(n_pre)
    s_post = _min_jerk(n_post)
    q_pre = q_home[None, :] + s_pre[:, None] * (q[0] - q_home)[None, :]
    q_post = q[-1][None, :] + s_post[:, None] * (q_home - q[-1])[None, :]

    q_full = np.vstack([q_pre, q[1:], q_post[1:]])
    t_full = np.concatenate([t_pre, a.pre_s + t_src[1:], t_post[1:]])
    pz_full = np.concatenate([np.full(n_pre, pz0), pz[1:],
                              np.full(n_post - 1, pz0)])

    # 场字段: 起步/回位用"手点"作为墙点(可视化/HUD 用), 中间段原样
    kind = (tj["kind"].astype(str) if "kind" in tj
            else np.array(["stroke"] * n))
    cls = (tj["cls"].astype(str) if "cls" in tj
           else np.array(["gray"] * n))
    zone = (tj["zone"].astype(str) if "zone" in tj
            else np.array(["stand"] * n))
    wall = (tj["wall_xyz"].astype(float) if "wall_xyz" in tj
            else np.zeros((n, 3)))
    wu = (tj["wall_u"].astype(float) if "wall_u" in tj
          else np.zeros(n))
    wh = (tj["wall_h"].astype(float) if "wall_h" in tj
          else wall[:, 2].copy())
    pos = (tj["pos_err"].astype(float) if "pos_err" in tj
           else np.zeros(n))
    axerr = (tj["axis_err"].astype(float) if "axis_err" in tj
             else np.zeros(n))
    ik = (tj["ik_ok"].astype(bool) if "ik_ok" in tj
          else np.ones(n, bool))
    sang = (tj["spray_angle"].astype(float) if "spray_angle" in tj
            else np.full(n, 90.0))
    pitch = (tj["pitch_deg"].astype(float) if "pitch_deg" in tj
             else np.zeros(n))
    yaw = (tj["yaw_deg"].astype(float) if "yaw_deg" in tj
           else np.zeros(n))
    dr = (tj["dir"].astype(int) if "dir" in tj
          else np.ones(n, int))

    # FK(手点=腕心): 起步/回位与喷涂段统一算, 保证 nozzle_xyz=腕心
    pn, ax, pw, R, _, _, _ = NS.fk_nozzle_jac(q_full, pz_full)
    hvec = R @ NS.E_Y

    # 起步最后一点就是第一个喷涂点 q[0]: 墙点用 wall[0], 不能用 pn(q[0])。
    wall_full = np.vstack([pn[:n_pre - 1], wall[0:1], wall[1:],
                           pn[-n_post + 1:]])
    wu_full = np.concatenate([np.full(n_pre - 1, np.nan), wu[0:1], wu[1:],
                              np.full(n_post - 1, np.nan)])
    wh_full = np.concatenate([pn[:n_pre - 1, 2], wh[0:1], wh[1:],
                              pn[-n_post + 1:, 2]])
    kind_full = np.concatenate([np.array(["start"] * n_pre), kind[1:],
                                np.array(["return"] * (n_post - 1))])
    cls_full = np.concatenate([np.array(["gray"] * n_pre), cls[1:],
                               np.array(["gray"] * (n_post - 1))])
    zone_full = np.concatenate([np.array(["home"] * n_pre), zone[1:],
                                np.array(["home"] * (n_post - 1))])
    pos_full = np.concatenate([np.zeros(n_pre), pos[1:],
                               np.zeros(n_post - 1)])
    axerr_full = np.concatenate([np.zeros(n_pre), axerr[1:],
                                 np.zeros(n_post - 1)])
    hand_full = np.zeros(len(q_full))
    ik_full = np.concatenate([np.ones(n_pre, bool), ik[1:],
                              np.ones(n_post - 1, bool)])
    sang_full = np.concatenate([np.full(n_pre, 90.0), sang[1:],
                                np.full(n_post - 1, 90.0)])
    pitch_full = np.concatenate([np.zeros(n_pre), pitch[1:],
                                 np.zeros(n_post - 1)])
    yaw_full = np.concatenate([np.zeros(n_pre), yaw[1:],
                               np.zeros(n_post - 1)])
    dir_full = np.concatenate([np.ones(n_pre, int), dr[1:],
                               np.ones(n_post - 1, int)])

    row_heights = (tj["row_heights"].astype(float) if "row_heights" in tj
                   else np.unique(np.round(wh[1:], 4)))
    row_params = (tj["row_params"] if "row_params" in tj
                  else np.array([{"h": float(h)} for h in row_heights],
                                dtype=object))
    uniform = (tj["uniform_stroke_u"] if "uniform_stroke_u" in tj
               else np.array([]))
    u_robot = (tj["u_robot"] if "u_robot" in tj
               else np.zeros(len(q_full)))
    if np.ndim(u_robot) == 0:
        u_robot = np.full(len(q_full), float(u_robot))

    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=wu_full, wall_h=wh_full, wall_xyz=wall_full,
             kind=kind_full, cls=cls_full, zone=zone_full,
             rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw, nozzle_axis=ax,
             hand_down_vec=hvec,
             q=q_full, pelvis=pz_full,
             pos_err=pos_full, axis_err=axerr_full, hand_down_err=hand_full,
             ik_ok=ik_full,
             spray_angle=sang_full, pitch_deg=pitch_full, yaw_deg=yaw_full,
             dir=dir_full,
             row_heights=row_heights, row_params=row_params,
             uniform_stroke_u=uniform, u_robot=u_robot,
             t_wp=t_full)

    dq = np.linalg.norm(np.diff(q_full, axis=0), axis=1) if len(q_full) > 1 else np.zeros(0)
    overs = []
    for k, (lo, hi) in enumerate([(j[3], j[4]) for j in (*T3.WAIST, *T3.ARM_R)]):
        if q_full[:, k].min() < lo - 1e-9 or q_full[:, k].max() > hi + 1e-9:
            overs.append(k)
    meta = dict(meta_src)
    meta.update({
        "method": "hand_start_return",
        "tracked_point": "hand",
        "hand_tracked": True,
        "nozzle_tracked": False,
        "start_return": {
            "enabled": True,
            "home_q": [float(v) for v in q_home],
            "home_note": "q=0 站姿/手臂自然下垂" if a.home_q is None else "自定义",
            "pre_s": float(a.pre_s),
            "post_s": float(a.post_s),
            "pre_points": int(n_pre),
            "post_points": int(n_post),
            "profile": "5th-order minimum jerk; endpoint v/a = 0",
        },
        "n_points": int(len(q_full)),
        "duration_s": float(t_full[-1]),
        "t_wp": None,
        "ik_fail": int((~ik_full).sum()),
        "ik_strict": int(ik_full.sum()),
        "ik_loose": int((~ik_full).sum()),
        "pos_err_max_mm": float(pos_full.max() * 1000),
        "axis_err_max_deg": float(np.rad2deg(axerr_full.max())),
        "q_adj_max_rad": float(dq.max()) if len(dq) else 0.0,
        "q_jumps_gt06": int((np.abs(np.diff(q_full, axis=0)).max(1) > 0.6).sum())
        if len(q_full) > 1 else 0,
        "joints_limit_over": overs,
        "action_limited": False,
    })
    # 去掉源 meta 里对旧点数/旧时长的描述, 避免和新序列冲突
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[26] 起步 {a.pre_s:.2f}s/{n_pre}点 + 喷涂 {n}点 + 回位 "
          f"{a.post_s:.2f}s/{n_post}点 -> {len(q_full)}点, {t_full[-1]:.1f}s")
    print(f"[26] q 相邻最大 {dq.max():.3f}rad, q>0.6 跳变 {meta['q_jumps_gt06']}, "
          f"越限 {overs if overs else '无'}")
    print(f"[26] 输出 {out}")


if __name__ == "__main__":
    main()
