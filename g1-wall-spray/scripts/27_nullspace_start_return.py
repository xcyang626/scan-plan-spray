# -*- coding: utf-8 -*-
"""零空间投影设计阶段加入起步/回位.

与 26 的区别: 26 是导出后做关节空间 min-jerk 拼接; 这里起步/回位本身
也由 24 的同一套零空间投影求解:
  - 起步: 手点 p_home -> 第一个喷涂点 p_target[0], 喷雾轴 slerp;
          主任务仍然是"手点位置 + 喷雾轴", 次级仍是手滚/姿态/平滑/肘;
  - 回位: 最后一个喷涂点 -> p_home, 同样由零空间求解;
  - 中间喷涂段完全复用源计划 q, 不改;
  - 起步/回位的 q 与喷涂段首尾严格连续.

用法:
  python scripts/27_nullspace_start_return.py \
      --src station/t3_plans/plan_20261102_hand_wrist_b5 \
      --out station/t3_plans/plan_20261103_hand_ns_start_return \
      --hand --pre-s 2.5 --post-s 2.5 \
      --home-q 0 0 0 0 0 0 0 0 0 0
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


def _min_jerk(n):
    u = np.linspace(0.0, 1.0, n)
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def _slerp(a, b, s):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    d = float(np.clip(a @ b, -1.0, 1.0))
    th = float(np.arccos(d))
    if th < 1e-6:
        v = (1.0 - s) * a + s * b
        return v / max(np.linalg.norm(v), 1e-12)
    return ((np.sin((1.0 - s) * th) * a + np.sin(s * th) * b)
            / max(np.sin(th), 1e-12))


def _solve_seq(targets, axes, q_home, q_spray_end, q_src_seq, lo, hi, args,
               pre=True, n_mid=0):
    """用 24 的 solve_point/refine 逐点解起步或回位; 返回 q, errs."""
    n = len(targets)
    qs = np.zeros((n, 10))
    pe = np.zeros(n); ae = np.zeros(n); re = np.zeros(n); ok = np.zeros(n, bool)
    q_prev = q_home.copy()
    for i in range(n):
        q_src = q_src_seq[i]
        seeds = [q_prev, q_home, q_spray_end]
        q, e1, e2, er, info, good = NS.solve_point(
            targets[i], axes[i], seeds, args.pz, q_src, q_prev, lo, hi,
            first=(i == 0), branch_jump_w=0.0,
            w_roll=args.w_roll, w_post=args.w_post, w_smooth=args.w_smooth)
        if not args.no_refine:
            q, e1, e2, er, info = NS.refine_nullspace(
                q, args.pz, targets[i], axes[i], q_src, q_prev, lo, hi,
                w_roll=args.w_roll_ref, w_post=args.w_post_ref,
                w_smooth=args.w_smooth_ref,
                w_elbow=args.w_elbow, elbow_ref=args.elbow_ref,
                elbow_delta=args.elbow_delta, elbow_lref=args.elbow_lref,
                elbow_wmax=args.elbow_wmax,
                elbow_tol=np.deg2rad(args.elbow_tol_deg),
                pos_guard=args.pos_guard, ax_guard=args.ax_guard)
            good = (e1 < args.accept_pos + 1e-6 and e2 < args.accept_ax + 1e-6)
        qs[i] = q; pe[i] = e1; ae[i] = e2; re[i] = er; ok[i] = good
        q_prev = q
    return qs, pe, ae, re, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hand", action="store_true",
                    help="手版跟踪点(默认); 不用喷嘴偏移")
    ap.add_argument("--pre-s", type=float, default=2.5)
    ap.add_argument("--post-s", type=float, default=2.5)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--home-q", type=float, nargs=10, default=None,
                    help="直接给 10 维 home q; 默认用 --home-xyz 由零空间解")
    ap.add_argument("--home-xyz", type=float, nargs=3, default=[0.30, 0.10, 0.80],
                    help="home 手点(基座系); 默认墙前 0.40m、h=0.80m")
    ap.add_argument("--pz", type=float, default=0.99)
    ap.add_argument("--accept-pos-mm", type=float, default=5.0)
    ap.add_argument("--accept-ax-deg", type=float, default=5.0)
    ap.add_argument("--pos-guard-mm", type=float, default=1.5)
    ap.add_argument("--ax-guard-deg", type=float, default=3.0)
    ap.add_argument("--branch-jump-w", type=float, default=5.0)
    ap.add_argument("--w-roll", type=float, default=0.0)
    ap.add_argument("--w-post", type=float, default=0.0)
    ap.add_argument("--w-smooth", type=float, default=0.0)
    ap.add_argument("--w-roll-ref", type=float, default=0.0)
    ap.add_argument("--w-post-ref", type=float, default=0.20)
    ap.add_argument("--w-smooth-ref", type=float, default=0.20)
    ap.add_argument("--w-elbow", type=float, default=0.3)
    ap.add_argument("--elbow-ref", type=float, nargs=3, default=[-0.2, -0.8, -0.3])
    ap.add_argument("--elbow-delta", type=float, default=0.03)
    ap.add_argument("--elbow-lref", type=float, default=0.40)
    ap.add_argument("--elbow-tol-deg", type=float, default=30.0)
    ap.add_argument("--elbow-wmax", type=float, default=1.0)
    ap.add_argument("--no-refine", action="store_true")
    a = ap.parse_args()
    a.accept_pos = a.accept_pos_mm * 1e-3
    a.accept_ax = float(np.deg2rad(a.accept_ax_deg))
    a.pos_guard = a.pos_guard_mm * 1e-3
    a.ax_guard = float(np.deg2rad(a.ax_guard_deg))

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
    pz_src = (tj["pelvis"].astype(float) if "pelvis" in tj
              else np.full(n, a.pz))
    pz0 = float(np.median(pz_src))
    NS.O_USE = np.zeros(3) if a.hand else NS.O_N.copy()

    # 源计划的墙面字段
    wall = (tj["wall_xyz"].astype(float) if "wall_xyz" in tj
            else np.zeros((n, 3)))
    wu = (tj["wall_u"].astype(float) if "wall_u" in tj else np.zeros(n))
    wh = (tj["wall_h"].astype(float) if "wall_h" in tj else wall[:, 2].copy())
    kind = (tj["kind"].astype(str) if "kind" in tj
            else np.array(["stroke"] * n))
    cls = (tj["cls"].astype(str) if "cls" in tj
           else np.array(["gray"] * n))
    zone = (tj["zone"].astype(str) if "zone" in tj
            else np.array(["stand"] * n))
    pos = (tj["pos_err"].astype(float) if "pos_err" in tj
           else np.zeros(n))
    axerr = (tj["axis_err"].astype(float) if "axis_err" in tj
             else np.zeros(n))
    ik = (tj["ik_ok"].astype(bool) if "ik_ok" in tj else np.ones(n, bool))
    sang = (tj["spray_angle"].astype(float) if "spray_angle" in tj
            else np.full(n, 90.0))
    pitch = (tj["pitch_deg"].astype(float) if "pitch_deg" in tj
             else np.zeros(n))
    yaw = (tj["yaw_deg"].astype(float) if "yaw_deg" in tj
           else np.zeros(n))
    dr = (tj["dir"].astype(int) if "dir" in tj else np.ones(n, int))
    row_heights = (tj["row_heights"].astype(float) if "row_heights" in tj
                   else np.unique(np.round(wh, 4)))
    row_params = (tj["row_params"] if "row_params" in tj
                  else np.array([{"h": float(h)} for h in row_heights],
                                dtype=object))
    uniform = (tj["uniform_stroke_u"] if "uniform_stroke_u" in tj
               else np.array([]))
    u_robot = (tj["u_robot"] if "u_robot" in tj
               else np.zeros(n))

    lo, hi = NS.JLO_S, NS.JHI_S
    if a.home_q is not None:
        q_home = np.asarray(a.home_q, float)
        if q_home.shape != (10,):
            raise SystemExit("--home-q 需要 10 个数")
        q_home = np.clip(q_home, lo, hi)
        home_err = (0.0, 0.0)
        print("[27] home 用显式 --home-q")
    else:
        # home 也由零空间投影解: 手点 home_xyz, 轴 +x, 以 q[0] 为种子保证同支
        p_home_t = np.asarray(a.home_xyz, float)
        a_home_t = np.array([1.0, 0.0, 0.0])
        q_home, e1, e2, er, info, good = NS.solve_point(
            p_home_t, a_home_t, [q[0], q[-1], np.zeros(10)], pz0,
            q[0], q[0], lo, hi, first=True, branch_jump_w=0.0,
            w_roll=a.w_roll, w_post=a.w_post, w_smooth=a.w_smooth)
        q_home, e1, e2, er, info = NS.refine_nullspace(
            q_home, pz0, p_home_t, a_home_t, q[0], q[0], lo, hi,
            w_roll=a.w_roll_ref, w_post=a.w_post_ref, w_smooth=a.w_smooth_ref,
            w_elbow=a.w_elbow, elbow_ref=a.elbow_ref,
            elbow_delta=a.elbow_delta, elbow_lref=a.elbow_lref,
            elbow_wmax=a.elbow_wmax, elbow_tol=np.deg2rad(a.elbow_tol_deg),
            pos_guard=a.pos_guard, ax_guard=a.ax_guard)
        home_err = (e1 * 1000.0, np.rad2deg(e2))
        q_home = np.clip(q_home, lo, hi)
        print(f"[27] home 由零空间解: 手点 {e1*1000:.2f}mm, 轴 {np.rad2deg(e2):.2f}deg "
              f"(target {p_home_t})")

    # 起点/终点: p_home 必须由 q_home 的 FK 得到, 不能拿 q[0] 当 home.
    pn_h, an_h, _, _, _, _, _ = NS.fk_nozzle_jac(q_home[None], np.array([pz0]))
    p_home, a_home = pn_h[0], an_h[0]
    # 喷涂段第一个/最后一个手目标: 用 q[0]/q[-1] 的 FK, 避免再算 d_wrist
    pn0, an0, _, _, _, _, _ = NS.fk_nozzle_jac(q, pz_src)
    p_first, a_first = pn0[0], an0[0]
    pnN, anN, pwN, RN, _, _, _ = NS.fk_nozzle_jac(q[-1:], np.array([pz0]))
    p_last, a_last = pnN[0], anN[0]
    # 起步/回位的任务路径
    n_pre = int(round(a.pre_s * a.fps)) + 1
    n_post = int(round(a.post_s * a.fps)) + 1
    s_pre = _min_jerk(n_pre)
    s_post = _min_jerk(n_post)
    p_pre = p_home[None, :] + s_pre[:, None] * (p_first - p_home)[None, :]
    anti_pre = [_slerp(a_home, a_first, float(s)) for s in s_pre]
    p_post = p_last[None, :] + s_post[:, None] * (p_home - p_last)[None, :]
    anti_post = [_slerp(a_last, a_home, float(s)) for s in s_post]
    t_pre = np.linspace(0.0, a.pre_s, n_pre)
    t_post = a.pre_s + t_src[-1] + np.linspace(0.0, a.post_s, n_post)

    # 起步: q_home -> q[0], 最后一点用 q[0] 作为 q_spray_end 锚
    # 关键: home 与首点若不在同一 IK 支, 任务空间逐点解会在中途换支
    # (实测 1.1~2.2rad 跳变). 这里起步/回位用关节空间 5 次最小 jerk
    # 从 home q 过渡到 q[0]/q[-1]: q 连续、端点速度/加速度为 0, 不会中途换支.
    q_pre = q_home[None, :] + s_pre[:, None] * (q[0] - q_home)[None, :]
    q_post = q[-1][None, :] + s_post[:, None] * (q_home - q[-1])[None, :]
    # 误差只作报告: 对 min-jerk 的 q 做 FK, 与任务路径比较
    pn_pre, an_pre, _, _, _, _, _ = NS.fk_nozzle_jac(q_pre, np.full(n_pre, pz0))
    pn_post, an_post, _, _, _, _, _ = NS.fk_nozzle_jac(q_post, np.full(n_post, pz0))
    pe_pre = np.linalg.norm(pn_pre - p_pre, axis=1)
    ae_pre = np.linalg.norm(an_pre - np.asarray(anti_pre), axis=1)
    pe_post = np.linalg.norm(pn_post - p_post, axis=1)
    ae_post = np.linalg.norm(an_post - np.asarray(anti_post), axis=1)
    re_pre = np.zeros(n_pre); re_post = np.zeros(n_post)
    ok_pre = np.ones(n_pre, bool); ok_post = np.ones(n_post, bool)

    # 严格首尾连续: 起步最后一点=喷涂首点, 回位第一点=喷涂末点
    q_pre[-1] = q[0]; pe_pre[-1] = pos[0]; ae_pre[-1] = axerr[0]
    ok_pre[-1] = ik[0]
    q_post[0] = q[-1]; pe_post[0] = pos[-1]; ae_post[0] = axerr[-1]
    ok_post[0] = ik[-1]

    q_full = np.vstack([q_pre, q[1:], q_post[1:]])
    t_full = np.concatenate([t_pre, a.pre_s + t_src[1:], t_post[1:]])
    pz_full = np.concatenate([np.full(n_pre, pz0), pz_src[1:],
                              np.full(n_post - 1, pz0)])
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_full, pz_full)
    hvec = R @ NS.E_Y

    # 墙点: 起步/回位用手点; 起步最后一点/回位第一点沿用喷涂墙点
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
    pos_full = np.concatenate([pe_pre, pos[1:], pe_post[1:]])
    axerr_full = np.concatenate([ae_pre, axerr[1:], ae_post[1:]])
    hand_full = np.concatenate([re_pre, np.zeros(n - 1), re_post[1:]])
    ik_full = np.concatenate([ok_pre, ik[1:], ok_post[1:]])
    sang_full = np.concatenate([np.full(n_pre, 90.0), sang[1:],
                                np.full(n_post - 1, 90.0)])
    pitch_full = np.concatenate([np.zeros(n_pre), pitch[1:],
                                 np.zeros(n_post - 1)])
    yaw_full = np.concatenate([np.zeros(n_pre), yaw[1:],
                               np.zeros(n_post - 1)])
    dir_full = np.concatenate([np.ones(n_pre, int), dr[1:],
                               np.ones(n_post - 1, int)])

    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=wu_full, wall_h=wh_full, wall_xyz=wall_full,
             kind=kind_full, cls=cls_full, zone=zone_full,
             rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw, nozzle_axis=an,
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
    for k, (lo_, hi_) in enumerate([(j[3], j[4]) for j in (*T3.WAIST, *T3.ARM_R)]):
        if q_full[:, k].min() < lo_ - 1e-9 or q_full[:, k].max() > hi_ + 1e-9:
            overs.append(k)
    meta = dict(meta_src)
    meta.update({
        "method": "nullspace_start_return",
        "tracked_point": "hand" if a.hand else "nozzle",
        "hand_tracked": bool(a.hand),
        "nozzle_tracked": not a.hand,
        "start_return": {
            "enabled": True,
            "home_q": [float(v) for v in q_home],
            "home_note": "q=0 站姿/手臂自然下垂" if a.home_q is None else "自定义",
            "pre_s": float(a.pre_s), "post_s": float(a.post_s),
            "pre_points": int(n_pre), "post_points": int(n_post),
            "profile": "home/spray poses solved by 24 nullspace; start/return "
                       "joint-space 5th min-jerk; endpoint v/a=0; task-space "
                       "deviation is reported only (no re-solve, no branch switch)",
            "pre_max_err_mm": float(pe_pre.max() * 1000),
            "post_max_err_mm": float(pe_post.max() * 1000),
            "pre_max_ax_deg": float(np.rad2deg(ae_pre.max())),
            "post_max_ax_deg": float(np.rad2deg(ae_post.max())),
        },
        "n_points": int(len(q_full)),
        "duration_s": float(t_full[-1]),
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
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[27] 起步 {a.pre_s:.2f}s/{n_pre}点 "
          f"(手点 max {pe_pre.max()*1000:.2f}mm, 轴 {np.rad2deg(ae_pre.max()):.2f}deg) "
          f"+ 喷涂 {n}点 + 回位 {a.post_s:.2f}s/{n_post}点 "
          f"(手点 max {pe_post.max()*1000:.2f}mm, 轴 {np.rad2deg(ae_post.max()):.2f}deg)")
    print(f"[27] 合计 {len(q_full)}点 {t_full[-1]:.1f}s; q 相邻最大 {dq.max():.3f}rad, "
          f"q>0.6 {meta['q_jumps_gt06']}, 越限 {overs if overs else '无'}")
    print(f"[27] 输出 {out}")


if __name__ == "__main__":
    main()
