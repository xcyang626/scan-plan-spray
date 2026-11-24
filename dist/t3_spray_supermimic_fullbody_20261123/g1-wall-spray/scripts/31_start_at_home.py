# -*- coding: utf-8 -*-
"""用实机实测 q 作为起步/回位点, 重建 start/return; 中间喷涂段不动.

动作链: home_q(实测) -> 第一个喷涂点 -> 走线 -> 末点 -> home_q(实测)
- 首帧/末帧强制等于 home_q: 执行时与实机采集姿态一致, 不再有首帧跳变;
- start/return 先做关节空间 5 次 min-jerk 参考;
- 再逐点做同支 refinement: 主任务 = 参考 q 的 FK 手点/喷雾轴(手路径不变),
  零空间只做肘方向/姿态/平滑, 不重新解任务路径, 因此不会换支;
- 总时长 = pre_s + 源喷涂时长 + post_s.

用法:
  python scripts/31_start_at_home.py \
      --src station/t3_plans/plan_20261102_hand_wrist_b5 \
      --out station/t3_plans/plan_20261105_hand_start_from_robot \
      --home-q -0.003483 0.008002 0.003652 \
               0.142569 -0.154812 -0.007008 -0.380784 0.001731 -0.013805 0.006065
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


def _min_jerk(n):
    u = np.linspace(0.0, 1.0, n)
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def _refine_seg(q_ref, pz, lo, hi, a, first, last):
    """对一段参考 q 逐点 refinement; 首/末点强制用传入的 q. 返回 q/errs."""
    q = np.zeros_like(q_ref)
    pe = np.zeros(len(q_ref)); ae = np.zeros(len(q_ref))
    re = np.zeros(len(q_ref)); ok = np.zeros(len(q_ref), bool)
    q[0] = first; ok[0] = True
    for i in range(1, len(q_ref) - 1):
        pn, an, _, _, _, _, _ = NS.fk_nozzle_jac(
            q_ref[i][None], np.array([pz]))
        q[i], e1, e2, er, _ = NS.refine_nullspace(
            q_ref[i], pz, pn[0], an[0], q_ref[i], q[i - 1], lo, hi,
            w_roll=a.w_roll_ref, w_post=a.w_post_ref, w_smooth=a.w_smooth_ref,
            w_elbow=a.w_elbow, elbow_ref=np.asarray(a.elbow_ref, float),
            elbow_delta=a.elbow_delta, elbow_lref=a.elbow_lref,
            elbow_wmax=a.elbow_wmax, elbow_tol=np.deg2rad(a.elbow_tol_deg),
            pos_guard=a.pos_guard, ax_guard=a.ax_guard)
        pe[i], ae[i], re[i] = e1, e2, er
        ok[i] = (e1 < a.accept_pos + 1e-6 and e2 < a.accept_ax + 1e-6)
    q[-1] = last; ok[-1] = True
    return q, pe, ae, re, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--home-q", type=float, nargs=10, required=True)
    ap.add_argument("--pre-s", type=float, default=2.5)
    ap.add_argument("--post-s", type=float, default=2.5)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--pz", type=float, default=0.99)
    ap.add_argument("--accept-pos-mm", type=float, default=1.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    ap.add_argument("--pos-guard-mm", type=float, default=1.5)
    ap.add_argument("--ax-guard-deg", type=float, default=3.0)
    ap.add_argument("--w-roll-ref", type=float, default=0.0)
    ap.add_argument("--w-post-ref", type=float, default=0.20)
    ap.add_argument("--w-smooth-ref", type=float, default=0.20)
    ap.add_argument("--w-elbow", type=float, default=0.3)
    ap.add_argument("--elbow-ref", type=float, nargs=3,
                    default=[-0.2, -0.8, -0.3])
    ap.add_argument("--elbow-delta", type=float, default=0.03)
    ap.add_argument("--elbow-lref", type=float, default=0.40)
    ap.add_argument("--elbow-tol-deg", type=float, default=30.0)
    ap.add_argument("--elbow-wmax", type=float, default=1.0)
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
    # 沿用源计划的工具模型: 手版无偏置; 带喷枪时用喷嘴偏置/轴,
    # 否则回位段按"腕点"refine, 且写出的 nozzle_xyz 会是腕点.
    _noff = (meta_src.get("nozzle_offset_wrist_m")
             or meta_src.get("nozzle_offset_wrist"))
    NS.O_USE = np.asarray(_noff, float) if _noff is not None else np.zeros(3)
    _nax = meta_src.get("nozzle_axis_wrist")
    if _nax is not None:
        NS.N_AX = np.asarray(_nax, float)
    q = tj["q"].astype(float)
    t = tj["t_wp"].astype(float)
    pz = float(a.pz)
    q_home = np.clip(np.asarray(a.home_q, float), NS.JLO_S, NS.JHI_S)
    n_pre = int(round(a.pre_s * a.fps)) + 1
    n_post = int(round(a.post_s * a.fps)) + 1
    s_pre = _min_jerk(n_pre)
    s_post = _min_jerk(n_post)

    # 关节空间 min-jerk 参考
    qref_pre = q_home[None, :] + s_pre[:, None] * (q[0] - q_home)[None, :]
    qref_post = q[-1][None, :] + s_post[:, None] * (q_home - q[-1])[None, :]

    q_pre, pe_pre, ae_pre, re_pre, ok_pre = _refine_seg(
        qref_pre, pz, NS.JLO_S, NS.JHI_S, a, q_home, q[0])
    q_post, pe_post, ae_post, re_post, ok_post = _refine_seg(
        qref_post, pz, NS.JLO_S, NS.JHI_S, a, q[-1], q_home)

    q_full = np.vstack([q_pre, q[1:], q_post[1:]])
    t_full = np.concatenate([np.linspace(0.0, a.pre_s, n_pre),
                             a.pre_s + t[1:],
                             a.pre_s + t[-1]
                             + np.linspace(0.0, a.post_s, n_post)[1:]])
    pz_full = np.full(len(q_full), pz)
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_full, pz_full)
    hvec = R @ NS.E_Y

    wall = tj["wall_xyz"].astype(float)
    wu = tj["wall_u"].astype(float)
    wh = tj["wall_h"].astype(float)
    kind = tj["kind"].astype(str)
    cls = tj["cls"].astype(str)
    zone = tj["zone"].astype(str)
    pos = tj["pos_err"].astype(float)
    axerr = tj["axis_err"].astype(float)
    ik = tj["ik_ok"].astype(bool)
    sang = tj["spray_angle"].astype(float)
    pitch = tj["pitch_deg"].astype(float)
    yaw = tj["yaw_deg"].astype(float)
    dr = tj["dir"].astype(int)

    # 起步墙点固定第一个喷涂点; 回位墙点固定最后一个喷涂点(手从那里离开)
    wall_full = np.vstack([np.tile(wall[0], (n_pre, 1)),
                           wall[1:],
                           np.tile(wall[-1], (n_post - 1, 1))])
    wu_full = np.concatenate([np.full(n_pre, wu[0]), wu[1:],
                              np.full(n_post - 1, wu[-1])])
    wh_full = np.concatenate([np.full(n_pre, wh[0]), wh[1:],
                              np.full(n_post - 1, wh[-1])])
    kind_full = np.concatenate([np.array(["start"] * n_pre), kind[1:],
                                np.array(["return"] * (n_post - 1))])
    cls_full = np.concatenate([np.array(["gray"] * n_pre), cls[1:],
                               np.array(["gray"] * (n_post - 1))])
    zone_full = np.concatenate([np.array(["home"] * n_pre), zone[1:],
                                np.array(["home"] * (n_post - 1))])
    pos_full = np.concatenate([pe_pre, pos[1:], pe_post[1:]])
    axerr_full = np.concatenate([ae_pre, axerr[1:], ae_post[1:]])
    re_full = np.concatenate([re_pre, np.zeros(len(q) - 1), re_post[1:]])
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
             hand_down_vec=hvec, q=q_full, pelvis=pz_full,
             pos_err=pos_full, axis_err=axerr_full, hand_down_err=re_full,
             ik_ok=ik_full, spray_angle=sang_full,
             pitch_deg=pitch_full, yaw_deg=yaw_full, dir=dir_full,
             row_heights=tj["row_heights"], row_params=tj["row_params"],
             uniform_stroke_u=tj["uniform_stroke_u"], u_robot=tj["u_robot"],
             t_wp=t_full)

    dq = np.linalg.norm(np.diff(q_full, axis=0), axis=1)
    pn_pre, an_pre, _, _, _, _, _ = NS.fk_nozzle_jac(
        q_pre, np.full(n_pre, pz))
    pn_post, an_post, _, _, _, _, _ = NS.fk_nozzle_jac(
        q_post, np.full(n_post, pz))
    pn_h, an_h, _, _, _, _, _ = NS.fk_nozzle_jac(
        q_home[None], np.array([pz]))
    p_home, a_home = pn_h[0], an_h[0]
    p_first, a_first = pn_pre[-1], an_pre[-1]
    p_last, a_last = pn_post[0], an_post[0]
    # 与任务直线的偏差(只报告)
    p_pre_line = p_home[None, :] + s_pre[:, None] * (p_first - p_home)[None, :]
    p_post_line = p_last[None, :] + s_post[:, None] * (p_home - p_last)[None, :]
    dev_pre = np.linalg.norm(pn_pre - p_pre_line, axis=1)
    dev_post = np.linalg.norm(pn_post - p_post_line, axis=1)
    # 轴与 slerp 的偏差(只报告)
    def _slerp(x, y, s):
        x = x / max(np.linalg.norm(x), 1e-12)
        y = y / max(np.linalg.norm(y), 1e-12)
        th = float(np.arccos(np.clip(x @ y, -1.0, 1.0)))
        if th < 1e-6:
            v = (1.0 - s) * x + s * y
            return v / max(np.linalg.norm(v), 1e-12)
        return ((np.sin((1.0 - s) * th) * x + np.sin(s * th) * y)
                / max(np.sin(th), 1e-12))
    a_pre_line = np.asarray([_slerp(a_home, a_first, float(s)) for s in s_pre])
    a_post_line = np.asarray([_slerp(a_last, a_home, float(s)) for s in s_post])
    ax_pre = np.rad2deg(np.arccos(np.clip(
        np.sum(an_pre * a_pre_line, axis=1), -1.0, 1.0)))
    ax_post = np.rad2deg(np.arccos(np.clip(
        np.sum(an_post * a_post_line, axis=1), -1.0, 1.0)))

    meta = dict(meta_src)
    meta.update({
        "method": "measured_home_same_branch_refine",
        "start_return": {
            "enabled": True,
            "home_q": [float(v) for v in q_home],
            "home_note": "measured on real robot",
            "pre_s": float(a.pre_s), "post_s": float(a.post_s),
            "pre_points": int(n_pre), "post_points": int(n_post),
            "profile": "home from real capture; start/return joint-space "
                       "5th min-jerk reference + same-branch nullspace "
                       "refinement (FK target, hand path unchanged)",
            "pre_max_err_mm": float(dev_pre.max() * 1000),
            "post_max_err_mm": float(dev_post.max() * 1000),
            "pre_max_ax_deg": float(ax_pre.max()),
            "post_max_ax_deg": float(ax_post.max()),
            "sequence": "measured_home -> trajectory_start -> spray -> "
                        "trajectory_end -> measured_home",
        },
        "same_branch_refine": {
            "segments": ["start", "return"],
            "target": "FK of reference q",
            "note": "hand path unchanged; nullspace elbow/posture only",
            "pos_guard_mm": a.pos_guard_mm, "ax_guard_deg": a.ax_guard_deg,
        },
        "n_points": int(len(q_full)),
        "duration_s": float(t_full[-1]),
        "ik_fail": int((~ik_full).sum()),
        "ik_strict": int(ik_full.sum()),
        "ik_loose": int((~ik_full).sum()),
        "q_adj_max_rad": float(dq.max()) if len(dq) else 0.0,
        "q_jumps_gt06": int((np.abs(np.diff(q_full, axis=0)).max(1) > 0.6).sum()),
        "action_limited": False,
    })
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[31] 起步 {n_pre}点 手点偏差(任务直线) max {dev_pre.max()*1000:.1f}mm; "
          f"回位 {n_post}点 max {dev_post.max()*1000:.1f}mm")
    print(f"[31] 合计 {len(q_full)}点 {t_full[-1]:.1f}s; q 相邻最大 "
          f"{dq.max():.4f}rad, q>0.6 {meta['q_jumps_gt06']}; "
          f"首帧 home={np.round(q_full[0],6).tolist()}")
    print(f"[31] 输出 {out}")


if __name__ == "__main__":
    main()
