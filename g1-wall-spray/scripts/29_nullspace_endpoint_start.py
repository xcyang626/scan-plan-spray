# -*- coding: utf-8 -*-
"""起点=末端轨迹首点; 起步/回落都由零空间投影解.

动作链:
  q_init -> q_first(第一个喷涂点) -> spray(q[1:]) -> q_first
- 起步: 手点从 q_init 的 FK 点走到第一个喷涂点, 喷雾轴 slerp;
- 回落: 手点从最后一个喷涂点走回第一个喷涂点;
- 两段都用 24 的 solve_point/refine(零空间), 任务目标就是末端轨迹首点;
- 视觉上的 wall 点固定用 wall[0](第一个喷涂点), 不再用手点;
- q 连续: q_init/q_first/q[-1] 作为 q_src 混合锚, 避免逐点解换支.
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
NS = _su.module_from_spec(_sp); _sp.loader.exec_module(NS)
NS.O_USE = np.zeros(3)

_sp2 = _su.spec_from_file_location(
    "sr27", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "27_nullspace_start_return.py"))
SR = _su.module_from_spec(_sp2); _sp2.loader.exec_module(SR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pre-s", type=float, default=2.5)
    ap.add_argument("--post-s", type=float, default=2.5)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--initial-q", type=float, nargs=10, default=None)
    ap.add_argument("--branch-jump-w", type=float, default=5.0)
    ap.add_argument("--w-elbow", type=float, default=0.3)
    ap.add_argument("--elbow-ref", type=float, nargs=3, default=[-0.2, -0.8, -0.3])
    ap.add_argument("--elbow-tol-deg", type=float, default=30.0)
    ap.add_argument("--accept-pos-mm", type=float, default=5.0)
    ap.add_argument("--accept-ax-deg", type=float, default=5.0)
    ap.add_argument("--pos-guard-mm", type=float, default=1.5)
    ap.add_argument("--ax-guard-deg", type=float, default=3.0)
    a = ap.parse_args()
    a.accept_pos = a.accept_pos_mm * 1e-3
    a.accept_ax = float(np.deg2rad(a.accept_ax_deg))
    a.pos_guard = a.pos_guard_mm * 1e-3
    a.ax_guard = float(np.deg2rad(a.ax_guard_deg))
    a.pz = 0.99
    a.w_roll = 0.0; a.w_post = 0.0; a.w_smooth = 0.0
    a.w_roll_ref = 0.0; a.w_post_ref = 0.20; a.w_smooth_ref = 0.20
    a.elbow_delta = 0.03; a.elbow_lref = 0.40; a.elbow_wmax = 1.0
    a.no_refine = False

    src = os.path.abspath(a.src); out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    meta_src = json.load(open(os.path.join(src, "trajectory_meta.json"),
                              encoding="utf8"))
    q = tj["q"].astype(float); t = tj["t_wp"].astype(float)
    pz = tj["pelvis"].astype(float); pz0 = float(np.median(pz))
    q_first = q[0].copy(); q_last = q[-1].copy()
    q_init = (np.zeros(10) if a.initial_q is None
              else np.asarray(a.initial_q, float))
    q_init = np.clip(q_init, NS.JLO_S, NS.JHI_S)

    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q, pz)
    p_first, a_first = pn[0], an[0]
    p_last, a_last = pn[-1], an[-1]
    p_init, a_init = NS.fk_nozzle_jac(q_init[None], np.array([pz0]))[:2]
    p_init, a_init = p_init[0], a_init[0]

    n_pre = int(round(a.pre_s * a.fps)) + 1
    n_post = int(round(a.post_s * a.fps)) + 1
    s_pre = SR._min_jerk(n_pre); s_post = SR._min_jerk(n_post)
    p_pre = p_init[None, :] + s_pre[:, None] * (p_first - p_init)[None, :]
    a_pre = np.asarray([SR._slerp(a_init, a_first, float(s)) for s in s_pre])
    p_post = p_last[None, :] + s_post[:, None] * (p_first - p_last)[None, :]
    a_post = np.asarray([SR._slerp(a_last, a_first, float(s)) for s in s_post])
    # q_src 混合锚: 起点->首点, 末点->首点
    qsrc_pre = q_init[None, :] + s_pre[:, None] * (q_first - q_init)[None, :]
    qsrc_post = q_last[None, :] + s_post[:, None] * (q_first - q_last)[None, :]

    lo, hi = NS.JLO_S, NS.JHI_S
    q_pre, pe_pre, ae_pre, re_pre, ok_pre = SR._solve_seq(
        p_pre, a_pre, q_init, q_first, qsrc_pre, lo, hi, a, pre=True)
    q_post, pe_post, ae_post, re_post, ok_post = SR._solve_seq(
        p_post, a_post, q_first, q_last, qsrc_post, lo, hi, a, pre=False)
    q_pre[-1] = q_first; pe_pre[-1] = 0.0; ae_pre[-1] = 0.0; ok_pre[-1] = True
    q_post[0] = q_last; pe_post[0] = 0.0; ae_post[0] = 0.0; ok_post[0] = True

    q_full = np.vstack([q_pre, q[1:], q_post[1:]])
    t_full = np.concatenate([np.linspace(0, a.pre_s, n_pre),
                             a.pre_s + t[1:],
                             a.pre_s + t[-1] + np.linspace(0, a.post_s, n_post)[1:]])
    pz_full = np.concatenate([np.full(n_pre, pz0), pz[1:],
                              np.full(n_post - 1, pz0)])
    pn2, an2, pw2, R2, _, _, _ = NS.fk_nozzle_jac(q_full, pz_full)
    hvec = R2 @ NS.E_Y

    wall = tj["wall_xyz"].astype(float); wu = tj["wall_u"].astype(float)
    wh = tj["wall_h"].astype(float); kind = tj["kind"].astype(str)
    cls = tj["cls"].astype(str); zone = tj["zone"].astype(str)
    pos = tj["pos_err"].astype(float); axerr = tj["axis_err"].astype(float)
    ik = tj["ik_ok"].astype(bool); sang = tj["spray_angle"].astype(float)
    pitch = tj["pitch_deg"].astype(float); yaw = tj["yaw_deg"].astype(float)
    dr = tj["dir"].astype(int)

    # 视觉/墙点: 起步/回落固定用第一个喷涂点, 不再用手点
    wall_full = np.vstack([np.tile(wall[0], (n_pre, 1)),
                           wall[1:],
                           np.tile(wall[0], (n_post - 1, 1))])
    wu_full = np.concatenate([np.full(n_pre, wu[0]), wu[1:],
                              np.full(n_post - 1, wu[0])])
    wh_full = np.concatenate([np.full(n_pre, wh[0]), wh[1:],
                              np.full(n_post - 1, wh[0])])
    kind_full = np.concatenate([np.array(["start"] * n_pre), kind[1:],
                                np.array(["return"] * (n_post - 1))])
    cls_full = np.concatenate([np.array(["gray"] * n_pre), cls[1:],
                               np.array(["gray"] * (n_post - 1))])
    zone_full = np.concatenate([np.array(["home"] * n_pre), zone[1:],
                                np.array(["home"] * (n_post - 1))])
    pos_full = np.concatenate([pe_pre, pos[1:], pe_post[1:]])
    axerr_full = np.concatenate([ae_pre, axerr[1:], ae_post[1:]])
    hand_full = np.concatenate([re_pre, np.zeros(len(q) - 1), re_post[1:]])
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
             rob_xyz=pn2, nozzle_xyz=pn2, wrist_xyz=pw2, nozzle_axis=an2,
             hand_down_vec=hvec, q=q_full, pelvis=pz_full,
             pos_err=pos_full, axis_err=axerr_full, hand_down_err=hand_full,
             ik_ok=ik_full, spray_angle=sang_full,
             pitch_deg=pitch_full, yaw_deg=yaw_full, dir=dir_full,
             row_heights=tj["row_heights"], row_params=tj["row_params"],
             uniform_stroke_u=tj["uniform_stroke_u"], u_robot=tj["u_robot"],
             t_wp=t_full)
    dq = np.linalg.norm(np.diff(q_full, axis=0), axis=1)
    meta = dict(meta_src)
    meta.update({
        "method": "nullspace_endpoint_start",
        "start_return": {
            "enabled": True,
            "start_point": "first spray point (end-effector trajectory start)",
            "end_point": "first spray point (return target)",
            "initial_q": [float(v) for v in q_init],
            "pre_s": float(a.pre_s), "post_s": float(a.post_s),
            "pre_points": int(n_pre), "post_points": int(n_post),
            "profile": "task-space nullspace projection; hand path from q_init "
                       "to first spray and from last spray back to first spray",
            "pre_hand_err_mm": float(pe_pre.max() * 1000),
            "post_hand_err_mm": float(pe_post.max() * 1000),
            "pre_ax_deg": float(np.rad2deg(ae_pre.max())),
            "post_ax_deg": float(np.rad2deg(ae_post.max())),
            "sequence": "initial -> first spray -> spray -> last spray -> first spray",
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
    print(f"[29] 起步 {a.pre_s:.1f}s/{n_pre}点 手点 {pe_pre.max()*1000:.2f}mm "
          f"轴 {np.rad2deg(ae_pre.max()):.2f}deg; 回落 {a.post_s:.1f}s/{n_post}点 "
          f"手点 {pe_post.max()*1000:.2f}mm 轴 {np.rad2deg(ae_post.max()):.2f}deg")
    print(f"[29] 合计 {len(q_full)}点 {t_full[-1]:.1f}s; q 相邻最大 {dq.max():.3f}rad, "
          f"q>0.6 {meta['q_jumps_gt06']}")
    print(f"[29] 输出 {out}")


if __name__ == "__main__":
    main()
