# -*- coding: utf-8 -*-
"""平滑单直线 —— 小幅腰部摆动 + 强连续 IK, 消除腕部振荡/关节速度突变.

背景: 纯臂(腰固定)宽线会顶腕/肘限位 -> IK 在限位处来回弹 -> 关节速度突变.
本脚本: 允许腰 roll/pitch 小幅摆动(默认±12°, yaw=0, 像人一样和谐), 用强平滑
权重逐点续解, 放宽轴向容差避免腕部过驱动, 得到几何平滑的直线. 之后接
50_smooth_time.py 做加速度受限时间参数化.

用法:
  python3 scripts/53_smooth_line.py --h 1.45 --u-lo -0.20 --u-hi 0.60 \
      --waist-rp-deg 12 --speed 0.08 --out <plan>
"""
import argparse
import importlib.util as _su
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "scripts"))


def _load(name, fname):
    sp = _su.spec_from_file_location(
        name, os.path.join(BASE, "scripts", fname))
    mod = _su.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


NS = _load("ns24", "24_nozzle_nullspace.py")
M31 = _load("m31", "31_start_at_home.py")
NS.O_N = NS.AIRBRUSH_OFFSET.copy()
NS.O_USE = NS.AIRBRUSH_OFFSET.copy()
NS.N_AX = NS.AIRBRUSH_AXIS.copy()
NS.R_HAND_DOWN = NS.hand_down_R()
NS._BRANCH_MODE = "jump"

HOME_M = [-0.0034826, 0.0080023, 0.003652,
          0.1425692, -0.1548118, -0.0070084, -0.3807841,
          0.0017313, -0.0138046, 0.006065]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        BASE, "station/t3_plans/plan_20261111_cont64"))
    ap.add_argument("--h", type=float, required=True)
    ap.add_argument("--u-lo", type=float, required=True)
    ap.add_argument("--u-hi", type=float, required=True)
    ap.add_argument("--waist-rp-deg", type=float, default=12.0)
    ap.add_argument("--waist-yaw-deg", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=0.08)
    ap.add_argument("--spacing", type=float, default=0.005)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--accept-ax-deg", type=float, default=5.0)
    ap.add_argument("--w-smooth", type=float, default=1.0)
    ap.add_argument("--w-post", type=float, default=0.3)
    ap.add_argument("--pz", type=float, default=0.99)
    ap.add_argument("--home-q", type=float, nargs=10, default=HOME_M)
    ap.add_argument("--pre-s", type=float, default=2.5)
    ap.add_argument("--post-s", type=float, default=4.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--v-max", type=float, default=1.2)
    ap.add_argument("--dt-min", type=float, default=0.01)
    ap.add_argument("--off-lead", type=float, default=0.15)
    ap.add_argument("--on-lag", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tj = np.load(os.path.join(a.src, "trajectory.npz"), allow_pickle=True)
    meta_src = json.load(open(os.path.join(a.src, "trajectory_meta.json"),
                              encoding="utf8"))
    q_src = tj["q"].astype(float)
    su = tj["wall_u"].astype(float)
    sh = tj["wall_h"].astype(float)
    wall_x = float(np.median(tj["wall_xyz"].astype(float)[:, 0]))
    base_y = float(meta_src["stations"]["base"]["y"])
    d_wrist = float(meta_src.get("d_wrist", 0.40))
    pz = a.pz
    safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    wrp = np.deg2rad(a.waist_rp_deg)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp)
        hi[k] = min(hi[k], wrp)
    wyaw = np.deg2rad(a.waist_yaw_deg)
    lo[0] = max(lo[0], -wyaw)
    hi[0] = min(hi[0], wyaw)
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = float(np.deg2rad(a.accept_ax_deg))
    a_t = np.array([1.0, 0.0, 0.0])
    elbow_ref = np.array([-0.2, -0.8, -0.3])

    def target(u):
        return np.array([wall_x - d_wrist, u - base_y, a.h])

    def seed_for(u):
        k = int(np.argmin((su - u) ** 2 + (sh - a.h) ** 2))
        return q_src[k].copy()

    n_line = max(2, int(round((a.u_hi - a.u_lo) / a.spacing)) + 1)
    us_line = np.linspace(a.u_lo, a.u_hi, n_line)
    q_prev = seed_for(us_line[0])
    qs, e1s, e2s, oks = [], [], [], []
    for i, u in enumerate(us_line):
        p = target(u)
        q_seed = seed_for(u)
        try:
            fs, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi)
        except Exception:
            fs = q_seed
        seeds = [q_prev, fs, q_seed]
        q, e1, e2, er, info, _ = NS.solve_point(
            p, a_t, seeds, pz, q_seed, q_prev, lo, hi,
            first=(i == 0), branch_jump_w=8.0,
            w_roll=0.0, w_post=0.0, w_smooth=a.w_smooth * 0.3)
        q, e1, e2, er, info = NS.refine_nullspace(
            q, pz, p, a_t, q_seed, q_prev, lo, hi,
            w_roll=0.05, w_post=a.w_post, w_smooth=a.w_smooth, w_elbow=0.3,
            elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
            elbow_wmax=1.0, elbow_tol=np.deg2rad(20.0),
            pos_guard=acc_p, ax_guard=acc_a)
        ok = bool(e1 <= acc_p + 1e-6 and e2 <= acc_a + 1e-6)
        qs.append(q)
        e1s.append(e1)
        e2s.append(e2)
        oks.append(ok)
        if ok:
            q_prev = q
    q_line = np.asarray(qs)
    e1s = np.asarray(e1s)
    e2s = np.asarray(e2s)
    oks = np.asarray(oks)
    # 最长连续达标段
    runs = []
    i = 0
    while i < len(oks):
        if not oks[i]:
            i += 1
            continue
        j = i
        while (j + 1 < len(oks) and oks[j + 1]
               and np.abs(q_line[j + 1] - q_line[j]).max() <= 0.6):
            j += 1
        runs.append((i, j))
        i = j + 1
    i0, i1 = max(runs, key=lambda t: t[1] - t[0])
    us_line = us_line[i0:i1 + 1]
    q_line = q_line[i0:i1 + 1]
    e1s = e1s[i0:i1 + 1]
    e2s = e2s[i0:i1 + 1]
    n_line = len(us_line)
    d2 = np.abs(np.diff(q_line, n=2, axis=0)).max()
    print(f"[53] 直线 {n_line}点 u {us_line[0]:.3f}..{us_line[-1]:.3f} "
          f"(长 {us_line[-1]-us_line[0]:.3f}m) pos max {e1s.max()*1000:.2f}mm "
          f"axis max {np.degrees(e2s.max()):.2f}deg 振荡d2 {d2:.4f}")
    # 腰活动量
    wact = q_line[:, :3].max(0) - q_line[:, :3].min(0)
    print(f"[53] 腰活动量 yaw {wact[0]:.3f} roll {wact[1]:.3f} "
          f"pitch {wact[2]:.3f} rad")

    # 恒速时间轴
    ds = np.diff(us_line)
    dq_gate = np.abs(np.diff(q_line, axis=0)).max(1)
    dt = np.maximum(ds / a.speed, np.maximum(dq_gate / a.v_max, a.dt_min))
    t_line = np.concatenate([[0.0], np.cumsum(dt)])

    # 起步/回位
    q_home = np.clip(np.asarray(a.home_q, float), lo, hi)
    a31 = SimpleNamespace(
        w_roll_ref=0.0, w_post_ref=0.20, w_smooth_ref=0.20, w_elbow=0.3,
        elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
        elbow_wmax=1.0, elbow_tol_deg=20.0,
        pos_guard=acc_p, ax_guard=acc_a, accept_pos=acc_p, accept_ax=acc_a)
    n_pre = int(round(a.pre_s * a.fps)) + 1
    n_post = int(round(a.post_s * a.fps)) + 1
    s_pre = M31._min_jerk(n_pre)
    s_post = M31._min_jerk(n_post)
    qref_pre = q_home[None] + s_pre[:, None] * (q_line[0] - q_home)[None]
    qref_post = q_line[-1][None] + s_post[:, None] * (q_home - q_line[-1])[None]
    q_pre, pe_pre, ae_pre, re_pre, ok_pre = M31._refine_seg(
        qref_pre, pz, lo, hi, a31, q_home, q_line[0])
    q_post, pe_post, ae_post, re_post, ok_post = M31._refine_seg(
        qref_post, pz, lo, hi, a31, q_line[-1], q_home)
    q_full = np.vstack([q_pre, q_line[1:], q_post[1:]])
    t_full = np.concatenate([np.linspace(0.0, a.pre_s, n_pre),
                             a.pre_s + t_line[1:],
                             a.pre_s + t_line[-1]
                             + np.linspace(0.0, a.post_s, n_post)[1:]])
    dq_all = np.abs(np.diff(q_full, axis=0)).max(1)
    dt_all = np.diff(t_full)
    need = np.maximum(dt_all, np.maximum(dq_all / a.v_max, a.dt_min))
    t_full = np.concatenate([[0.0], np.cumsum(need)])

    pz_full = np.full(len(q_full), pz)
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_full, pz_full)
    wall_line = np.column_stack([np.full(n_line, wall_x), us_line,
                                 np.full(n_line, a.h)])
    wall_full = np.vstack([np.tile(wall_line[0], (n_pre, 1)),
                           wall_line[1:],
                           np.tile(wall_line[-1], (n_post - 1, 1))])
    wu_full = np.concatenate([np.full(n_pre, us_line[0]), us_line[1:],
                              np.full(n_post - 1, us_line[-1])])
    wh_full = np.concatenate([np.full(n_pre, a.h),
                              np.full(n_line - 1 + n_post - 1, a.h)])
    kind_full = np.concatenate([np.array(["start"] * n_pre),
                                np.array(["stroke"] * n_line)[1:],
                                np.array(["return"] * (n_post - 1))])
    cls_full = np.concatenate([np.array(["gray"] * n_pre),
                               np.array(["green"] * (n_line - 1)),
                               np.array(["gray"] * (n_post - 1))])
    zone_full = np.concatenate([np.array(["home"] * n_pre),
                                np.array(["stand"] * (n_line - 1)),
                                np.array(["home"] * (n_post - 1))])
    pos_full = np.concatenate([pe_pre, e1s[1:], pe_post[1:]])
    ax_full = np.concatenate([ae_pre, e2s[1:], ae_post[1:]])
    re_full = np.concatenate([re_pre, np.zeros(n_line - 1), re_post[1:]])
    ik_full = np.concatenate([ok_pre, np.ones(n_line - 1, bool), ok_post[1:]])

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=wu_full, wall_h=wh_full, wall_xyz=wall_full,
             kind=kind_full, cls=cls_full, zone=zone_full,
             rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw, nozzle_axis=an,
             hand_down_vec=R @ NS.E_Y, q=q_full, pelvis=pz_full,
             pos_err=pos_full, axis_err=ax_full, hand_down_err=re_full,
             ik_ok=ik_full, spray_angle=np.full(len(q_full), 90.0),
             pitch_deg=np.zeros(len(q_full)), yaw_deg=np.zeros(len(q_full)),
             dir=np.ones(len(q_full), int), t_wp=t_full)
    t_line_start = float(t_full[n_pre - 1])
    t_line_end = float(t_full[n_pre - 1 + n_line - 1])
    t_on = t_line_start + a.on_lag
    t_off = t_line_end - a.off_lead
    meta = dict(meta_src)
    meta.update({
        "method": "smooth_line_small_waist",
        "duration_s": float(t_full[-1]),
        "n_points": len(q_full),
        "single_line": {"h": a.h, "u_lo": float(us_line[0]),
                        "u_hi": float(us_line[-1]),
                        "length_m": float(us_line[-1] - us_line[0]),
                        "n_points": n_line, "speed_mps": a.speed,
                        "line_start_s": t_line_start, "line_end_s": t_line_end},
        "start_return": {"pre_points": n_pre, "home_q": list(a.home_q)},
        "waist_rp_deg": a.waist_rp_deg, "waist_yaw_deg": a.waist_yaw_deg,
        "waist_activity_rad": wact.tolist(),
        "geometry_d2": float(d2),
        "timing": {"speed_mps": a.speed, "v_max_rad_s": a.v_max,
                   "dt_min_s": a.dt_min},
    })
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    tl = {"plan": out, "duration_s": round(float(t_full[-1]), 3),
          "off_lead_s": a.off_lead, "on_lag_s": a.on_lag,
          "events": [{"t": round(t_on, 3), "state": 1},
                     {"t": round(t_off, 3), "state": 0}],
          "intervals": [[round(t_on, 3), round(t_off, 3)]]}
    json.dump(tl, open(os.path.join(out, "spray_timeline.json"), "w",
                       encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[53] 合计 {len(q_full)}点 {t_full[-1]:.2f}s "
          f"开 {t_on:.2f}s 关 {t_off:.2f}s 首末=M "
          f"{np.allclose(q_full[0], q_home)}/{np.allclose(q_full[-1], q_home)}")
    print("[53] out", out)


if __name__ == "__main__":
    main()
