# -*- coding: utf-8 -*-
"""之字形喷涂构建器 —— 小腰 + 整链强连续同支续解, 从源头消除换支振荡.

诊断结论(2026-11-13):
  * 单线定稿 plan_20261113_final 关节 sr/ep/wrr 顶限位(裕量0)却 d2=0.012 完全平滑
    -> 平滑的钥匙不是"裕量门", 而是"强连续同支续解"(不换支).
  * ca5 摆腰 yaw95/roll50/pitch45 超标且多分支选支在限位处跳支 -> 振荡.
  * 硬裕量门 m03 在 extremes 把候选全拒 -> 冻结-跳变+穿透.
  * 独立逐行解会让支链随高度漂移(中间行碎段) -> 必须整条之字当一条连续路径解.

本脚本: 腰 yaw±12/roll-pitch±6(小幅, 像人), 无裕量门, 把 start->row0->conn->row1
->...->row7->return 作为单一路径逐点强连续续解(branch_jump_w 大 + w_smooth 大),
支链永不跳, 各行自然对齐. 输出 q/kind/wall/名义 t_wp, 时间轴交给 50_smooth_time.py.

用法:
  python3 scripts/56_zigzag_smallwaist.py --u-lo -0.10 --u-hi 0.60 \
      --out station/t3_plans/plan_20261113_zig_sw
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--u-lo", type=float, default=-0.10)
    ap.add_argument("--u-hi", type=float, default=0.60)
    ap.add_argument("--h-lo", type=float, default=1.05)
    ap.add_argument("--h-hi", type=float, default=1.75)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--spacing", type=float, default=0.005)
    ap.add_argument("--conn-spacing", type=float, default=0.005)
    ap.add_argument("--waist-yaw-deg", type=float, default=12.0)
    ap.add_argument("--waist-rp-deg", type=float, default=6.0)
    ap.add_argument("--branch-jump-w", type=float, default=12.0)
    ap.add_argument("--w-smooth", type=float, default=0.8)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    ap.add_argument("--jump-max", type=float, default=0.6)
    ap.add_argument("--pz", type=float, default=0.99)
    ap.add_argument("--speed", type=float, default=0.08)
    ap.add_argument("--v-max", type=float, default=1.2)
    ap.add_argument("--dt-min", type=float, default=0.01)
    ap.add_argument("--home-q", type=float, nargs=10, default=HOME_M)
    ap.add_argument("--pre-s", type=float, default=2.5)
    ap.add_argument("--post-s", type=float, default=4.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--elbow-tol-deg", type=float, default=20.0)
    a = ap.parse_args()

    src = os.path.abspath(a.src)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    meta_src = json.load(open(os.path.join(src, "trajectory_meta.json"),
                              encoding="utf8"))
    q_src = tj["q"].astype(float)
    su = tj["wall_u"].astype(float)
    sh = tj["wall_h"].astype(float)
    wall_x = float(np.median(tj["wall_xyz"].astype(float)[:, 0]))
    base_y = float(meta_src.get("stations", {}).get("base", {}).get("y", 0.0))
    d_wrist = float(meta_src.get("d_wrist", 0.40))
    pz = a.pz
    safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    wrp = np.deg2rad(a.waist_rp_deg)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp); hi[k] = min(hi[k], wrp)
    wyaw = np.deg2rad(a.waist_yaw_deg)
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = float(np.deg2rad(a.accept_ax_deg))
    a_t = np.array([1.0, 0.0, 0.0])
    elbow_ref = np.array([-0.2, -0.8, -0.3])

    def target(u, h):
        return np.array([wall_x - d_wrist, u - base_y, h])

    def seed_for(u, h):
        k = int(np.argmin((su - u) ** 2 + (sh - h) ** 2))
        return q_src[k].copy()

    def solve_at(u, h, q_prev, first=False):
        p = target(u, h)
        q_seed = seed_for(u, h)
        try:
            fs, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi)
        except Exception:
            fs = q_seed
        seeds = [q_prev, fs, q_seed]
        q, e1, e2, er, info, _ = NS.solve_point(
            p, a_t, seeds, pz, q_seed, q_prev, lo, hi,
            first=first, branch_jump_w=a.branch_jump_w,
            w_roll=0.0, w_post=0.0, w_smooth=0.3)
        q, e1, e2, er, info = NS.refine_nullspace(
            q, pz, p, a_t, q_seed, q_prev, lo, hi,
            w_roll=0.05, w_post=0.1, w_smooth=a.w_smooth, w_elbow=0.3,
            elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
            elbow_wmax=1.0, elbow_tol=np.deg2rad(a.elbow_tol_deg),
            pos_guard=acc_p, ax_guard=acc_a)
        ok = bool(e1 <= acc_p + 1e-6 and e2 <= acc_a + 1e-6)
        return q, float(e1), float(e2), ok

    # ---- 几何路径: 之字形 (row0 左->右, conn 上, row1 右->左, ...) ----------
    hs = np.linspace(a.h_lo, a.h_hi, a.rows)
    n_row = max(2, int(round((a.u_hi - a.u_lo) / a.spacing)) + 1)
    n_conn = max(2, int(round((hs[1] - hs[0]) / a.conn_spacing)) + 1)
    path = []          # (u, h, kind, row_id)
    for r in range(a.rows):
        h = hs[r]
        if r % 2 == 0:
            us = np.linspace(a.u_lo, a.u_hi, n_row)
        else:
            us = np.linspace(a.u_hi, a.u_lo, n_row)
        if r == 0:
            for u in us:
                path.append((u, h, "stroke", r))
        else:
            for u in us[1:]:
                path.append((u, h, "stroke", r))
        if r < a.rows - 1:
            u_end = us[-1]
            for hh in np.linspace(h, hs[r + 1], n_conn)[1:]:
                path.append((u_end, hh, "connector", r))
    path = np.array([(u, h) for u, h, k, r in path], float)
    kinds = np.array([k for u, h, k, r in path])
    rowids = np.array([r for u, h, k, r in path])
    n = len(path)
    print(f"[56] 之字 {a.rows}行 u {a.u_lo:.3f}..{a.u_hi:.3f} "
          f"(宽 {a.u_hi-a.u_lo:.3f}m) h {hs[0]:.2f}..{hs[-1]:.2f} 共{n}点")

    # ---- 整链强连续同支续解 -------------------------------------------------
    q = np.zeros((n, 10)); pe = np.zeros(n); ae = np.zeros(n)
    ok = np.zeros(n, bool); jumps = np.zeros(n)
    q_prev = seed_for(path[0, 0], path[0, 1])
    for i in range(n):
        u, h = path[i]
        qi, e1, e2, oki = solve_at(u, h, q_prev, first=(i == 0))
        jumps[i] = float(np.abs(qi - q_prev).max()) if i > 0 else 0.0
        q[i] = qi; pe[i] = e1; ae[i] = e2; ok[i] = oki
        if oki:
            q_prev = qi
        if (i + 1) % 200 == 0:
            print(f"[56] {i+1}/{n} err {e1*1000:.2f}mm ok {oki}", flush=True)
    n_fail = int((~ok).sum())
    n_hop = int((jumps > a.jump_max).sum())
    print(f"[56] 达标 {ok.sum()}/{n} 失败 {n_fail} 换支 {n_hop}")
    # 逐行报告
    for r in range(a.rows):
        m = rowids == r
        if m.sum():
            d2 = np.abs(np.diff(q[m], n=2, axis=0)).max() if m.sum() > 2 else 0
            print(f"[56] 行{r} h={hs[r]:.2f} {m.sum()}点 pos {pe[m].max()*1000:.2f}mm "
                  f"axis {np.degrees(ae[m].max()):.2f}deg d2 {d2:.4f} "
                  f"fail {(~ok[m]).sum()}")
    wact = q[:, :3].max(0) - q[:, :3].min(0)
    print(f"[56] 腰活动量deg yaw {np.degrees(wact[0]):.1f} "
          f"roll {np.degrees(wact[1]):.1f} pitch {np.degrees(wact[2]):.1f}")

    # ---- 起步/回位 (实机实测位 M, 同支 refine, 首末=M) ----------------------
    q_home = np.clip(np.asarray(a.home_q, float), lo, hi)
    a31 = SimpleNamespace(
        w_roll_ref=0.0, w_post_ref=0.20, w_smooth_ref=0.20, w_elbow=0.3,
        elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
        elbow_wmax=1.0, elbow_tol_deg=a.elbow_tol_deg,
        pos_guard=acc_p, ax_guard=acc_a, accept_pos=acc_p, accept_ax=acc_a)
    n_pre = int(round(a.pre_s * a.fps)) + 1
    n_post = int(round(a.post_s * a.fps)) + 1
    s_pre = M31._min_jerk(n_pre)
    s_post = M31._min_jerk(n_post)
    qref_pre = q_home[None] + s_pre[:, None] * (q[0] - q_home)[None]
    qref_post = q[-1][None] + s_post[:, None] * (q_home - q[-1])[None]
    q_pre, pe_pre, ae_pre, re_pre, ok_pre = M31._refine_seg(
        qref_pre, pz, lo, hi, a31, q_home, q[0])
    q_post, pe_post, ae_post, re_post, ok_post = M31._refine_seg(
        qref_post, pz, lo, hi, a31, q[-1], q_home)
    q_full = np.vstack([q_pre, q[1:], q_post[1:]])
    pe_full = np.concatenate([pe_pre, pe[1:], pe_post[1:]])
    ae_full = np.concatenate([ae_pre, ae[1:], ae_post[1:]])
    ok_full = np.concatenate([ok_pre, ok[1:], ok_post[1:]])
    kind_full = np.concatenate([np.array(["start"] * n_pre), kinds[1:],
                                np.array(["return"] * (n_post - 1))])
    wall_u = np.concatenate([np.full(n_pre, path[0, 0]), path[1:, 0],
                             np.full(n_post - 1, path[-1, 0])])
    wall_h = np.concatenate([np.full(n_pre, path[0, 1]), path[1:, 1],
                             np.full(n_post - 1, path[-1, 1])])
    nf = len(q_full)
    wall_xyz = np.column_stack([np.full(nf, wall_x), wall_u, wall_h])
    pz_full = np.full(nf, pz)
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_full, pz_full)
    # 名义时间轴(50 会重做加速度受限): 喷涂段 du/speed, 其余 dq/v_max
    du = np.abs(np.diff(wall_u))
    dq = np.abs(np.diff(q_full, axis=0)).max(1)
    kk = kind_full
    is_stroke = (kk[:-1] == "stroke") & (kk[1:] == "stroke")
    dt = np.full(nf - 1, a.dt_min)
    dt[is_stroke] = np.maximum(du[is_stroke] / a.speed, a.dt_min)
    dt[~is_stroke] = np.maximum(dq[~is_stroke] / a.v_max, a.dt_min)
    dt = np.maximum(dt, np.maximum(dq / a.v_max, a.dt_min))
    t_full = np.concatenate([[0.0], np.cumsum(dt)])

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=wall_u, wall_h=wall_h, wall_xyz=wall_xyz,
             kind=kind_full, cls=np.where(ok_full, "green", "red"),
             zone=np.where(kind_full == "stroke", "stand", "home"),
             rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw, nozzle_axis=an,
             hand_down_vec=R @ NS.E_Y, q=q_full, pelvis=pz_full,
             pos_err=pe_full, axis_err=ae_full,
             hand_down_err=np.zeros(nf), ik_ok=ok_full,
             spray_angle=np.full(nf, 90.0),
             pitch_deg=np.zeros(nf), yaw_deg=np.zeros(nf),
             dir=np.ones(nf, int), t_wp=t_full)
    meta = dict(meta_src)
    meta.update({
        "method": "zigzag_smallwaist_chain_continuity",
        "n_points": nf, "duration_s": float(t_full[-1]),
        "zigzag": {"rows": a.rows, "u_lo": a.u_lo, "u_hi": a.u_hi,
                   "width_m": a.u_hi - a.u_lo,
                   "h_lo": float(hs[0]), "h_hi": float(hs[-1]),
                   "spacing_m": a.spacing, "n_stroke": int((kinds == "stroke").sum()),
                   "n_connector": int((kinds == "connector").sum())},
        "waist_yaw_deg": a.waist_yaw_deg, "waist_rp_deg": a.waist_rp_deg,
        "waist_activity_rad": wact.tolist(),
        "continuity": {"branch_jump_w": a.branch_jump_w, "w_smooth": a.w_smooth,
                       "n_fail": n_fail, "n_hop": n_hop},
        "start_return": {"pre_points": n_pre, "post_points": n_post,
                         "home_q": list(a.home_q)},
        "d_wrist": d_wrist,
    })
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[56] 合计 {nf}点 {t_full[-1]:.2f}s 首末=M "
          f"{np.allclose(q_full[0], q_home)}/{np.allclose(q_full[-1], q_home)}")
    print("[56] out", out)


if __name__ == "__main__":
    main()