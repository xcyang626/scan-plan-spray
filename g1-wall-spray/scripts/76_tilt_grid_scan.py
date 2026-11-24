# -*- coding: utf-8 -*-
"""76 = 显式锥角网格扫描: 逐点尝试锥内 (tilt, 方位) 目标, 统计最大可行区间.

与 57g 的软轴锥不同: 这里把每个倾斜方向当作**硬 6D 目标**去解, 明确检验
"枪轴偏离法向 0~30°" 能否把可达范围拉开. 每个点取所有方向里可解(≤3.5mm、
枪身外侧、q9 约束)的那一个; 只要有一个方向可行, 该 u 就算可行.

用法:
  python3 scripts/76_tilt_grid_scan.py --src <plan> --rows 1.75 1.05 --pz 0.99 0.99 \
     --u-lo 0 --u-hi 0.9 --step 0.03 --d-wrist 0.35 --base-x -0.05 \
     --gun-margin-m -0.06 --fix-q9-deg 0.3475 --q9-tol-deg 10 \
     --tilts 0 10 20 30 --az-step 45
"""
import argparse
import importlib.util as _su
import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, fname):
    sp = _su.spec_from_file_location(name, os.path.join(BASE, "scripts", fname))
    mod = _su.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


NS = _load("ns24", "24b_nozzle_nullspace_og.py")
NS.O_USE = np.array([-0.0750, 0.0, -0.0722 - 0.044])
NS.O_N = NS.O_USE.copy()
NS.N_AX = np.array([0.0, 0.0, -1.0])
LAT = np.array([-1.0, 0.0, 0.0])


def axis_of(tilt_deg, az_deg):
    t = np.deg2rad(tilt_deg); az = np.deg2rad(az_deg)
    return np.array([np.cos(t), np.sin(t) * np.cos(az), np.sin(t) * np.sin(az)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        BASE, "station/t3_plans/plan_CB_3row50_arc_pz990_850_710"))
    ap.add_argument("--rows", type=float, nargs="+", required=True)
    ap.add_argument("--pz", type=float, nargs="+", required=True)
    ap.add_argument("--u-lo", type=float, default=0.0)
    ap.add_argument("--u-hi", type=float, default=0.9)
    ap.add_argument("--step", type=float, default=0.03)
    ap.add_argument("--d-wrist", type=float, default=0.35)
    ap.add_argument("--base-x", type=float, default=-0.05)
    ap.add_argument("--base-y", type=float, default=0.535)
    ap.add_argument("--waist-yaw-deg", type=float, default=60.0)
    ap.add_argument("--waist-rp-deg", type=float, default=0.1)
    ap.add_argument("--safe-margin", type=float, default=0.03)
    ap.add_argument("--gun-margin-m", type=float, default=0.02)
    ap.add_argument("--gun-tilt-deg", type=float, default=45.0)
    ap.add_argument("--free-band-m", type=float, default=0.20)
    ap.add_argument("--fix-q9-deg", type=float, default=None)
    ap.add_argument("--q9-tol-deg", type=float, default=0.0)
    ap.add_argument("--tilts", type=float, nargs="+", default=[0, 10, 20, 30])
    ap.add_argument("--az-step", type=float, default=45.0)
    ap.add_argument("--tool-real", action="store_true",
                    help="真实 airbrush_link: offset (0.0299,0,-0.0455), axis +x, "
                         "枪身横向 -z, 枪身朝下 (腕系)")
    ap.add_argument("--tool-offset", type=float, nargs=3, default=None,
                    help="工具偏移(腕系) m; 真实 airbrush: 0.0299 0 -0.0455")
    ap.add_argument("--tool-axis", type=float, nargs=3, default=None,
                    help="喷雾轴(腕系); 真实 airbrush: 1 0 0")
    ap.add_argument("--n-random", type=int, default=12,
                    help="每点附加随机种子数(真实工具需要冷启动分支)")
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    a = ap.parse_args()
    if a.tool_real:
        NS.O_USE = np.array([0.0299, 0.0, -0.0455]); NS.O_N = NS.O_USE.copy()
        NS.N_AX = np.array([1.0, 0.0, 0.0])
    if a.tool_offset is not None:
        NS.O_USE = np.array(a.tool_offset, float); NS.O_N = NS.O_USE.copy()
    if a.tool_axis is not None:
        NS.N_AX = np.array(a.tool_axis, float)
    if a.tool_offset is not None or a.tool_axis is not None:
        print(f"[76] 工具: offset {np.round(NS.O_USE,4)} axis {np.round(NS.N_AX,3)}", flush=True)

    src = os.path.abspath(a.src)
    d = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    q_src = d["q"].astype(float)
    su = d["wall_u"].astype(float); sh = d["wall_h"].astype(float)
    ks = d["kind"].astype(str)
    wall_x = float(np.median(d["wall_xyz"].astype(float)[:, 0]))
    mask = np.isin(ks, ["stroke", "arc", "connector"])
    idx_src = np.where(mask)[0]

    safe = np.minimum(a.safe_margin, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe; hi = NS._RAW_HI - safe
    wyaw = np.deg2rad(a.waist_yaw_deg); wrp = np.deg2rad(a.waist_rp_deg)
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp); hi[k] = min(hi[k], wrp)
    if a.fix_q9_deg is not None:
        _q9 = float(np.deg2rad(a.fix_q9_deg)); _t = float(np.deg2rad(a.q9_tol_deg))
        if _t > 1e-9:
            lo[9] = max(lo[9], _q9 - _t); hi[9] = min(hi[9], _q9 + _t)
            print(f"[76] q9 限位带 [{np.degrees(lo[9]):+.1f},{np.degrees(hi[9]):+.1f}]°")
        else:
            NS._FIX_IDX = 9; NS._FIX_VAL = _q9
            print(f"[76] q9 锁死 {a.fix_q9_deg:.3f}°")

    if a.tool_real:
        _lat = NS.O_USE - float(NS.O_USE @ NS.N_AX) * NS.N_AX
        LAT = _lat / max(float(np.linalg.norm(_lat)), 1e-9)   # (0,0,-1)
        print(f"[76] 真实工具: LAT {np.round(LAT,3)} (枪身横向=腕系-z), 枪身朝下", flush=True)
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = np.deg2rad(a.accept_ax_deg)
    tg = np.deg2rad(a.gun_tilt_deg)
    DD = np.array([0.0, -np.cos(tg), -np.sin(tg)])
    DU = np.array([0.0, -np.cos(tg), +np.sin(tg)])
    DO = np.array([0.0, -1.0, 0.0])
    axes = []
    for t in a.tilts:
        azs = [0.0] if t <= 1e-9 else np.arange(0.0, 360.0, a.az_step)
        for az in azs:
            axes.append((t, float(az), axis_of(t, az)))

    def gun_dir(hh, pzv):
        if a.tool_real:
            return np.array([0.0, 0.0, -1.0])
        sh_z = pzv + 0.34886
        fr = sh_z - a.free_band_m
        if hh >= sh_z:
            return DU
        if hh <= fr:
            return DD
        mid = 0.5 * (sh_z + fr)
        if hh >= mid:
            f = (sh_z - hh) / max(sh_z - mid, 1e-9); b, g = DU, DO
        else:
            f = (mid - hh) / max(mid - fr, 1e-9); b, g = DO, DD
        v = (1 - f) * b + f * g
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def R_quad(axis, hh, pzv):
        dq = gun_dir(hh, pzv)
        dq = dq - float(dq @ axis) * axis
        n = float(np.linalg.norm(dq))
        dq = dq / n if n > 1e-9 else np.array([0.0, 0.0, -1.0])
        c = np.zeros((3, 3))
        if a.tool_real:
            # R@N_AX=axis (N_AX=+x), R@LAT=dq (LAT=-z)
            c[:, 0] = axis; c[:, 2] = -dq
            c[:, 1] = np.cross(c[:, 2], c[:, 0])
        else:
            c[:, 0] = -dq; c[:, 2] = -axis
            c[:, 1] = np.cross(c[:, 2], c[:, 0])
        return c

    def try_one(uu, hh, pzv, axis):
        p = np.array([wall_x - a.d_wrist - a.base_x, uu - a.base_y, hh])
        k = int(idx_src[int(np.argmin((su[idx_src] - uu) ** 2 + (sh[idx_src] - hh) ** 2))])
        q_seed = np.clip(q_src[k], lo, hi)
        try:
            fs, _, _ = NS.full_pose_seed(q_seed, pzv, p, lo, hi)
        except Exception:
            fs = q_seed
        try:
            fq, _, _ = NS.full_pose_seed(q_seed, pzv, p, lo, hi, R_ref=R_quad(axis, hh, pzv))
        except Exception:
            fq = None
        _rng = np.random.default_rng(7)
        seeds = [q_seed, fs] + ([] if fq is None else [fq]) + \
                [lo + (hi - lo) * _rng.random(10) for _ in range(max(0, a.n_random))]
        q, e1, e2, er, info, _ = NS.solve_point(
            p, axis, seeds, pzv, q_seed, q_seed, lo, hi, first=True,
            branch_jump_w=0.0, w_roll=0.15, w_post=0.0, w_smooth=0.3,
            roll_ax=LAT, roll_tgt=gun_dir(hh, pzv))
        q, e1, e2, er, info = NS.refine_nullspace(
            q, pzv, p, axis, q_seed, q_seed, lo, hi,
            w_roll=0.30, w_post=0.1, w_smooth=0.8, w_elbow=0.3,
            elbow_ref=np.array([-0.2, -0.8, -0.3]), elbow_delta=0.03,
            elbow_lref=0.40, elbow_wmax=1.0, elbow_tol=np.deg2rad(20),
            pos_guard=acc_p, ax_guard=acc_a, roll_ax=LAT,
            roll_tgt=gun_dir(hh, pzv))
        ok = bool(e1 <= acc_p + 1e-6 and e2 <= acc_a + 1e-6)
        _, _, _, R, _, _, _ = NS.fk_nozzle_jac(q[None], np.array([pzv]))
        off = R[0] @ NS.O_USE
        gok = bool(off[1] <= -a.gun_margin_m)
        return ok and gok, e1

    us = np.arange(a.u_lo, a.u_hi + 1e-9, a.step)
    for hh, pzv in zip(a.rows, a.pz):
        greens = []
        for uu in us:
            best = None
            for t, az, ax in axes:
                ok, e1 = try_one(float(uu), hh, pzv, ax)
                if ok:
                    best = (t, az, e1); break
            if best is not None:
                greens.append(float(uu))
        if greens:
            gaps = np.diff(greens)
            segs = []; s = greens[0]
            for i, g in enumerate(gaps):
                if g > a.step * 1.5:
                    segs.append((s, greens[i])); s = greens[i + 1]
            segs.append((s, greens[-1]))
            bestseg = max(segs, key=lambda x: x[1] - x[0])
            segtxt = " ".join(f"[{x:.3f},{y:.3f}]" for x, y in segs)
            print(f"[76] h={hh:.2f} pz={pzv:.2f}: 可行 {len(greens)}/{len(us)} "
                  f"最大区间 u∈[{bestseg[0]:.3f},{bestseg[1]:.3f}] "
                  f"宽 {bestseg[1]-bestseg[0]:.3f}m | 各段 {segtxt}", flush=True)
        else:
            print(f"[76] h={hh:.2f} pz={pzv:.2f}: 全灭", flush=True)


if __name__ == "__main__":
    main()
