# -*- coding: utf-8 -*-
"""每行最大平滑可达横向范围 -> 墙面(u-h)图. 诊断用.

对每个行高 h, 在若干个 pelvis(pz) 里取"最长连续可行 u 区间"最宽的一档,
把 [u_lo,u_hi] 画成墙面上的横条, 直观显示"两端宽/中段窄"的形状.

用法:
  python3 scripts/62_row_range_map.py --waist-yaw-deg 8 --out <png> \
      --u-lo -0.15 --u-hi 0.85 --h-lo 1.00 --h-hi 1.80 --h-step 0.05 --u-step 0.025
"""
import argparse
import importlib.util as _su
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "scripts"))
_sp = _su.spec_from_file_location(
    "ns24", os.path.join(BASE, "scripts", "24_nozzle_nullspace.py"))
NS = _su.module_from_spec(_sp)
_sp.loader.exec_module(NS)
NS.O_N = NS.AIRBRUSH_OFFSET.copy()
NS.O_USE = NS.AIRBRUSH_OFFSET.copy()
NS.N_AX = NS.AIRBRUSH_AXIS.copy()
NS.R_HAND_DOWN = NS.hand_down_R()
NS._BRANCH_MODE = "jump"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        BASE, "station/t3_plans/plan_20261111_cont64"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--waist-yaw-deg", type=float, default=8.0)
    ap.add_argument("--waist-rp-deg", type=float, default=6.0)
    ap.add_argument("--u-lo", type=float, default=-0.15)
    ap.add_argument("--u-hi", type=float, default=0.85)
    ap.add_argument("--u-step", type=float, default=0.025)
    ap.add_argument("--h-lo", type=float, default=1.00)
    ap.add_argument("--h-hi", type=float, default=1.80)
    ap.add_argument("--h-step", type=float, default=0.05)
    ap.add_argument("--pz-list", type=float, nargs="+", default=[0.99, 0.90, 0.80, 0.70])
    ap.add_argument("--accept-pos-mm", type=float, default=5.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    a = ap.parse_args()
    import json
    src = os.path.abspath(a.src)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"), encoding="utf8"))
    q_src = tj["q"].astype(float); su = tj["wall_u"].astype(float)
    sh = tj["wall_h"].astype(float)
    wall_x = float(np.median(tj["wall_xyz"].astype(float)[:, 0]))
    base_y = float(meta["stations"]["base"]["y"])
    d_wrist = float(meta.get("d_wrist", 0.40))
    safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO)); safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe; hi = NS._RAW_HI - safe
    wrp = np.deg2rad(a.waist_rp_deg)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp); hi[k] = min(hi[k], wrp)
    wyaw = np.deg2rad(a.waist_yaw_deg)
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)
    acc_p = a.accept_pos_mm * 1e-3; acc_a = float(np.deg2rad(a.accept_ax_deg))
    a_t = np.array([1.0, 0.0, 0.0]); elbow_ref = np.array([-0.2, -0.8, -0.3])

    def seed_for(u, h):
        return q_src[int(np.argmin((su - u) ** 2 + (sh - h) ** 2))].copy()

    def solve_at(u, h, pz, q_prev, first=False):
        p = np.array([wall_x - d_wrist, u - base_y, h])
        q_seed = seed_for(u, h)
        try:
            fs, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi)
        except Exception:
            fs = q_seed
        q, e1, e2, er, info, _ = NS.solve_point(
            p, a_t, [q_prev, fs, q_seed], pz, q_seed, q_prev, lo, hi,
            first=first, branch_jump_w=12.0, w_roll=0.0, w_post=0.0, w_smooth=0.3)
        q, e1, e2, er, info = NS.refine_nullspace(
            q, pz, p, a_t, q_seed, q_prev, lo, hi,
            w_roll=0.05, w_post=0.1, w_smooth=0.8, w_elbow=0.3,
            elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
            elbow_wmax=1.0, elbow_tol=np.deg2rad(20.0),
            pos_guard=acc_p, ax_guard=acc_a)
        return q, float(e1), float(e2), bool(e1 <= acc_p and e2 <= acc_a)

    us = np.round(np.arange(a.u_lo, a.u_hi + 1e-9, a.u_step), 4)
    hs = np.round(np.arange(a.h_lo, a.h_hi + 1e-9, a.h_step), 3)
    rows = []
    for h in hs:
        best = None
        for pz in a.pz_list:
            q_prev = seed_for(us[0], h); run = []; runs = []
            for i, u in enumerate(us):
                q, e1, e2, ok = solve_at(u, h, pz, q_prev, first=(i == 0))
                if ok:
                    run.append(u); q_prev = q
                else:
                    if len(run) >= 2:
                        runs.append((run[0], run[-1]))
                    run = []
            if len(run) >= 2:
                runs.append((run[0], run[-1]))
            if runs:
                lo_u, hi_u = max(runs, key=lambda t: t[1] - t[0])
                w = hi_u - lo_u
                if best is None or w > best[0]:
                    best = (w, lo_u, hi_u, pz)
        if best:
            rows.append((h, best[1], best[2], best[0], best[3]))
            print(f"h={h:.2f} pz={best[3]:.2f} u {best[1]:.3f}..{best[2]:.3f} 宽 {best[0]:.3f}m", flush=True)
        else:
            rows.append((h, None, None, 0.0, None))
            print(f"h={h:.2f} 无可行区间", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = [
        "Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.axvline(base_y, color="gray", ls="--", lw=1, label=f"base_y={base_y:.3f}")
    for h, ulo, uhi, w, pz in rows:
        if ulo is None:
            continue
        ax.plot([ulo, uhi], [h, h], color="#2a7", lw=7, solid_capstyle="butt")
        ax.text(uhi + 0.012, h, f"{w*100:.0f}cm pz{pz:.2f}", va="center", fontsize=8)
    # 当前交付带 (0.45m 底带)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((0.025, 1.05), 0.45, 0.20, fill=False, ec="tab:blue",
                           lw=2, ls="-", label="交付带 0.45m×3行"))
    ax.set_xlabel("wall u (m)  [横向]")
    ax.set_ylabel("wall h (m)  [高度]")
    ax.set_title(f"每行最大平滑可达横向范围 (新枪, 腰±{a.waist_yaw_deg:.0f}°/rp±{a.waist_rp_deg:.0f}°)")
    ax.grid(alpha=0.25); ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(a.u_lo, a.u_hi + 0.06); ax.set_ylim(a.h_lo - 0.03, a.h_hi + 0.03)
    fig.tight_layout(); fig.savefig(os.path.abspath(a.out), dpi=130)
    print("[62] 出图", a.out)


if __name__ == "__main__":
    main()