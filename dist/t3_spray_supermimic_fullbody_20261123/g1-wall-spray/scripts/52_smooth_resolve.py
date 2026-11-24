# -*- coding: utf-8 -*-
"""几何平滑 + 逐点回投 —— 消除 IK 腕部 staircase 振荡且保贴墙精度.

51 的纯 savgol 会把喷嘴推出验收(3.49->3.74mm), 因为腕振荡其实是 IK 在保精度.
本脚本: 先 savgol 得到平滑种子, 再逐点用"平滑种子 + 上一点"做种子重解 IK,
以强平滑/姿态权重把解拉回平滑流形, 同时主任务保证喷嘴贴墙. 结果既平滑又达标.

只改 stroke 段; 起步/回位不动. 之后接 50_smooth_time.py 时间参数化.

用法:
  python3 scripts/52_smooth_resolve.py --plan <plan> --out <new> \
      --window 9 --accept-pos-mm 3.5 --accept-ax-deg 3.0
"""
import argparse
import importlib.util as _su
import json
import os
import sys

import numpy as np
from scipy.signal import savgol_filter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "scripts"))
_sp = _su.spec_from_file_location(
    "ns24", os.path.join(BASE, "scripts", "24_nozzle_nullspace.py"))
NS = _su.module_from_spec(_sp)
_sp.loader.exec_module(NS)
NS.O_USE = NS.AIRBRUSH_OFFSET.copy()
NS.N_AX = NS.AIRBRUSH_AXIS.copy()
NS.R_HAND_DOWN = NS.hand_down_R()
NS._BRANCH_MODE = "jump"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=9)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    ap.add_argument("--w-post", type=float, default=0.6)
    ap.add_argument("--w-smooth", type=float, default=0.6)
    a = ap.parse_args()
    src = os.path.abspath(a.plan)
    out = os.path.abspath(a.out)
    if src == out:
        raise SystemExit("--out 不能等于 --plan")
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    q = d["q"].astype(float)
    kind = d["kind"].astype(str)
    wall_u = d["wall_u"].astype(float)
    wall_h = d["wall_h"].astype(float)
    wall_x = float(np.median(d["wall_xyz"].astype(float)[:, 0]))
    by = float(meta["stations"]["base"]["y"])
    dw = float(meta.get("d_wrist", 0.40))
    pz = float(np.median(d["pelvis"].astype(float)))
    s = np.where(kind == "stroke")[0]
    qs = q[s].copy()
    n = len(qs)
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = float(np.deg2rad(a.accept_ax_deg))
    safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    # 腰固定(与纯臂源计划一致): 用源计划 stroke 腰部实际范围锁死
    for k in (0, 1, 2):
        lo[k] = float(qs[:, k].min())
        hi[k] = float(qs[:, k].max())
    a_t = np.array([1.0, 0.0, 0.0])
    elbow_ref = np.array([-0.2, -0.8, -0.3])

    win = a.window if a.window % 2 == 1 else a.window + 1
    q_seed = savgol_filter(qs, win, a.order, axis=0, mode="interp")
    q_seed[0] = qs[0]
    q_seed[-1] = qs[-1]
    d2_before = np.abs(np.diff(qs, n=2, axis=0)).max()

    q_new = np.zeros_like(qs)
    q_new[0] = qs[0]
    q_prev = qs[0].copy()
    pes, axs = [], []
    n_fail = 0
    for i in range(n):
        p = np.array([wall_x - dw, wall_u[s[i]] - by, wall_h[s[i]]])
        seeds = [q_seed[i], q_prev]
        try:
            fs, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi)
            seeds.append(fs)
        except Exception:
            pass
        qr, e1, e2, er, info, ok = NS.solve_point(
            p, a_t, seeds, pz, q_seed[i], q_prev, lo, hi,
            first=(i == 0), branch_jump_w=5.0,
            w_roll=0.0, w_post=0.0, w_smooth=0.0)
        qr, e1, e2, er, info = NS.refine_nullspace(
            qr, pz, p, a_t, q_seed[i], q_prev, lo, hi,
            w_roll=0.02, w_post=a.w_post, w_smooth=a.w_smooth, w_elbow=0.3,
            elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
            elbow_wmax=1.0, elbow_tol=np.deg2rad(20.0),
            pos_guard=acc_p, ax_guard=acc_a)
        if e1 > acc_p or e2 > acc_a:
            n_fail += 1
        q_new[i] = qr
        q_prev = qr
        pes.append(e1)
        axs.append(e2)
    pes = np.asarray(pes)
    axs = np.asarray(axs)
    d2_after = np.abs(np.diff(q_new, n=2, axis=0)).max()
    print(f"[52] {n}点 回投: pos max {pes.max()*1000:.2f}mm "
          f"axis max {np.degrees(axs.max()):.2f}deg 超差 {n_fail}")
    print(f"[52] 振荡 d2 {d2_before:.4f} -> {d2_after:.4f}")
    if n_fail > 0:
        print(f"[52][警告] {n_fail} 点超差")
    q[s] = q_new
    d["q"] = q
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q, np.full(len(q), pz))
    d["nozzle_xyz"] = pn
    d["rob_xyz"] = pn
    d["wrist_xyz"] = pw
    d["nozzle_axis"] = an
    d["hand_down_vec"] = R @ NS.E_Y
    pe_all = np.linalg.norm(
        pn - np.column_stack([np.full(len(q), wall_x - dw),
                              wall_u - by, wall_h]), axis=1)
    ax_all = np.arccos(np.clip(an @ np.array([1.0, 0, 0]), -1, 1))
    d["pos_err"] = pe_all
    d["axis_err"] = ax_all
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    meta = dict(meta)
    meta["smooth_resolve"] = {
        "method": "savgol_seed_reproject", "window": win,
        "w_post": a.w_post, "w_smooth": a.w_smooth,
        "d2_before": float(d2_before), "d2_after": float(d2_after),
        "stroke_pos_max_mm": float(pes.max() * 1000),
        "stroke_axis_max_deg": float(np.degrees(axs.max())),
        "n_fail": int(n_fail),
    }
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print("[52] out", out)


if __name__ == "__main__":
    main()
