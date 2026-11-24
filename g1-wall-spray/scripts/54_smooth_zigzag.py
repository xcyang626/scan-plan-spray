# -*- coding: utf-8 -*-
"""之字形几何平滑 —— 对每条横行独立 savgol, 换行段轻平滑, 保贴墙精度.

之字形速度突变主要来自各横行 IK 腕/肘限位振荡. 本脚本对每个连续 stroke 段
独立 Savitzky-Golay 平滑(保端点), connector 段轻平滑; 逐段复核喷嘴贴墙误差,
超差自动降窗. 只改 q, 时间轴交给 50_smooth_time.py.

用法:
  python3 scripts/54_smooth_zigzag.py --plan <zigzag> --out <new> \
      --window 9 --accept-pos-mm 4.0 --accept-ax-deg 3.0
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


def segments(kind, label):
    idx = np.where(kind == label)[0]
    segs = []
    if not len(idx):
        return segs
    cur = [idx[0]]
    for i in idx[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            segs.append(np.array(cur))
            cur = [i]
    segs.append(np.array(cur))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=9)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--accept-pos-mm", type=float, default=4.0)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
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
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = float(np.deg2rad(a.accept_ax_deg))
    a_t = np.array([1.0, 0.0, 0.0])
    # IK 限位(与规划同口径): 腰 roll/pitch 收 ±rp, 其余留 0.10 安全余量
    safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    wrp = np.deg2rad(float(meta.get("waist_rp_deg", 25.0)))
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp)
        hi[k] = min(hi[k], wrp)
    elbow_ref = np.array([-0.2, -0.8, -0.3])
    NS._BRANCH_MODE = "jump"

    def reproject(qc, idx):
        """对越界点用平滑值做种子重解 IK, 保限位 + 贴墙; 其余点不动."""
        viol = np.where((qc < lo - 1e-6).any(1) | (qc > hi + 1e-6).any(1))[0]
        if not len(viol):
            return qc, 0
        qout = qc.copy()
        qprev = qc[max(0, viol[0] - 1)].copy()
        nfix = 0
        for vi in viol:
            p = np.array([wall_x - dw, wall_u[idx[vi]] - by, wall_h[idx[vi]]])
            seed = np.clip(qc[vi], lo, hi)
            try:
                fs, _, _ = NS.full_pose_seed(qprev, pz, p, lo, hi)
            except Exception:
                fs = seed
            qr, e1, e2, er, info, _ = NS.solve_point(
                p, a_t, [qprev, seed, fs], pz, seed, qprev, lo, hi,
                first=False, branch_jump_w=8.0,
                w_roll=0.0, w_post=0.0, w_smooth=0.3)
            qr, e1, e2, er, info = NS.refine_nullspace(
                qr, pz, p, a_t, seed, qprev, lo, hi,
                w_roll=0.05, w_post=0.3, w_smooth=0.8, w_elbow=0.3,
                elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
                elbow_wmax=1.0, elbow_tol=np.deg2rad(20.0),
                pos_guard=acc_p, ax_guard=acc_a)
            qout[vi] = qr
            qprev = qr
            nfix += 1
        return qout, nfix

    def evaluate(qc, idx):
        pn, an, _, _, _, _, _ = NS.fk_nozzle_jac(qc, np.full(len(qc), pz))
        tgt = np.column_stack([np.full(len(qc), wall_x - dw),
                               wall_u[idx] - by, wall_h[idx]])
        pe = np.linalg.norm(pn - tgt, axis=1)
        ax = np.arccos(np.clip(an @ a_t, -1, 1))
        return pe, ax

    qn = q.copy()
    stroke_segs = segments(kind, "stroke")
    conn_segs = segments(kind, "connector")
    d2_before = 0.0
    d2_after = 0.0
    max_pe = 0.0
    max_ax = 0.0
    for si, idx in enumerate(stroke_segs):
        qs = q[idx]
        d2_before = max(d2_before, np.abs(np.diff(qs, n=2, axis=0)).max())
        win = a.window if a.window % 2 == 1 else a.window + 1
        accepted = None
        while win >= 3:
            if win > len(qs):
                win -= 2
                continue
            if win <= a.order:
                break
            qc = savgol_filter(qs, win, a.order, axis=0, mode="interp")
            qc[0] = qs[0]
            qc[-1] = qs[-1]
            pe, ax = evaluate(qc, idx)
            lim_ok = bool((qc >= lo - 1e-3).all() and (qc <= hi + 1e-3).all())
            if pe.max() <= acc_p and ax.max() <= acc_a and lim_ok:
                accepted = (qc, pe, ax, win)
                break
            win -= 2
        if accepted is None:
            print(f"[54] 行{si+1} 无可行窗口, 保留原样")
            pe, ax = evaluate(qs, idx)
            max_pe = max(max_pe, pe.max())
            max_ax = max(max_ax, ax.max())
            continue
        qc, pe, ax, win = accepted
        qc = np.clip(qc, lo, hi)
        qn[idx] = qc
        d2_after = max(d2_after, np.abs(np.diff(qc, n=2, axis=0)).max())
        max_pe = max(max_pe, pe.max())
        max_ax = max(max_ax, ax.max())
        print(f"[54] 行{si+1} {len(idx)}点 window={win} "
              f"pos {pe.max()*1000:.2f}mm axis {np.degrees(ax.max()):.2f}deg")
    # connector 轻平滑(不改首末, 保与横行衔接)
    for idx in conn_segs:
        if len(idx) >= 5:
            w = min(5, len(idx) if len(idx) % 2 == 1 else len(idx) - 1)
            if w >= 3:
                qc = savgol_filter(q[idx], w, 2, axis=0, mode="interp")
                qc[0] = q[idx[0]]
                qc[-1] = q[idx[-1]]
                qn[idx] = qc
    d["q"] = qn
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(qn, np.full(len(qn), pz))
    d["nozzle_xyz"] = pn
    d["rob_xyz"] = pn
    d["wrist_xyz"] = pw
    d["nozzle_axis"] = an
    d["hand_down_vec"] = R @ NS.E_Y
    pe_all = np.linalg.norm(
        pn - np.column_stack([np.full(len(qn), wall_x - dw),
                              wall_u - by, wall_h]), axis=1)
    ax_all = np.arccos(np.clip(an @ a_t, -1, 1))
    d["pos_err"] = pe_all
    d["axis_err"] = ax_all
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    meta = dict(meta)
    meta["zigzag_geometry_smooth"] = {
        "window": a.window, "order": a.order,
        "n_rows": len(stroke_segs), "n_connectors": len(conn_segs),
        "d2_before": float(d2_before), "d2_after": float(d2_after),
        "stroke_pos_max_mm": float(max_pe * 1000),
        "stroke_axis_max_deg": float(np.degrees(max_ax)),
    }
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[54] {len(stroke_segs)}行 振荡d2 {d2_before:.4f}->{d2_after:.4f} "
          f"stroke pos max {max_pe*1000:.2f}mm axis max {np.degrees(max_ax):.2f}deg")
    print("[54] out", out)


if __name__ == "__main__":
    main()
