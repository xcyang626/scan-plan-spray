# -*- coding: utf-8 -*-
"""之字形几何平滑(clip 感知) —— 逐行 savgol + 限位裁剪, 只核 stroke 贴墙.

54 的窗口选择因顶限位关节 savgol 越界而整窗拒收; 本版改为 **先裁剪到限位再核贴墙**,
取"裁剪后贴墙仍达标"的最大窗, 最大化平滑. 顶限位关节(腰/腕)裁剪后退化少量贴墙,
在实机 5mm 容差内可接受. connector 轻平滑. 只改 q, 时间轴交给 50_smooth_time.py.

用法:
  python3 scripts/61_smooth_zigzag_clip.py --plan <zigzag> --out <new> \
      --accept-pos-mm 6.0 --accept-ax-deg 3.0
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
            segs.append(np.array(cur)); cur = [i]
    segs.append(np.array(cur))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--accept-pos-mm", type=float, default=6.0)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    ap.add_argument("--waist-yaw-deg", type=float, default=18.0)
    ap.add_argument("--waist-rp-deg", type=float, default=8.0)
    a = ap.parse_args()
    src = os.path.abspath(a.plan); out = os.path.abspath(a.out)
    if src == out:
        raise SystemExit("--out 不能等于 --plan")
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"), encoding="utf8"))
    q = d["q"].astype(float); kind = d["kind"].astype(str)
    wall_u = d["wall_u"].astype(float); wall_h = d["wall_h"].astype(float)
    wall_x = float(np.median(d["wall_xyz"].astype(float)[:, 0]))
    by = float(meta["stations"]["base"]["y"]); dw = float(meta.get("d_wrist", 0.40))
    pz = d["pelvis"].astype(float)
    acc_p = a.accept_pos_mm * 1e-3; acc_a = float(np.deg2rad(a.accept_ax_deg))
    a_t = np.array([1.0, 0.0, 0.0])
    safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO)); safe[1] = safe[2] = 0
    lo = NS._RAW_LO + safe; hi = NS._RAW_HI - safe
    wrp = np.deg2rad(a.waist_rp_deg)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp); hi[k] = min(hi[k], wrp)
    wyaw = np.deg2rad(a.waist_yaw_deg)
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)

    def evaluate(qc, idx):
        pn, an, _, _, _, _, _ = NS.fk_nozzle_jac(qc, pz[idx])
        tgt = np.column_stack([np.full(len(qc), wall_x - dw),
                               wall_u[idx] - by, wall_h[idx]])
        pe = np.linalg.norm(pn - tgt, axis=1)
        ax = np.arccos(np.clip(an @ a_t, -1, 1))
        return pe, ax

    qn = q.copy()
    d2_before = np.abs(np.diff(q, n=2, axis=0)).max()
    max_pe = 0.0; max_ax = 0.0
    for si, idx in enumerate(segments(kind, "stroke")):
        qs = q[idx]
        accepted = None
        for win in (11, 9, 7, 5):
            if win > len(qs) or win <= 3:
                continue
            qc = savgol_filter(qs, win, 3, axis=0, mode="interp")
            qc[0] = qs[0]; qc[-1] = qs[-1]
            qc = np.clip(qc, lo, hi)
            pe, ax = evaluate(qc, idx)
            if pe.max() <= acc_p and ax.max() <= acc_a:
                accepted = (qc, pe, ax, win); break
        if accepted is None:
            # 全窗超差: 用最轻窗5+裁剪, 仍记录
            if len(qs) >= 5:
                qc = savgol_filter(qs, 5, 2, axis=0, mode="interp")
                qc[0] = qs[0]; qc[-1] = qs[-1]; qc = np.clip(qc, lo, hi)
                pe, ax = evaluate(qc, idx)
                accepted = (qc, pe, ax, 5)
            else:
                pe, ax = evaluate(qs, idx)
                print(f"[61] 行{si+1} 太短保留原样 pos {pe.max()*1000:.2f}mm")
                max_pe = max(max_pe, pe.max()); max_ax = max(max_ax, ax.max())
                continue
        qc, pe, ax, win = accepted
        qn[idx] = qc
        max_pe = max(max_pe, pe.max()); max_ax = max(max_ax, ax.max())
        print(f"[61] 行{si+1} {len(idx)}点 win{win} pos {pe.max()*1000:.2f}mm "
              f"axis {np.degrees(ax.max()):.2f}deg")
    for idx in segments(kind, "connector"):
        if len(idx) >= 5:
            w = min(5, len(idx) if len(idx) % 2 == 1 else len(idx) - 1)
            if w >= 3:
                qc = savgol_filter(q[idx], w, 2, axis=0, mode="interp")
                qc[0] = q[idx[0]]; qc[-1] = q[idx[-1]]
                qn[idx] = np.clip(qc, lo, hi)
    d["q"] = qn
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(qn, pz)
    d["nozzle_xyz"] = pn; d["rob_xyz"] = pn; d["wrist_xyz"] = pw
    d["nozzle_axis"] = an; d["hand_down_vec"] = R @ NS.E_Y
    pe_all = np.linalg.norm(pn - np.column_stack(
        [np.full(len(qn), wall_x - dw), wall_u - by, wall_h]), axis=1)
    ax_all = np.arccos(np.clip(an @ a_t, -1, 1))
    d["pos_err"] = pe_all; d["axis_err"] = ax_all
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    d2_after = np.abs(np.diff(qn, n=2, axis=0)).max()
    meta = dict(meta)
    meta["zigzag_clip_smooth"] = {"d2_before": float(d2_before),
                                  "d2_after": float(d2_after),
                                  "stroke_pos_max_mm": float(max_pe * 1000),
                                  "stroke_axis_max_deg": float(np.degrees(max_ax))}
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[61] d2 {d2_before:.4f}->{d2_after:.4f} stroke pos max {max_pe*1000:.2f}mm "
          f"axis {np.degrees(max_ax):.2f}deg")
    print("[61] out", out)


if __name__ == "__main__":
    main()