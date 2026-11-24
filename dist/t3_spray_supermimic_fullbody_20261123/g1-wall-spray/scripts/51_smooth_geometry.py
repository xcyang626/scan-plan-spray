# -*- coding: utf-8 -*-
"""几何平滑 —— 消除 IK 腕部 staircase 振荡(关节速度突变的根源).

问题: 逐点 IK 在腕滚转(wrr)等零空间自由度上小幅振荡(staircase), 即便时间轴
平滑, 关节速度仍随位置剧变 -> 30Hz 执行层速度突变 -> 机器人不稳.

方法: 对喷涂段关节路径 q(u) 做 Savitzky-Golay 平滑(保端点), 再用 FK 复核
喷嘴位置/轴向误差仍在验收内才采纳; 超差则自动降窗口重试. 只改 stroke 段 q,
起步/回位不动; 几何平滑后再交给 50_smooth_time.py 做加速度受限时间参数化.

用法:
  python3 scripts/51_smooth_geometry.py --plan <plan> --out <new> \
      --window 7 --order 3 --accept-pos-mm 3.5 --accept-ax-deg 3.0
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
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
    s = np.where(kind == "stroke")[0]
    qs = q[s].copy()
    n = len(qs)
    target = np.column_stack([np.full(n, wall_x - dw),
                              wall_u[s] - by, wall_h[s]])
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = float(np.deg2rad(a.accept_ax_deg))

    def evaluate(qc):
        pn, an, _, _, _, _, _ = NS.fk_nozzle_jac(qc, np.full(len(qc), pz))
        pe = np.linalg.norm(pn - target, axis=1)
        ax = np.arccos(np.clip(an @ np.array([1.0, 0, 0]), -1, 1))
        return pe, ax

    pe0, ax0 = evaluate(qs)
    print(f"[51] 平滑前: pos max {pe0.max()*1000:.2f}mm "
          f"axis max {np.degrees(ax0.max()):.2f}deg")
    # 二阶差分(振荡指标)
    d2_before = np.abs(np.diff(qs, n=2, axis=0)).max()

    win = a.window
    accepted = None
    while win >= 3:
        if win % 2 == 0:
            win -= 1
        if win <= a.order:
            break
        qc = savgol_filter(qs, win, a.order, axis=0, mode="interp")
        # 保端点(与起步/回位衔接)
        qc[0] = qs[0]
        qc[-1] = qs[-1]
        pe, ax = evaluate(qc)
        d2 = np.abs(np.diff(qc, n=2, axis=0)).max()
        ok = pe.max() <= acc_p and ax.max() <= acc_a
        print(f"[51] window={win}: pos max {pe.max()*1000:.2f}mm "
              f"axis max {np.degrees(ax.max()):.2f}deg "
              f"d2 {d2_before:.4f}->{d2:.4f} {'采纳' if ok else '超差'}")
        if ok:
            accepted = (qc, pe, ax, win)
            break
        win -= 2
    if accepted is None:
        raise SystemExit("[51] 所有窗口都超差, 不做几何平滑(需重解 IK)")
    qc, pe, ax, win = accepted
    q[s] = qc
    d["q"] = q
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q, np.full(len(q), pz))
    d["nozzle_xyz"] = pn
    d["rob_xyz"] = pn
    d["wrist_xyz"] = pw
    d["nozzle_axis"] = an
    d["hand_down_vec"] = R @ NS.E_Y
    # 全量误差
    pe_all = np.linalg.norm(
        pn - np.column_stack([np.full(len(q), wall_x - dw),
                              wall_u - by, wall_h]), axis=1)
    ax_all = np.arccos(np.clip(an @ np.array([1.0, 0, 0]), -1, 1))
    d["pos_err"] = pe_all
    d["axis_err"] = ax_all
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    meta = dict(meta)
    meta["geometry_smooth"] = {
        "method": "savgol_stroke", "window": win, "order": a.order,
        "d2_before": float(d2_before),
        "d2_after": float(np.abs(np.diff(qc, n=2, axis=0)).max()),
        "stroke_pos_max_mm": float(pe.max() * 1000),
        "stroke_axis_max_deg": float(np.degrees(ax.max())),
    }
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[51] 采纳 window={win}; stroke pos max {pe.max()*1000:.2f}mm "
          f"axis max {np.degrees(ax.max()):.2f}deg")
    print("[51] out", out)


if __name__ == "__main__":
    main()
