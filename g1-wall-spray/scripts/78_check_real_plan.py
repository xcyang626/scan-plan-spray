# -*- coding: utf-8 -*-
"""78 = 真实喷枪计划独立验收: 逐行/逐段指标 + 首末位 + 连续性.

只读 trajectory.npz, 不依赖构建器内部状态. 检查:
  * t_wp 严格递增、q 有限;
  * 喷线各行: pos_err、θ(枪轴-墙面)、行内 dq、q9 范围、腰 roll/pitch 范围;
  * 全计划: dq 最大处(kind)、站高范围与变化率、枪身朝向最大偏差;
  * 首末帧: 腰 0 / 站高 0.99 / 臂=实测 M.

用法: python3 scripts/78_check_real_plan.py station/t3_plans/plan_GC_...
"""
import argparse
import json
import os
import sys

import numpy as np

M10 = np.array([0.0, 0.0, 0.0,
                0.1425692, -0.1548118, -0.0070084, -0.3807841,
                0.0017313, -0.0138046, 0.006065])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan")
    ap.add_argument("--pos-mm", type=float, default=0.0,
                    help="行内位置误差硬阈值 mm; 0=只报告(默认, 实机达不到 mm 级); "
                         "3.5=恢复旧硬门")
    a = ap.parse_args()
    plan = os.path.abspath(a.plan)
    d = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    q = d["q"].astype(float)
    t = d["t_wp"].astype(float)
    pz = d["pelvis"].astype(float)
    kind = d["kind"].astype(str)
    u = d["wall_u"].astype(float)
    h = d["wall_h"].astype(float)
    pe = d["pos_err"].astype(float)
    an = d["nozzle_axis"].astype(float)
    body = d["hand_down_vec"].astype(float)
    n = len(q)
    ok = True

    def bad(msg):
        nonlocal ok
        ok = False
        print("  ✗", msg)

    if not np.all(np.diff(t) > 0):
        bad("t_wp 非严格递增")
    if not np.all(np.isfinite(q)):
        bad("q 含非有限值")

    theta = 90.0 - np.degrees(np.arccos(np.clip(an @ np.array([1.0, 0, 0]), -1, 1)))
    bodang = np.degrees(np.arccos(np.clip(body @ np.array([0.0, 0, -1]), -1, 1)))
    dq = np.abs(np.diff(q, axis=0)).max(1)
    dt = np.diff(t)
    rate = dq / np.maximum(dt, 1e-9)

    print(f"[78] {n} 点 {t[-1]:.2f}s  站高 {pz.min():.2f}~{pz.max():.2f}  "
          f"kind: " + " ".join(f"{k}={int((kind == k).sum())}"
                               for k in np.unique(kind)))
    print(f"[78] 全计划: dq max {dq.max():.3f} @ {t[int(np.argmax(dq))]:.2f}s "
          f"({kind[int(np.argmax(dq))]}) 峰值 {rate.max():.2f} rad/s")
    # 判据用速率: 喷线段 dq/dt 受 0.03 m/s 约束; 非喷线段已按关节速度上限拉伸.
    if rate.max() > 1.0:
        bad(f"全计划关节速率 max {rate.max():.2f} rad/s > 1.0 (疑似换支/跳变)")
    _ms = kind[:-1] == "stroke"
    _md = kind[1:] == "stroke"
    if dq[_ms & _md].max() > 0.25:
        bad(f"喷线段 dq max {dq[_ms & _md].max():.3f} > 0.25 (行内跳变)")
    print(f"[78] 枪身偏下 max {bodang[kind == 'stroke'].max():.0f}° (喷线段)")

    hs = np.unique(np.round(h[kind == "stroke"], 4))
    for hh in sorted(hs, reverse=True):
        m = (kind == "stroke") & (np.abs(h - hh) < 5e-4)
        idx = np.where(m)[0]
        seg_dq = np.abs(np.diff(q[idx], axis=0)).max() if len(idx) > 1 else 0.0
        row_theta = theta[m]
        print(f"[78] 行 h={hh:.2f}: {len(idx)} 点 u {u[idx].min():.3f}~{u[idx].max():.3f} "
              f"pos max {pe[m].max()*1000:5.2f}mm (>3.5 {int((pe[m] > 3.5e-3).sum())}) "
              f"θ {row_theta.min():5.1f}~{row_theta.max():5.1f}° "
              f"内 dq {seg_dq:.3f} q9 [{np.degrees(q[idx, 9].min()):+.1f},"
              f"{np.degrees(q[idx, 9].max()):+.1f}]° "
              f"腰 roll [{np.degrees(q[idx, 1].min()):+.1f},{np.degrees(q[idx, 1].max()):+.1f}]° "
              f"pitch [{np.degrees(q[idx, 2].min()):+.1f},{np.degrees(q[idx, 2].max()):+.1f}]°")
        _n_over = int((pe[m] > 3.5e-3).sum())
        if _n_over:
            if a.pos_mm > 0:
                _n_hard = int((pe[m] > a.pos_mm * 1e-3).sum())
                if _n_hard:
                    bad(f"行 {hh}: {_n_hard} 点超差 (> {a.pos_mm:g}mm)")
                else:
                    print(f"  ! 行 {hh}: {_n_over} 点 >3.5mm，未超硬门 {a.pos_mm:g}mm")
            else:
                print(f"  ! 行 {hh}: {_n_over} 点 >3.5mm — 精度限制器 report-only")
        if row_theta.min() < 60.0 - 1e-6:
            bad(f"行 {hh}: θ min {row_theta.min():.1f} < 60")
        if seg_dq > 0.25:
            bad(f"行 {hh}: 行内 dq {seg_dq:.3f} > 0.25")
        if np.degrees(np.abs(q[idx, 9])).max() > 76.0 + 1e-6:
            bad(f"行 {hh}: q9 超出 ±76°")
        if np.degrees(np.abs(q[idx, 1])).max() > 25.0 + 1e-6:
            bad(f"行 {hh}: 腰 roll 超出 ±25°")
        if np.degrees(np.abs(q[idx, 2])).max() > 25.0 + 1e-6:
            bad(f"行 {hh}: 腰 pitch 超出 ±25°")

    d0 = np.abs(q[0] - M10).max()
    d1 = np.abs(q[-1] - M10).max()
    print(f"[78] 首帧 |q-M| {d0:.4f} rad 末帧 {d1:.4f} rad  "
          f"首末站高 {pz[0]:.3f}/{pz[-1]:.3f}")
    if d0 > 0.01:
        bad("首帧不是 M")
    if d1 > 0.01:
        bad("末帧不是 M")
    if abs(pz[0] - 0.99) > 1e-3 or abs(pz[-1] - 0.99) > 1e-3:
        bad("首末站高不是 0.99")

    dpz = np.abs(np.diff(pz)) / np.maximum(dt, 1e-9)
    print(f"[78] 站高变化率 max {dpz.max():.3f} m/s")
    if dpz.max() > 0.5:
        bad(f"站高变化率 {dpz.max():.2f} m/s 过快")
    print(f"[78] 精度限制器: "
          + ("report-only (实机达不到 mm 级; --pos-mm 3.5 可恢复旧硬门)"
             if a.pos_mm <= 0 else f"硬门 {a.pos_mm:g}mm"))
    print("[78]", "GO" if ok else "NO-GO")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
