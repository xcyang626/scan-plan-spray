# -*- coding: utf-8 -*-
"""72 = 计划角度/连续性验收(只读).

用法:
  python3 scripts/72_eval_plan_angles.py --plan station/t3_plans/<plan> \
      [--angle-min 60] [--speed-stroke 0.03]

输出:
  * 逐行 pos_err / 喷涂角 theta / 相邻 dq / d2
  * 全程: ik 失败、换支、角度下限裕量、时限
"""
import argparse
import json
import os

import numpy as np

WAIST = ["wy", "wr", "wp"]
ARM = ["sp", "sr", "sy", "ep", "ey", "wpr", "wrr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--angle-min", type=float, default=60.0)
    ap.add_argument("--jump-warn", type=float, default=0.05)
    a = ap.parse_args()
    plan = os.path.abspath(a.plan)
    d = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    meta = {}
    mf = os.path.join(plan, "trajectory_meta.json")
    if os.path.exists(mf):
        meta = json.load(open(mf, encoding="utf8"))
    q = d["q"].astype(float)
    kind = d["kind"].astype(str)
    h = d["wall_h"].astype(float)
    u = d["wall_u"].astype(float)
    pe = d["pos_err"].astype(float) * 1000.0
    sa = d["spray_angle"].astype(float) if "spray_angle" in d else None
    t = d["t_wp"].astype(float)
    dq = np.abs(np.diff(q, axis=0)).max(1)
    m = kind == "stroke"

    print(f"== {os.path.basename(plan)} ==")
    print(f"点数 {len(q)} 时长 {t[-1]:.2f}s  行程 "
          f"u {u.min():.3f}..{u.max():.3f} h {h.min():.2f}..{h.max():.2f}")
    print(f"stroke {int(m.sum())} / connector {int((kind=='connector').sum())} / "
          f"arc {int((kind=='arc').sum())} / start {int((kind=='start').sum())} / "
          f"return {int((kind=='return').sum())}")
    if sa is not None and m.any():
        s = sa[m]
        print(f"喷涂角 theta: {s.min():.2f}..{s.max():.2f}° "
              f"(mean {s.mean():.2f}°, 要求>={a.angle_min:.1f}°, "
              f"裕量 {s.min()-a.angle_min:+.2f}°) | 锥外点数 {(s < a.angle_min-1e-6).sum()}")
    # 逐行
    rows = sorted(set(np.round(h[m], 3)), reverse=True)
    for hv in rows:
        mm = m & (np.abs(h - hv) < 5e-4)
        idx = np.where(mm)[0]
        dqr = np.abs(np.diff(q[idx], axis=0)).max() if len(idx) > 1 else 0.0
        d2 = (np.abs(np.diff(q[idx], n=2, axis=0)).max()
              if len(idx) > 2 else 0.0)
        srow = (sa[mm] if sa is not None else np.full(mm.sum(), 90.0))
        print(f"  h={hv:.2f}: n={mm.sum():3d} pos max {pe[mm].max():6.2f}mm "
              f"(>3.5 {(pe[mm] > 3.5+1e-6).sum():2d}) "
              f"theta {srow.min():5.1f}..{srow.max():5.1f}° "
              f"dq max {dqr:.4f} d2 {d2:.4f}")
    # 全程连续性
    bad = np.where(dq > a.jump_warn)[0]
    print(f"全程 dq max {dq.max():.4f} rad; >{a.jump_warn:.2f} 的段 {len(bad)}")
    if len(bad):
        for i in bad[:8]:
            print(f"   段 {i}->{i+1} {kind[i]}->{kind[i+1]} dq={dq[i]:.4f}")
    print(f"IK 失败(pe>3.5mm) {int((m & (pe > 3.5+1e-6)).sum())} 段 / "
          f"全部点 {int((pe > 3.5+1e-6).sum())}")
    print("范围(rad):")
    for i, nm in enumerate(WAIST + ARM):
        print(f"  {nm:>4s} {q[:, i].min():+.3f}..{q[:, i].max():+.3f}")


if __name__ == "__main__":
    main()
