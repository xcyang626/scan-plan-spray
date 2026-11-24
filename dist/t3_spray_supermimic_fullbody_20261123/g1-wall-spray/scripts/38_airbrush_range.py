# -*- coding: utf-8 -*-
"""扫描 -z 多喷头喷枪在墙面上的可达矩形 (横向 u × 行高 h).

用 24 的 solve_point/refine, 模型: 多喷头出料端 -z, 枪口 (-0.121,0,-0.0722),
轴 -z; 目标 = 喷嘴在墙前 0.40 m, 轴 +x.
输出可行网格与最大全可行矩形.
"""
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _su

_sp = _su.spec_from_file_location(
    "ns24", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "24_nozzle_nullspace.py"))
NS = _su.module_from_spec(_sp)
_sp.loader.exec_module(NS)

NS.O_USE = np.array([-0.1210, 0.0, -0.0722 - 0.044])
NS.O_N = NS.O_USE.copy()
NS.N_AX = np.array([0.0, 0.0, -1.0])
NS.R_HAND_DOWN = NS.hand_down_R()

SRC = "station/t3_plans/plan_20261102_hand_wrist_b5"
tj = np.load(os.path.join(SRC, "trajectory.npz"), allow_pickle=True)
meta = json.load(open(os.path.join(SRC, "trajectory_meta.json"), encoding="utf8"))
q_src = tj["q"].astype(float)
wall = tj["wall_xyz"].astype(float)
wall_u = tj["wall_u"].astype(float)
wall_h = tj["wall_h"].astype(float)
base_y = float(meta.get("stations", {}).get("base", {}).get("y", 0.0))
pz = float(np.median(tj["pelvis"]))
lo, hi = NS.JLO_S, NS.JHI_S
D = 0.50

us = np.round(np.arange(0.05, 0.901, 0.05), 3)
hs = np.round(np.arange(0.90, 1.801, 0.05), 3)
ok = np.zeros((len(us), len(hs)), bool)
err = np.zeros((len(us), len(hs)))
for j, h in enumerate(hs):
    q_prev = None
    for i, u in enumerate(us):
        p = np.array([0.70 - D, u - base_y, h])
        a = np.array([1.0, 0.0, 0.0])
        k = int(np.argmin((wall_u - u) ** 2 + (wall_h - h) ** 2))
        q_seed = q_src[k]
        if q_prev is None:
            q_prev = q_seed
        try:
            q, e1, e2, er, info, good = NS.solve_point(
                p, a, [q_seed, q_prev, q_src[k]], pz, q_seed, q_prev, lo, hi,
                first=False, branch_jump_w=5.0)
            q, e1, e2, er, info = NS.refine_nullspace(
                q, pz, p, a, q_seed, q_prev, lo, hi,
                w_roll=0.0, w_post=0.2, w_smooth=0.2, w_elbow=0.3,
                elbow_ref=np.array([-0.2, -0.8, -0.3]),
                elbow_delta=0.03, elbow_lref=0.40, elbow_wmax=1.0,
                elbow_tol=np.deg2rad(30.0),
                pos_guard=1.5e-3, ax_guard=np.deg2rad(3.0))
            good = (e1 < 1.5e-3 and e2 < np.deg2rad(3.0))
        except Exception:
            good = False
            q = q_prev
            e1 = e2 = 9.0
        ok[i, j] = bool(good)
        err[i, j] = 0.0 if good else 1.0
        q_prev = q
    print(f"h={h:.2f} 可行 {int(ok[:, j].sum())}/{len(us)}", flush=True)

# 最大全可行矩形 (连续 u/h)
best = (0, 0, 0, 0, 0)
for i0 in range(len(us)):
    for i1 in range(i0, len(us)):
        cols = np.all(ok[i0:i1 + 1], axis=0)
        j0 = None
        for j in range(len(hs) + 1):
            if j < len(hs) and cols[j]:
                if j0 is None:
                    j0 = j
            else:
                if j0 is not None:
                    area = (i1 - i0 + 1) * (j - j0)
                    if area > best[0]:
                        best = (area, i0, i1, j0, j - 1)
                    j0 = None
area, i0, i1, j0, j1 = best
print("\n最大全可行矩形:")
print(f"  u {us[i0]:.2f}..{us[i1]:.2f} (宽 {us[i1]-us[i0]:.2f} m), "
      f"h {hs[j0]:.2f}..{hs[j1]:.2f} (高 {hs[j1]-hs[j0]:.2f} m)")
print("  grid ok rate", float(ok.mean()))
np.savez("/tmp/airbrush_range_grid.npz", us=us, hs=hs, ok=ok)
