# -*- coding: utf-8 -*-
"""68 = 只读诊断: 复算 1.46 m 行 u 0.17–0.23 的 5 个 IK 失败点.

用途: 一道实喷在动作 t≈22.1 s(wall u≈0.225)出现腕 roll 快速修正/抖动.
源计划这 5 点 pos_err 4.3–8.5 mm, 且 i=93(u=0.230)的 q 与 i=94(u=0.235)
之间 wr_roll 突跳 -0.043 rad(相邻正常步约 -0.007), PCHIP 到 50 Hz 后
加速度尖峰 -3.7 rad/s². 本脚本用同一 24b 求解器 + 更近的种子复算,
判断"同约束下是否存在 ≤3.5 mm 的一致解".

只做数值计算, 不发任何运动/喷涂指令.
"""
import importlib.util as _su
import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, fname):
    sp = _su.spec_from_file_location(
        name, os.path.join(BASE, "scripts", fname))
    mod = _su.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


NS = _load("ns24", "24b_nozzle_nullspace_og.py")
NS.O_USE = np.array([-0.0750, 0.0, -0.0722 - 0.044])
NS.O_N = NS.O_USE.copy()
NS.N_AX = np.array([0.0, 0.0, -1.0])

PLAN = os.path.join(BASE, "station/t3_plans/plan_CE_1row_fast_arc05")
d = np.load(os.path.join(PLAN, "trajectory.npz"), allow_pickle=True)
q_plan = d["q"].astype(float)
u_plan = d["wall_u"].astype(float)
k = d["kind"].astype(str)

WALL_X = float(np.median(d["wall_xyz"].astype(float)[:, 0]))
D_WRIST = 0.29
BASE_X = -0.05          # 同事族站位: 0.70 - 0.29 - (-0.05) = 0.46 m
BASE_Y = 0.535
PZ = 0.99
H = 1.46
A_T = np.array([1.0, 0.0, 0.0])
LAT = np.array([-1.0, 0.0, 0.0])
SH = 1.33886
D_UP = np.array([0.0, -np.cos(np.pi / 4), np.sin(np.pi / 4)])
WAIST_YAW_DEG = float(os.environ.get("WAIST_YAW_DEG", "2.0"))

# 与 57i 相同: safe_margin=0.03, 腰 yaw ±2°, rp ±0.1°
safe = np.minimum(0.03, 0.35 * (NS._RAW_HI - NS._RAW_LO))
safe[1] = safe[2] = 0.0
lo = NS._RAW_LO + safe
hi = NS._RAW_HI - safe
lo[0] = max(lo[0], -np.deg2rad(WAIST_YAW_DEG))
hi[0] = min(hi[0], np.deg2rad(WAIST_YAW_DEG))
for _k in (1, 2):
    lo[_k] = max(lo[_k], -np.deg2rad(0.1))
    hi[_k] = min(hi[_k], np.deg2rad(0.1))

_jlat = int(np.argmax(np.abs(LAT)))
_slat = float(np.sign(LAT[_jlat]))
_at_n = A_T / np.linalg.norm(A_T)
_d = D_UP - float(D_UP @ _at_n) * _at_n
_d = _d / np.linalg.norm(_d)
R_Q = np.zeros((3, 3))
R_Q[:, _jlat] = _slat * _d
R_Q[:, 2] = -_at_n
_kk = ({0, 1, 2} - {_jlat, 2}).pop()
R_Q[:, _kk] = np.cross(R_Q[:, (_kk + 1) % 3], R_Q[:, (_kk + 2) % 3])


def q_at(u):
    i = int(np.argmin(np.abs(u_plan[k == "stroke"] - u)))
    return q_plan[k == "stroke"][i], i


def solve(u, seeds, q_prev):
    p = np.array([WALL_X - D_WRIST - BASE_X, u - BASE_Y, H])
    qs = []
    for sd in seeds:
        try:
            fs, _, _ = NS.full_pose_seed(sd, PZ, p, lo, hi)
        except Exception:
            fs = sd
        try:
            fq, _, _ = NS.full_pose_seed(sd, PZ, p, lo, hi, R_ref=R_Q)
        except Exception:
            fq = sd
        qs.extend([sd, fs, fq])
    best = None
    for sd in qs:
        try:
            q, e1, e2, er, info, _ = NS.solve_point(
                p, A_T, [sd], PZ, sd, q_prev, lo, hi, first=False,
                branch_jump_w=12.0, w_roll=0.15, w_post=0.0, w_smooth=0.3,
                roll_ax=LAT, roll_tgt=D_UP)
            q, e1, e2, er, info = NS.refine_nullspace(
                q, PZ, p, A_T, sd, q_prev, lo, hi,
                w_roll=0.30, w_post=0.1, w_smooth=0.8, w_elbow=0.3,
                elbow_ref=np.array([-0.2, -0.8, -0.3]),
                elbow_delta=0.03, elbow_lref=0.40, elbow_wmax=1.0,
                elbow_tol=np.deg2rad(20.0),
                pos_guard=0.0035, ax_guard=np.deg2rad(3.0),
                roll_ax=LAT, roll_tgt=D_UP)
        except Exception:
            continue
        key = (e1, e2)
        if best is None or key < best[0]:
            best = (key, q.copy())
    return best


US = (0.170, 0.185, 0.220, 0.225, 0.230, 0.235)
_sols = []
_errs = []
for u in US:
    qp, i = q_at(u)
    # 种子: 本点原解 + 前一点 + 后一点(1.46 行正常解)
    qn, _ = q_at(u + 0.005)
    qb, _ = q_at(u - 0.005)
    seeds = [qp, qn, qb]
    best = solve(u, seeds, qp)
    print(f"u={u:.3f} idx={i} pos_err_plan={d['pos_err'][k=='stroke'][i]*1000:.2f}mm")
    if best is None:
        print("  无解")
        continue
    (e1, e2), q = best
    _sols.append(q)
    _errs.append((e1, e2))
    dq_prev = np.abs(q - qb).max()
    dq_next = np.abs(qn - q).max()
    _, _, _, _R, _, _, _ = NS.fk_nozzle_jac(q[None], np.array([PZ]))
    _go = _R[0] @ NS.O_USE
    print(f"  复算 pos={e1*1000:.2f}mm ax={np.degrees(e2):.2f}deg "
          f"dq_prev={dq_prev:.3f} dq_next={dq_next:.3f} "
          f"yaw={np.degrees(q[0]):+.2f}deg wr_roll={q[9]:+.4f} "
          f"(原 {qp[9]:+.4f}) gun_y={_go[1]*1000:+.1f} gun_z={_go[2]*1000:+.1f}mm")

if _sols:
    _p = os.path.join(BASE, "station/t3_plans/row0_ik_patch.npz")
    np.savez(_p, u=np.array(US), q=np.array(_sols),
             pos_err=np.array([e[0] for e in _errs]),
             axis_err=np.array([e[1] for e in _errs]))
    print("saved", _p)
