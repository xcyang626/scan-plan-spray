# -*- coding: utf-8 -*-
"""70 = 只读诊断: 1.46 m 行 IK 失败点在"喷枪-墙面角 >=60°"锥内的可解性.

背景: plan_CE_1row_fast_arc05 的 1.46 m 行 u≈0.17-0.23 有 5 点 pos_err
4.3-8.5 mm, 之前用 68/69 做关节插值补丁. 用户 2026-11-23 放宽角度:
不必垂直(θ=90°), 只要枪轴-墙面夹角 θ>=60°(偏离法向<=30°).
本脚本只做数值试解: 对每个失败点, 在 30° 锥内扫 (tilt, 方位), 看是否
存在 <=3.5mm 且枪身象限成立的解, 以及各方向的效果.

不写计划, 不发任何运动/喷涂指令.
"""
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

PLAN = os.path.join(BASE, "station/t3_plans/plan_CE_1row_fast_arc05")
d = np.load(os.path.join(PLAN, "trajectory.npz"), allow_pickle=True)
q_plan = d["q"].astype(float)
u_plan = d["wall_u"].astype(float)
h_plan = d["wall_h"].astype(float)
k = d["kind"].astype(str)
pe_plan = d["pos_err"].astype(float)

WALL_X = float(np.median(d["wall_xyz"].astype(float)[:, 0]))
D_WRIST = 0.29
BASE_X = -0.05
BASE_Y = 0.535
PZ = 0.99
H = 1.46
A_T = np.array([1.0, 0.0, 0.0])        # 垂直: 枪轴 +x(指向墙)
LAT = np.array([-1.0, 0.0, 0.0])       # 旧枪横向轴(腕系)
D_DN = np.array([0.0, -np.cos(np.pi / 4), -np.sin(np.pi / 4)])  # 下半行枪身朝外下

safe = np.minimum(0.03, 0.35 * (NS._RAW_HI - NS._RAW_LO))
safe[1] = safe[2] = 0.0
lo = NS._RAW_LO + safe
hi = NS._RAW_HI - safe
lo[0] = max(lo[0], -np.deg2rad(2.0)); hi[0] = min(hi[0], np.deg2rad(2.0))
for _k in (1, 2):
    lo[_k] = max(lo[_k], -np.deg2rad(0.1)); hi[_k] = min(hi[_k], np.deg2rad(0.1))

ACC_P = 3.5e-3
ACC_A = np.deg2rad(3.0)


def target(u, h):
    return np.array([WALL_X - D_WRIST - BASE_X, u - BASE_Y, h])


def R_quad(axis):
    d = D_DN - float(D_DN @ axis) * axis
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    c = np.zeros((3, 3))
    c[:, 0] = -d                 # LAT = -e_x
    c[:, 2] = -axis              # N_AX=(0,0,-1): R@N_AX = axis
    c[:, 1] = np.cross(c[:, 2], c[:, 0])
    return c


def gun_ok(qq, axis):
    _, an, _, R, _, _, _ = NS.fk_nozzle_jac(qq[None], np.array([PZ]))
    off = R[0] @ NS.O_USE
    ok_y = bool(off[1] <= -0.02)
    ok_z = bool(off[2] <= -0.02)   # h=1.46 在下半区
    ax_err = float(np.arccos(np.clip(an[0] @ axis, -1, 1)))
    return ok_y and ok_z, ax_err


def try_axis(idx, axis):
    u, h = float(u_plan[idx]), float(h_plan[idx])
    p = target(u, h)
    q_seed = np.clip(q_plan[idx], lo, hi)
    q_prev = np.clip(q_plan[idx - 1], lo, hi)
    try:
        fs, _, _ = NS.full_pose_seed(q_prev, PZ, p, lo, hi)
    except Exception:
        fs = q_seed
    try:
        fq, _, _ = NS.full_pose_seed(q_prev, PZ, p, lo, hi, R_ref=R_quad(axis))
    except Exception:
        fq = None
    seeds = [q_prev, fs, q_seed] + ([] if fq is None else [fq])
    q, e1, e2, er, info, _ = NS.solve_point(
        p, axis, seeds, PZ, q_seed, q_prev, lo, hi,
        first=False, branch_jump_w=12.0, w_roll=0.15, w_post=0.0, w_smooth=0.3,
        roll_ax=LAT, roll_tgt=D_DN)
    q, e1, e2, er, info = NS.refine_nullspace(
        q, PZ, p, axis, q_seed, q_prev, lo, hi,
        w_roll=0.30, w_post=0.1, w_smooth=0.8, w_elbow=0.3,
        elbow_ref=np.array([-0.2, -0.8, -0.3]), elbow_delta=0.03,
        elbow_lref=0.40, elbow_wmax=1.0, elbow_tol=np.deg2rad(20),
        pos_guard=ACC_P, ax_guard=ACC_A, roll_ax=LAT, roll_tgt=D_DN)
    gok, axerr = gun_ok(q, axis)
    ok = bool(e1 <= ACC_P + 1e-6 and e2 <= ACC_A + 1e-6)
    span = np.maximum(hi - lo, 1e-9)
    margin = float(np.minimum((q - lo) / span, (hi - q) / span).min())
    dq = float(np.abs(q - q_prev).max())
    return ok, gok, e1 * 1000, np.degrees(axerr), margin, dq


def axis_of(tilt_deg, az_deg):
    t = np.deg2rad(tilt_deg); az = np.deg2rad(az_deg)
    return np.array([np.cos(t), np.sin(t) * np.cos(az), np.sin(t) * np.sin(az)])


fails = np.where((k == "stroke") & (pe_plan > ACC_P + 1e-9))[0]
print(f"[70] 行 1.46m 的 IK 失败点 {len(fails)}: u={np.round(u_plan[fails],3)}")
print("[70] 候选轴: tilt<=30° (theta=枪轴-墙面=90-tilt), 方位 45° 网格")
print(f"{'i':>4s} {'u':>6s} {'tilt':>4s} {'az':>4s} {'ok':>3s} {'gun':>3s} "
      f"{'pos_mm':>7s} {'ax_deg':>6s} {'margin':>6s} {'dq':>6s}")
best = {}
for i in fails:
    print(f"--- i={i} u={u_plan[i]:.3f} 原 pos_err={pe_plan[i]*1000:.2f}mm")
    rows = []
    for tilt in (0, 10, 20, 30):
        azs = (0,) if tilt == 0 else (0, 45, 90, 135, 180, 225, 270, 315)
        for az in azs:
            axis = axis_of(tilt, az)
            ok, gok, pm, axd, mg, dq = try_axis(i, axis)
            rows.append((tilt, az, ok, gok, pm, axd, mg, dq))
            print(f"{i:>4d} {u_plan[i]:>6.3f} {tilt:>4d} {az:>4d} "
                  f"{'Y' if ok else '.':>3s} {'Y' if gok else '.':>3s} "
                  f"{pm:>7.2f} {axd:>6.2f} {mg:>6.3f} {dq:>6.3f}")
    good = [r for r in rows if r[2] and r[3]]
    if good:
        good.sort(key=lambda r: (r[0], r[7]))
        best[i] = good[0]
        print(f"    => 最小可行: tilt={good[0][0]}° az={good[0][1]}° "
              f"(theta={90-good[0][0]}°) pos={good[0][4]:.2f}mm dq={good[0][7]:.3f}")
    else:
        print("    => 30° 锥内无可行解")
print("\n[70] 汇总:")
for i, r in best.items():
    print(f"  i={i} u={u_plan[i]:.3f}: tilt {r[0]}° az {r[1]}° "
          f"pos {r[4]:.2f}mm dq {r[7]:.3f} margin {r[6]:.3f}")
