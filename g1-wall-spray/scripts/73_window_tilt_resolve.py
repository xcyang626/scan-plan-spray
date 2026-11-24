# -*- coding: utf-8 -*-
"""73 = 行内窗口渐变倾角重解(真 IK, 替代 69 的关节插值补丁).

背景: plan_BY 的 1.46 m 行 u 0.17-0.23 连续支在 90° 下有 4-8 mm 落点误差;
单点换支会 dq 0.5-1.3 rad(跳变). 本脚本在问题段周围取一段窗口, 让喷枪轴
倾角按 sin 渐变 0->T->0(角度仍在 >=60° 锥内), 窗口内逐点顺序重解, 两端
锚回原 q, 从而"渐变换支"而不是单点跳变.

输出新计划目录(不改源计划). 只做离线数值, 不发运动/喷涂指令.

用法:
  python3 scripts/73_window_tilt_resolve.py --plan <src> --out <new> \
      --row-h 1.46 --tilt-deg 10 --az-deg 135 --win-lo 0.165 --win-hi 0.295
"""
import argparse
import importlib.util as _su
import json
import os
import shutil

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

LAT = np.array([-1.0, 0.0, 0.0])
D_DN = np.array([0.0, -np.cos(np.pi / 4), -np.sin(np.pi / 4)])
AT = np.array([1.0, 0.0, 0.0])


def axis_of(tilt_deg, az_deg):
    t = np.deg2rad(tilt_deg); az = np.deg2rad(az_deg)
    return np.array([np.cos(t), np.sin(t) * np.cos(az), np.sin(t) * np.sin(az)])


def R_quad(axis):
    d = D_DN - float(D_DN @ axis) * axis
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    c = np.zeros((3, 3))
    c[:, 0] = -d
    c[:, 2] = -axis
    c[:, 1] = np.cross(c[:, 2], c[:, 0])
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--row-h", type=float, default=1.46)
    ap.add_argument("--tilt-deg", type=float, default=10.0,
                    help="窗口中部峰值倾角° (theta=90-tilt 必须>=60)")
    ap.add_argument("--az-deg", type=float, default=135.0)
    ap.add_argument("--win-lo", type=float, default=0.165)
    ap.add_argument("--win-hi", type=float, default=0.295)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--waist-yaw-deg", type=float, default=2.0)
    ap.add_argument("--waist-rp-deg", type=float, default=0.1)
    ap.add_argument("--safe-margin", type=float, default=0.03)
    ap.add_argument("--d-wrist", type=float, default=0.29)
    ap.add_argument("--base-x", type=float, default=-0.05)
    ap.add_argument("--base-y", type=float, default=0.535)
    ap.add_argument("--max-window-dq", type=float, default=0.06,
                    help="窗口内相邻 dq 上限 rad; 超过则拒绝并提示换配置")
    a = ap.parse_args()

    src = os.path.abspath(a.plan); out = os.path.abspath(a.out)
    if src == out:
        raise SystemExit("--out 不能等于 --plan")
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    q0 = d["q"].astype(float)
    u = d["wall_u"].astype(float); h = d["wall_h"].astype(float)
    pz = d["pelvis"].astype(float); kind = d["kind"].astype(str)
    wall_x = float(np.median(d["wall_xyz"].astype(float)[:, 0]))

    safe = np.minimum(a.safe_margin, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe; hi = NS._RAW_HI - safe
    wyaw = np.deg2rad(a.waist_yaw_deg); wrp = np.deg2rad(a.waist_rp_deg)
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp); hi[k] = min(hi[k], wrp)
    acc_p = a.accept_pos_mm * 1e-3

    row = (kind == "stroke") & (np.abs(h - a.row_h) < 5e-4)
    idx = np.where(row & (u >= a.win_lo - 1e-9) & (u <= a.win_hi + 1e-9))[0]
    if len(idx) < 4:
        raise SystemExit(f"窗口点太少: {len(idx)}")
    print(f"[73] 行 h={a.row_h} 窗口 u {u[idx[0]]:.3f}..{u[idx[-1]]:.3f} "
          f"{len(idx)} 点; 峰值倾角 {a.tilt_deg}° az {a.az_deg}°"
          f" -> theta_min {90-a.tilt_deg:.1f}°")

    def solve(i, ax, qp):
        p = np.array([wall_x - a.d_wrist - a.base_x, u[i] - a.base_y, h[i]])
        qs = q0[i]
        try:
            fs, _, _ = NS.full_pose_seed(qp, pz[i], p, lo, hi)
        except Exception:
            fs = qs
        try:
            fq, _, _ = NS.full_pose_seed(qp, pz[i], p, lo, hi, R_ref=R_quad(ax))
        except Exception:
            fq = None
        seeds = [qp, fs, qs] + ([] if fq is None else [fq])
        qq, e1, e2, er, info, _ = NS.solve_point(
            p, ax, seeds, pz[i], qs, qp, lo, hi, first=False,
            branch_jump_w=12.0, w_roll=0.15, w_post=0.0, w_smooth=0.3,
            roll_ax=LAT, roll_tgt=D_DN)
        qq, e1, e2, er, info = NS.refine_nullspace(
            qq, pz[i], p, ax, qs, qp, lo, hi,
            w_roll=0.30, w_post=0.1, w_smooth=0.8, w_elbow=0.3,
            elbow_ref=np.array([-0.2, -0.8, -0.3]), elbow_delta=0.03,
            elbow_lref=0.40, elbow_wmax=1.0, elbow_tol=np.deg2rad(20),
            pos_guard=acc_p + 0.5e-3, ax_guard=np.deg2rad(3.0),
            roll_ax=LAT, roll_tgt=D_DN)
        return qq, float(e1), float(e2)

    q = q0.copy()
    qp = q0[idx[0]].copy()
    q[idx[0]] = qp
    n = len(idx) - 1
    maxdq = 0.0; maxpos = 0.0; fails = 0
    tilts = []
    for j, i in enumerate(idx):
        f = np.sin(np.pi * j / n)
        ax = axis_of(a.tilt_deg * f, a.az_deg) if f > 1e-6 else AT
        if j == 0:
            continue
        qq, e1, e2 = solve(i, ax, qp)
        dq = float(np.abs(qq - qp).max())
        maxdq = max(maxdq, dq); maxpos = max(maxpos, e1)
        if e1 > acc_p + 1e-6:
            fails += 1
        q[i] = qq; qp = qq
        tilts.append(90.0 - a.tilt_deg * f)
    anchor = float(np.abs(q[idx[-1]] - q0[idx[-1]]).max())
    print(f"[73] 窗口内: fails {fails} posmax {maxpos*1000:.2f}mm "
          f"dqmax {maxdq:.4f} rad; 末端锚差 {anchor:.4f} rad; "
          f"theta_min {min(tilts):.1f}°")
    if fails:
        raise SystemExit("[73] 窗口内仍有超差点, 换倾角/方位/窗口再试")
    if maxdq > a.max_window_dq:
        raise SystemExit(f"[73] 窗口内 dqmax {maxdq:.4f} > {a.max_window_dq}; "
                         "换更小倾角/更宽窗口")
    if anchor > a.max_window_dq:
        raise SystemExit(f"[73] 末端锚差 {anchor:.4f} 太大, 窗口尾部不连续")

    # 重算派生量
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q, pz)
    n_wall = np.array([1.0, 0.0, 0.0])
    spray_angle = 90.0 - np.degrees(np.arccos(np.clip(an @ n_wall, -1, 1)))
    d["q"] = q
    d["nozzle_xyz"] = pn; d["rob_xyz"] = pn; d["wrist_xyz"] = pw
    d["nozzle_axis"] = an; d["hand_down_vec"] = R @ NS.E_Y
    d["spray_angle"] = spray_angle
    pe = np.linalg.norm(pn - np.column_stack(
        [np.full(len(q), wall_x - a.d_wrist - a.base_x),
         u - a.base_y, h]), axis=1)
    d["pos_err"] = pe
    d["axis_err"] = np.arccos(np.clip(an @ AT, -1, 1))
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    meta = dict(meta)
    meta["window_tilt"] = {
        "row_h": a.row_h, "u_lo": float(u[idx[0]]), "u_hi": float(u[idx[-1]]),
        "n_points": int(len(idx)), "peak_tilt_deg": a.tilt_deg,
        "az_deg": a.az_deg, "theta_min_deg": float(min(tilts)),
        "pos_max_mm": float(maxpos * 1000), "dq_max": float(maxdq),
        "end_anchor": float(anchor), "method": "sequential_window_sin_tilt",
    }
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print("[73] out", out)


if __name__ == "__main__":
    main()
