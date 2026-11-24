# -*- coding: utf-8 -*-
"""71 = 整行链式重解试验: 在"喷枪-墙面角 >= angle-min"锥内逐点自适应选轴.

与 70 的区别: 70 逐点独立试解(会挑到换支解, dq 大). 本脚本按行内顺序
链式求解, 每个点优先沿用上一点的轴; 只有当前轴解不出来时才在锥内换轴,
且换轴候选按"与上一轴夹角最小"排序 -> 轴路径尽量平滑. 输出整行的
pos/dq/轴变化/角度统计, 供决定是否写回计划.

只读数值试验, 不写计划, 不发运动/喷涂指令.
"""
import argparse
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

LAT = np.array([-1.0, 0.0, 0.0])


def axis_of(tilt_deg, az_deg):
    t = np.deg2rad(tilt_deg); az = np.deg2rad(az_deg)
    return np.array([np.cos(t), np.sin(t) * np.cos(az), np.sin(t) * np.sin(az)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--angle-min-deg", type=float, default=60.0)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    ap.add_argument("--waist-yaw-deg", type=float, default=2.0)
    ap.add_argument("--waist-rp-deg", type=float, default=0.1)
    ap.add_argument("--safe-margin", type=float, default=0.03)
    ap.add_argument("--d-wrist", type=float, default=0.29)
    ap.add_argument("--base-x", type=float, default=-0.05)
    ap.add_argument("--base-y", type=float, default=0.535)
    ap.add_argument("--tilt-step-deg", type=float, default=5.0)
    ap.add_argument("--az-step-deg", type=float, default=45.0)
    a = ap.parse_args()

    plan = os.path.abspath(a.plan)
    d = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    q_plan = d["q"].astype(float)
    u = d["wall_u"].astype(float)
    h = d["wall_h"].astype(float)
    pz = d["pelvis"].astype(float)
    kind = d["kind"].astype(str)
    idx = np.where(kind == "stroke")[0]
    if not len(idx):
        raise SystemExit("计划没有 stroke 点")
    wall_x = float(np.median(d["wall_xyz"].astype(float)[:, 0]))

    safe = np.minimum(a.safe_margin, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    wyaw = np.deg2rad(a.waist_yaw_deg); wrp = np.deg2rad(a.waist_rp_deg)
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp); hi[k] = min(hi[k], wrp)
    acc_p = a.accept_pos_mm * 1e-3; acc_a = np.deg2rad(a.accept_ax_deg)
    tilt_max = 90.0 - a.angle_min_deg

    # 候选轴: 锥内网格 + 主轴(0°)
    cands = [axis_of(0.0, 0.0)]
    tilt = a.tilt_step_deg
    while tilt <= tilt_max + 1e-9:
        az = 0.0
        while az < 360.0 - 1e-9:
            cands.append(axis_of(tilt, az))
            az += a.az_step_deg
        tilt += a.tilt_step_deg

    def gun_state(qq, pzv, hh, axis):
        _, an, _, R, _, _, _ = NS.fk_nozzle_jac(qq[None], np.array([pzv]))
        off = R[0] @ NS.O_USE
        sh = float(NS.chain_points(np.zeros(10), pzv)[0][3][2])
        ok_y = bool(off[1] <= -0.02)
        if hh >= sh:
            ok_z = bool(off[2] >= 0.02)
        elif hh <= sh - 0.20:
            ok_z = bool(off[2] <= -0.02)
        else:
            ok_z = True
        return ok_y and ok_z, off, float(np.arccos(np.clip(an[0] @ axis, -1, 1)))

    def solve(uu, hh, pzv, q_prev, q_src, axis):
        p = np.array([wall_x - a.d_wrist - a.base_x, uu - a.base_y, hh])
        try:
            fs, _, _ = NS.full_pose_seed(q_prev, pzv, p, lo, hi)
        except Exception:
            fs = q_src
        try:
            fq, _, _ = NS.full_pose_seed(q_prev, pzv, p, lo, hi, R_ref=R_quad(axis, hh, pzv))
        except Exception:
            fq = None
        seeds = [q_prev, fs, q_src] + ([] if fq is None else [fq])
        q, e1, e2, er, info, _ = NS.solve_point(
            p, axis, seeds, pzv, q_src, q_prev, lo, hi,
            first=False, branch_jump_w=12.0, w_roll=0.15, w_post=0.0,
            w_smooth=0.3, roll_ax=LAT, roll_tgt=gun_dir(hh, pzv))
        q, e1, e2, er, info = NS.refine_nullspace(
            q, pzv, p, axis, q_src, q_prev, lo, hi,
            w_roll=0.30, w_post=0.1, w_smooth=0.8, w_elbow=0.3,
            elbow_ref=np.array([-0.2, -0.8, -0.3]), elbow_delta=0.03,
            elbow_lref=0.40, elbow_wmax=1.0, elbow_tol=np.deg2rad(20),
            pos_guard=acc_p, ax_guard=acc_a, roll_ax=LAT,
            roll_tgt=gun_dir(hh, pzv))
        return q, float(e1), float(e2)

    def gun_dir(hh, pzv):
        t = np.deg2rad(45.0)
        d_up = np.array([0.0, -np.cos(t), +np.sin(t)])
        d_dn = np.array([0.0, -np.cos(t), -np.sin(t)])
        d_out = np.array([0.0, -1.0, 0.0])
        sh = float(NS.chain_points(np.zeros(10), pzv)[0][3][2])
        fr = sh - 0.20
        if hh >= sh:
            return d_up
        if hh <= fr:
            return d_dn
        mid = 0.5 * (sh + fr)
        if hh >= mid:
            f = (sh - hh) / max(sh - mid, 1e-9); b, g = d_up, d_out
        else:
            f = (mid - hh) / max(mid - fr, 1e-9); b, g = d_out, d_dn
        v = (1 - f) * b + f * g
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def R_quad(axis, hh, pzv):
        dq = gun_dir(hh, pzv)
        dq = dq - float(dq @ axis) * axis
        n = float(np.linalg.norm(dq))
        dq = dq / n if n > 1e-9 else np.array([0.0, -1.0, 0.0])
        c = np.zeros((3, 3))
        c[:, 0] = -dq
        c[:, 2] = -axis
        c[:, 1] = np.cross(c[:, 2], c[:, 0])
        return c

    # ---- 链式求解 ----
    q_prev = q_plan[idx[0]].copy()
    cur_axis = cands[0]
    rows = []
    axis_hist = []
    for n, i in enumerate(idx):
        if n == 0:
            qq, e1, e2 = solve(u[i], h[i], pz[i], q_prev, q_plan[i], cur_axis)
            ok_cur, off, axerr = gun_state(qq, pz[i], h[i], cur_axis)
            best = (0.0, qq, e1, e2, cur_axis, ok_cur, axerr)
        else:
            order = sorted(range(len(cands)),
                           key=lambda j: (np.degrees(np.arccos(np.clip(
                               cands[j] @ cur_axis, -1, 1))), j))
            tried = []
            best = None
            for j in order:
                ax = cands[j]
                qq, e1, e2 = solve(u[i], h[i], pz[i], q_prev, q_plan[i], ax)
                okg, off, axerr = gun_state(qq, pz[i], h[i], ax)
                now = (e1 <= acc_p + 1e-6 and e2 <= acc_a + 1e-6 and okg)
                tried.append((j, now, e1 * 1000, np.degrees(axerr)))
                if now:
                    best = (np.degrees(np.arccos(np.clip(ax @ cur_axis, -1, 1))),
                            qq, e1, e2, ax, okg, axerr)
                    break
            if best is None:
                # 全都不达标: 取已试候选中位置误差最小的(保持连续)
                t = min(tried, key=lambda t: t[2])
                j = t[0]
                ax = cands[j]
                qq, e1, e2 = solve(u[i], h[i], pz[i], q_prev, q_plan[i], ax)
                okg, off, axerr = gun_state(qq, pz[i], h[i], ax)
                best = (np.degrees(np.arccos(np.clip(ax @ cur_axis, -1, 1))),
                        qq, e1, e2, ax, okg, axerr)
        _, qq, e1, e2, ax, okg, axerr = best
        dq = float(np.abs(qq - q_prev).max())
        rows.append((i, u[i], h[i], e1 * 1000, np.degrees(e2), np.degrees(axerr),
                     float(np.degrees(np.arccos(np.clip(ax @ np.array([1., 0, 0]), -1, 1)))),
                     dq, okg))
        axis_hist.append(ax)
        q_prev = qq; cur_axis = ax
        if (n + 1) % 10 == 0:
            tilt_now = np.degrees(np.arccos(np.clip(ax @ np.array([1.0, 0, 0]), -1, 1)))
            print(f"[71] {n+1}/{len(idx)} u={u[i]:.3f} pos={e1*1000:.2f}mm "
                  f"tilt={tilt_now:.1f}° dq={dq:.3f}", flush=True)

    arr = np.array([[r[3], r[5], r[6], r[7]] for r in rows])
    pos, axe, tilt, dqs = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    print("\n[71] 行汇总")
    print(f"  点数 {len(rows)}  pos_err max {pos.max():.2f} mm  "
          f">3.5mm {(pos > a.accept_pos_mm + 1e-6).sum()}  "
          f"axis_err max {axe.max():.2f}°")
    print(f"  枪轴-墙面角: {90 - tilt.max():.1f}° ~ {90 - tilt.min():.1f}° "
          f"(要求 >= {a.angle_min_deg}°)")
    print(f"  轴相邻变化 max {np.abs(np.diff(tilt)).max():.1f}°  "
          f"dq max {dqs.max():.3f} rad  p95 {np.percentile(dqs, 95):.3f}")
    print(f"  枪身象限违例 {sum(1 for r in rows if not r[8])}/{len(rows)}")
    bad = [r for r in rows if r[3] > a.accept_pos_mm + 1e-6]
    if bad:
        print("  超差段: ", ", ".join(f"u={r[1]:.3f}:{r[3]:.2f}mm" for r in bad))
    print("\n[71] 每 5 点采样:")
    for r in rows[::5]:
        print(f"  u={r[1]:.3f} pos={r[3]:.2f}mm axis={r[4]:.2f}° "
              f"θ={90-r[6]:.1f}° dq={r[7]:.3f} gun={'Y' if r[8] else '.'}")


if __name__ == "__main__":
    main()
