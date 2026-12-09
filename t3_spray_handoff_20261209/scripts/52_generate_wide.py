# -*- coding: utf-8 -*-
"""Wide base100 plan: 0.90 x 0.80 m wall panel, oblique spray (alpha >= 60 deg).

Wall target (x=1.0) rows at z 1.44 -> 0.76, y -0.62 -> 0.12 (9 rows, 0.085 m).
Spray axis tilts outward from the panel centre (y_c=-0.25, z_c=1.10) by up to
30 deg from the wall normal (60 deg to the wall plane), so the gun stays more
central and the footprint at the wall is elongated outward.
"""
import argparse
import json
import os
import time

import numpy as np

import tiangong3_kinematics as T3
import ik2

COLS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint",
        "wrist_roll_r_joint"]
TOOL = np.array([-0.075, 0.0, -0.14])
D = 0.43
Y_C, Z_C = -0.25, 1.10


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def make_row_profile(ramp_frac, n=20001):
    u = np.linspace(0.0, 1.0, n)
    v = np.ones_like(u)
    m = u < ramp_frac
    v[m] = smoothstep(u[m] / ramp_frac)
    m = u > 1 - ramp_frac
    v[m] = smoothstep((1 - u[m]) / ramp_frac)
    s = np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) * 0.5 * np.diff(u))])
    s /= s[-1]
    return u, s


def wall_axis(y, z, theta_max):
    # 线性倾斜场: a = normalize(1, K(y-yc), K(z-zc)). 方向不再在面板中心翻转,
    # 避免 row4 中心腕 roll 的 C1 尖点(8.6 rad/s^2 加速度尖峰).
    K = np.tan(theta_max) / 0.37
    a = np.array([1.0, K * (y - Y_C), K * (z - Z_C)])
    a /= np.linalg.norm(a)
    th = float(np.arctan(np.hypot(a[1], a[2])))
    return a, th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rows", type=int, default=9)
    ap.add_argument("--z-top", type=float, default=1.44)
    ap.add_argument("--z-bottom", type=float, default=0.76)
    ap.add_argument("--y-lo", type=float, default=-0.62)
    ap.add_argument("--y-hi", type=float, default=0.12)
    ap.add_argument("--theta-deg", type=float, default=30.0)
    ap.add_argument("--standoff", type=float, default=0.43)
    ap.add_argument("--waist-rp-deg", type=float, default=10.0)
    ap.add_argument("--waist-yaw-deg", type=float, default=60.0)
    ap.add_argument("--shoulder-roll-hi", type=float, default=0.30)
    ap.add_argument("--spray-s", type=float, default=112.0)
    ap.add_argument("--turn-s", type=float, default=1.0)
    ap.add_argument("--ramp-s", type=float, default=0.5)
    ap.add_argument("--t-on", type=float, default=7.7)
    ap.add_argument("--t-retract", type=float, default=7.3)
    ap.add_argument("--t-hold", type=float, default=5.0)
    ap.add_argument("--rate", type=float, default=50.0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    theta_max = np.radians(a.theta_deg)

    z_rows = np.linspace(a.z_top, a.z_bottom, a.rows)
    pz_rows = np.clip(0.848 - (a.z_top - z_rows) / (a.z_top - a.z_bottom) * (0.848 - 0.695),
                      0.695, 0.85)
    t_row = (a.spray_s - (a.rows - 1) * a.turn_s) / a.rows
    u_tab, s_tab = make_row_profile(a.ramp_s / t_row)
    n_spray = int(round(a.spray_s * a.rate)) + 1
    tsp = np.arange(n_spray) / a.rate

    lo = ik2.LO.copy(); hi = ik2.HI.copy()
    rp = np.radians(a.waist_rp_deg)
    lo[1:3] = -rp; hi[1:3] = rp
    lo[0] = max(lo[0], -np.radians(a.waist_yaw_deg))
    hi[0] = min(hi[0], np.radians(a.waist_yaw_deg))
    lo[3:] += 0.01; hi[3:] -= 0.01
    hi[4] = a.shoulder_roll_hi

    q_sp = np.zeros((n_spray, 10))
    pz_sp = np.zeros(n_spray)
    wall = np.zeros((n_spray, 3))
    axis = np.zeros((n_spray, 3))
    phase = np.full(n_spray, -2, int)
    t_cursor = 0.0
    t0 = time.time()
    for i in range(a.rows):
        m = (tsp >= t_cursor - 1e-9) & (tsp < t_cursor + t_row - 1e-9)
        u = (tsp[m] - t_cursor) / t_row
        y0, y1 = (a.y_lo, a.y_hi) if i % 2 == 0 else (a.y_hi, a.y_lo)
        yy = y0 + (y1 - y0) * np.interp(u, u_tab, s_tab)
        z = z_rows[i]
        for k, fi in enumerate(np.flatnonzero(m)):
            ax, th = wall_axis(yy[k], z, theta_max)
            axis[fi] = ax
            wall[fi] = [1.0, yy[k], z]
            phase[fi] = i
        pz_sp[m] = pz_rows[i]
        t_cursor += t_row
        if i < a.rows - 1:
            m = (tsp >= t_cursor - 1e-9) & (tsp < t_cursor + a.turn_s - 1e-9)
            u = (tsp[m] - t_cursor) / a.turn_s
            edge = a.y_hi if i % 2 == 0 else a.y_lo
            out = 1.0 if edge == a.y_hi else -1.0
            yy = edge + out * 0.012 * 0.5 * (1 - np.cos(2 * np.pi * u))
            zz = z_rows[i] + (z_rows[i + 1] - z_rows[i]) * smoothstep(u)
            for k, fi in enumerate(np.flatnonzero(m)):
                ax, th = wall_axis(yy[k], zz[k], theta_max)
                axis[fi] = ax
                wall[fi] = [1.0, yy[k], zz[k]]
            pz_sp[m] = pz_rows[i] + (pz_rows[i + 1] - pz_rows[i]) * smoothstep(u)
            phase[m] = -1
            t_cursor += a.turn_s
    # last frame = last row end
    if phase[-1] == -2:
        phase[-1] = a.rows - 1
        y_end = a.y_hi if (a.rows - 1) % 2 == 0 else a.y_lo
        ax, th = wall_axis(y_end, z_rows[-1], theta_max)
        axis[-1] = ax; wall[-1] = [1.0, y_end, z_rows[-1]]; pz_sp[-1] = pz_rows[-1]
    miss = phase == -2
    if np.any(miss):
        idx = np.maximum.accumulate(np.where(~miss, np.arange(n_spray), 0))
        wall[miss] = wall[idx[miss]]; axis[miss] = axis[idx[miss]]
        pz_sp[miss] = pz_sp[idx[miss]]; phase[miss] = phase[idx[miss]]

    # IK
    seed = np.array([0, 0, 0, -1.5, 0.1, 0, -0.3, 0, 0.3, 0.0])
    errs = np.zeros(n_spray); angs = np.zeros(n_spray)
    for k in range(n_spray):
        p = wall[k] - axis[k] * a.standoff
        q, e, ae = ik2.solve(p, pz_sp[k], TOOL, seed, axis_t=axis[k],
                             roll_ref=(0, 0, 1), q_ref=seed, lo=lo, hi=hi,
                             iters=120, w_roll=0.03, w_null=0.0, tol=5e-7)
        q_sp[k] = q; errs[k] = e; angs[k] = ae; seed = q
        if k % 500 == 0:
            print(f"[ik] {k}/{n_spray} err {e*1000:.2f}mm ({time.time()-t0:.0f}s)")
    print(f"[ik] max err {errs.max()*1000:.2f}mm axis {angs.max():.2f}deg")

    # approach / retract / hold
    q_fold = np.array([0, 0, 0, 0.35, -0.18, 0, -0.87, 0, 0, 0.0])
    pz_fold = 0.85
    n_ap = int(round(a.t_on * a.rate))
    q_ap = np.zeros((n_ap, 10)); pz_ap = np.zeros(n_ap)
    for k in range(n_ap):
        u = k / n_ap
        q_ap[k] = q_fold + (q_sp[0] - q_fold) * smoothstep(u)
        pz_ap[k] = pz_fold + (pz_sp[0] - pz_fold) * smoothstep(u)
    n_rt = int(round(a.t_retract * a.rate))
    q_rt = np.zeros((n_rt, 10)); pz_rt = np.zeros(n_rt)
    for k in range(1, n_rt + 1):
        u = k / n_rt
        q_rt[k - 1] = q_sp[-1] + (q_fold - q_sp[-1]) * smoothstep(u)
        pz_rt[k - 1] = pz_sp[-1] + (pz_fold - pz_sp[-1]) * smoothstep(u)
    n_hd = int(round(a.t_hold * a.rate))
    q_hd = np.tile(q_fold, (n_hd, 1)); pz_hd = np.full(n_hd, pz_fold)
    q_all = np.vstack([q_ap, q_sp, q_rt, q_hd])
    pz_all = np.concatenate([pz_ap, pz_sp, pz_rt, pz_hd])
    t_all = np.arange(len(q_all)) / a.rate
    total = a.t_on + a.spray_s + a.t_retract + a.t_hold
    if abs(t_all[-1] - total) > 1e-6:
        raise SystemExit(f"duration {t_all[-1]} != {total}")

    # smooth the spray segment
    from scipy.signal import savgol_filter
    qs = savgol_filter(q_sp, 7, 3, axis=0, mode="interp")
    q_all = np.vstack([q_ap, qs, q_rt, q_hd])

    csv = os.path.join(a.out_dir, "tiangong3_joint_trajectory_10.csv")
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
        for k in range(len(q_all)):
            f.write(f"{t_all[k]:.6f},{pz_all[k]:.6f}," +
                    ",".join(f"{v:.6f}" for v in q_all[k]) + "\n")

    # validate
    P = np.zeros((len(q_all), 3)); A = np.zeros((len(q_all), 3))
    for k in range(len(q_all)):
        p, ax, _, _, _, _ = ik2.fk_jac(q_all[k], pz_all[k], TOOL)
        P[k], A[k] = p, ax
    sl = slice(n_ap, n_ap + n_spray)
    ep = np.linalg.norm(P[sl] - (wall - axis * a.standoff), axis=1)
    ea = np.degrees(np.arccos(np.clip(np.sum(A[sl] * axis, 1), -1, 1)))
    row_mask = phase >= 0
    dq = np.diff(q_all, axis=0); d2 = np.diff(q_all, 2, axis=0)
    vmax = float(np.abs(dq).max() * a.rate)
    amax = float(np.abs(d2).max() * a.rate ** 2)
    rows = []
    for i in range(a.rows):
        m = phase == i
        rows.append(dict(i=i, z=float(z_rows[i]), y0=float(wall[m, 1].min()),
                         y1=float(wall[m, 1].max()), pz=float(pz_rows[i]),
                         pos_err_max_mm=float(ep[m].max() * 1000),
                         axis_max_deg=float(ea[m].max()),
                         frames=int(m.sum())))
    rep = dict(frames=len(q_all), duration_s=float(t_all[-1]),
               spray_window_s=[a.t_on, a.t_on + a.spray_s],
               rows=rows, path=dict(max_pos_err_mm=float(ep[row_mask].max() * 1000),
                                    max_axis_deg=float(ea[row_mask].max()),
                                    turn_dev_max_mm=float(ep[~row_mask].max() * 1000)),
               joints=dict(vmax_rad_s=vmax, amax_rad_s2=amax,
                           q_min=q_all.min(0).tolist(), q_max=q_all.max(0).tolist()),
               config=vars(a))
    json.dump(rep, open(os.path.join(a.out_dir, "validation.json"), "w"), indent=1)
    np.savez(os.path.join(a.out_dir, "wide_plan.npz"), t=t_all, q=q_all, pz=pz_all,
             P=P, A=A, wall=wall, axis=axis, phase=phase,
             spray_slice=np.array([n_ap, n_ap + n_spray]))
    print(f"[out] {csv}")
    print(f"[out] max row err {ep[row_mask].max()*1000:.2f}mm axis {ea[row_mask].max():.2f}deg "
          f"turn dev {ep[~row_mask].max()*1000:.1f}mm vmax {vmax:.3f} rad/s amax {amax:.2f} rad/s^2")
    for r in rows:
        print(f"  row{r['i']} z {r['z']:.3f} y {r['y0']:+.3f}..{r['y1']:+.3f} "
              f"pz {r['pz']:.3f} err {r['pos_err_max_mm']:.2f}mm axis {r['axis_max_deg']:.2f}deg")


if __name__ == "__main__":
    main()
