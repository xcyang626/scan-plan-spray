# -*- coding: utf-8 -*-
"""Wide base100 plan v2: 8 cm rows + semicircular row turns, oblique spray.

Same wall/IK口径 as 52_generate_wide.py (base x=1.0, standoff 0.43,
linear tilt field, 14 cm old gun), with three changes requested 2026-12-09:
  * row spacing 0.08 m (rows follow z_top..z_bottom at that spacing);
  * turns are semicircles of radius spacing/2, tangent to both rows,
    bulging outside the panel (alternating ends);
  * the spray stays on through the turns, and the arc path speed is
    --turn-speed-factor x the adjacent row speed (>= 2 by default), with a
    short smooth speed blend at the junctions instead of stopping.

Rows run at constant speed except for the junction blend. Edge rows are
slowed by --edge-boost so the missing outside neighbour row does not thin
the top/bottom band (8 cm spacing => about 1.17 without boost).

Output matches 52's npz/csv layout (phase: row i, arc = -1) so 71/53 work;
timing.json is written here, and 72b_smooth_apply_arc.py verifies it.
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
RATE = 50.0


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def wall_axis(y, z, theta_max):
    K = np.tan(theta_max) / 0.37
    a = np.array([1.0, K * (y - Y_C), K * (z - Z_C)])
    a /= np.linalg.norm(a)
    return a


def build_geometry(zs, y_lo, y_hi, r, ds=0.001):
    """Rows + outward semicircles; returns wall points and per-sample meta."""
    wall = []
    seg = []          # (kind, index, s0, s1)
    s_cursor = 0.0
    n_rows = len(zs)
    for i, z in enumerate(zs):
        y0, y1 = (y_lo, y_hi) if i % 2 == 0 else (y_hi, y_lo)
        L = abs(y1 - y0)
        n = max(2, int(round(L / ds)) + 1)
        ys = np.linspace(y0, y1, n)
        wall.append(np.column_stack([np.ones(n), ys, np.full(n, z)]))
        seg.append(("row", i, s_cursor, s_cursor + L))
        s_cursor += L
        if i < n_rows - 1:
            edge = y1
            sgn = 1.0 if edge == y_hi else -1.0
            A = np.pi * r
            n = max(2, int(round(A / ds)) + 1)
            phi = np.linspace(0.0, np.pi, n)
            ys = edge + sgn * r * np.sin(phi)
            zz = z - r + r * np.cos(phi)
            wall.append(np.column_stack([np.ones(n), ys, zz]))
            seg.append(("arc", i, s_cursor, s_cursor + A))
            s_cursor += A
    return np.vstack(wall), seg, s_cursor


def build_speed(svals, seg, row_rel, turn_factor):
    """Rows at constant speed; each arc ramps up to the turn speed and back.

    The speed is continuous at the row/arc junctions (arc starts at the row's
    speed and ends at the next row's speed), so the row ends keep their dose
    instead of being thinned by a junction blend. The arc plateau is
    turn_factor x the slower adjacent row.
    """
    v = np.zeros_like(svals)
    for kind, ix, s0, s1 in seg:
        m = (svals >= s0 - 1e-9) & (svals <= s1 + 1e-9)
        if kind == "row":
            v[m] = row_rel[ix]
        else:
            u = (svals[m] - s0) / max(s1 - s0, 1e-12)
            v0 = row_rel[ix]; v1 = row_rel[ix + 1]
            vp = turn_factor * min(v0, v1)
            r = 0.30
            v[m] = np.where(
                u <= r, v0 + (vp - v0) * smoothstep(u / r),
                np.where(u >= 1 - r, v1 + (vp - v1) * smoothstep((1 - u) / r), vp))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--spacing", type=float, default=0.08)
    ap.add_argument("--rows", type=int, default=0,
                    help="0 = derive from z span and spacing")
    ap.add_argument("--z-top", type=float, default=1.56)
    ap.add_argument("--z-bottom", type=float, default=0.60)
    ap.add_argument("--y-lo", type=float, default=-0.58)
    ap.add_argument("--y-hi", type=float, default=0.08)
    ap.add_argument("--theta-deg", type=float, default=18.0)
    ap.add_argument("--standoff", type=float, default=0.43)
    ap.add_argument("--waist-rp-deg", type=float, default=10.0)
    ap.add_argument("--waist-yaw-deg", type=float, default=60.0)
    ap.add_argument("--shoulder-roll-hi", type=float, default=0.30)
    ap.add_argument("--pz-top", type=float, default=0.848,
                    help="stand height at the top row (0.99 = standing start)")
    ap.add_argument("--pz-bottom", type=float, default=0.695)
    ap.add_argument("--fold-stand", type=float, default=0.85,
                    help="start/end folded pose stand height")
    ap.add_argument("--tilt-yc", type=float, default=-0.25)
    ap.add_argument("--tilt-zc", type=float, default=1.10)
    ap.add_argument("--spray-s", type=float, default=150.0)
    ap.add_argument("--turn-speed-factor", type=float, default=2.4,
                    help="arc path speed / adjacent slower row speed")
    ap.add_argument("--edge-boost", type=float, default=1.17,
                    help="first/last row time multiplier (dose edge compensation)")
    ap.add_argument("--ramp", type=float, default=0.0,
                    help="ignored; kept for CLI compatibility")
    ap.add_argument("--spray-ramp", type=float, default=0.05,
                    help="accelerate from rest over this path length at spray "
                         "start/end (m); avoids a one-frame velocity step")
    ap.add_argument("--t-on", type=float, default=7.7)
    ap.add_argument("--t-retract", type=float, default=7.3)
    ap.add_argument("--t-hold", type=float, default=5.0)
    ap.add_argument("--rate", type=float, default=RATE)
    a = ap.parse_args()
    global Y_C, Z_C
    Y_C, Z_C = a.tilt_yc, a.tilt_zc
    os.makedirs(a.out_dir, exist_ok=True)
    if a.rows:
        rows = a.rows
        zs = np.linspace(a.z_top, a.z_bottom, rows)
    else:
        span = a.z_top - a.z_bottom
        rows = int(round(span / a.spacing)) + 1
        zs = np.linspace(a.z_top, a.z_bottom, rows)
    spacing = float(zs[0] - zs[1])
    r = spacing / 2.0
    print(f"[cfg] rows {rows} z {zs[0]:.3f}..{zs[-1]:.3f} spacing {spacing:.3f} "
          f"r {r:.3f} y {a.y_lo:+.3f}..{a.y_hi:+.3f}")

    wall_s, seg, s_total = build_geometry(zs, a.y_lo, a.y_hi, r)
    # exact per-sample arclength from the geometry (millimetre grid)
    ds = np.linalg.norm(np.diff(wall_s[:, 1:3], axis=0), axis=1)
    s_vals = np.concatenate([[0.0], np.cumsum(ds)])
    s_total = s_vals[-1]

    row_rel = np.ones(rows)
    row_rel[0] = row_rel[-1] = 1.0 / a.edge_boost
    v_rel = build_speed(s_vals, seg, row_rel, a.turn_speed_factor)
    if a.spray_ramp > 0:
        w = a.spray_ramp
        env = np.minimum(smoothstep(s_vals / w),
                         smoothstep((s_total - s_vals) / w))
        v_rel = v_rel * np.maximum(env, 0.05)
    integ = float(np.sum(np.diff(s_vals) / (0.5 * (v_rel[1:] + v_rel[:-1]))))
    k = integ / a.spray_s                     # m/s per unit relative speed
    print(f"[time] path {s_total:.3f} m, relative integral {integ:.2f}, scale {k:.5f} m/s")
    t_at_s = np.concatenate([[0.0], np.cumsum(np.diff(s_vals) /
                                              (0.5 * (v_rel[1:] + v_rel[:-1])))]) / k
    n_sp = int(round(a.spray_s * a.rate)) + 1
    t_sp = np.arange(n_sp) / a.rate
    idx = np.searchsorted(t_at_s, t_sp, side="right") - 1
    idx = np.clip(idx, 0, len(s_vals) - 2)
    frac = (t_sp - t_at_s[idx]) / np.maximum(t_at_s[idx + 1] - t_at_s[idx], 1e-12)
    frac = np.clip(frac, 0.0, 1.0)

    def interp_col(col):
        return wall_s[idx, col] * (1 - frac) + wall_s[idx + 1, col] * frac

    y_sp = interp_col(1); z_sp = interp_col(2)
    wall = np.column_stack([np.ones(n_sp), y_sp, z_sp])
    axis = np.zeros((n_sp, 3))
    phase = np.full(n_sp, -2, int)
    pz_sp = np.zeros(n_sp)
    theta = np.radians(a.theta_deg)
    # row phase and stand height from the row index nearest in z
    # (arc samples take phase -1 and interpolate pz between the two rows)
    for kk in range(n_sp):
        z = z_sp[kk]
        axis[kk] = wall_axis(y_sp[kk], z, theta)
        i = int(np.clip(np.argmin(np.abs(zs - z)), 0, rows - 1))
        # arc detection: inside a turn, z lies between two rows and the
        # nearest-row test alone would mislabel; use segment id instead.
        phase[kk] = i
    # assign phases from the time samples' arclength position
    s_samples = np.interp(t_sp, t_at_s, s_vals)
    for kk, ss in enumerate(s_samples):
        for kind, ix, s0, s1 in seg:
            if s0 - 1e-9 <= ss <= s1 + 1e-9:
                if kind == "row":
                    phase[kk] = ix
                else:
                    phase[kk] = -1
                break
    pz_rows = np.clip(a.pz_top - (a.z_top - zs) / (a.z_top - a.z_bottom) *
                      (a.pz_top - a.pz_bottom), a.pz_bottom, a.pz_top)
    for kk, ss in enumerate(s_samples):
        # pz: row value, or interpolate over the arc's z fraction
        for kind, ix, s0, s1 in seg:
            if s0 - 1e-9 <= ss <= s1 + 1e-9:
                if kind == "row":
                    pz_sp[kk] = pz_rows[ix]
                else:
                    u = (ss - s0) / max(s1 - s0, 1e-12)
                    pz_sp[kk] = pz_rows[ix] + (pz_rows[ix + 1] - pz_rows[ix]) * u
                break
    miss = phase == -2
    if np.any(miss):
        good = np.flatnonzero(~miss)
        phase[miss] = phase[good[0]]

    lo = ik2.LO.copy(); hi = ik2.HI.copy()
    rp = np.radians(a.waist_rp_deg)
    lo[1:3] = -rp; hi[1:3] = rp
    lo[0] = max(lo[0], -np.radians(a.waist_yaw_deg))
    hi[0] = min(hi[0], np.radians(a.waist_yaw_deg))
    lo[3:] += 0.01; hi[3:] -= 0.01
    hi[4] = a.shoulder_roll_hi
    seed = np.array([0, 0, 0, -1.5, 0.1, 0, -0.3, 0, 0.3, 0.0])
    q_sp = np.zeros((n_sp, 10)); errs = np.zeros(n_sp); angs = np.zeros(n_sp)
    t0 = time.time()
    for kk in range(n_sp):
        p = wall[kk] - axis[kk] * a.standoff
        q, e, ae = ik2.solve(p, pz_sp[kk], TOOL, seed, axis_t=axis[kk],
                             roll_ref=(0, 0, 1), q_ref=seed, lo=lo, hi=hi,
                             iters=120, w_roll=0.03, w_null=0.0, tol=5e-7)
        q_sp[kk] = q; errs[kk] = e; angs[kk] = ae; seed = q
        if kk % 500 == 0:
            print(f"[ik] {kk}/{n_sp} err {e*1000:.2f}mm ({time.time()-t0:.0f}s)")
    print(f"[ik] max err {errs.max()*1000:.2f}mm axis {angs.max():.2f}deg")

    # approach / retract / hold (same frame counts as 52 so 71/30 work)
    q_fold = np.array([0, 0, 0, 0.35, -0.18, 0, -0.87, 0, 0, 0.0])
    pz_fold = a.fold_stand
    n_ap = int(round(a.t_on * a.rate))
    q_ap = np.zeros((n_ap, 10)); pz_ap = np.zeros(n_ap)
    for kk in range(n_ap):
        u = kk / n_ap
        q_ap[kk] = q_fold + (q_sp[0] - q_fold) * smoothstep(u)
        pz_ap[kk] = pz_fold + (pz_sp[0] - pz_fold) * smoothstep(u)
    n_rt = int(round(a.t_retract * a.rate))
    q_rt = np.zeros((n_rt, 10)); pz_rt = np.zeros(n_rt)
    for kk in range(1, n_rt + 1):
        u = kk / n_rt
        q_rt[kk - 1] = q_sp[-1] + (q_fold - q_sp[-1]) * smoothstep(u)
        pz_rt[kk - 1] = pz_sp[-1] + (pz_fold - pz_sp[-1]) * smoothstep(u)
    n_hd = int(round(a.t_hold * a.rate))
    q_hd = np.tile(q_fold, (n_hd, 1)); pz_hd = np.full(n_hd, pz_fold)
    q_all = np.vstack([q_ap, q_sp, q_rt, q_hd])
    pz_all = np.concatenate([pz_ap, pz_sp, pz_rt, pz_hd])
    t_all = np.arange(len(q_all)) / a.rate

    csv = os.path.join(a.out_dir, "tiangong3_joint_trajectory_10.csv")
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
        for kk in range(len(q_all)):
            f.write(f"{t_all[kk]:.6f},{pz_all[kk]:.6f}," +
                    ",".join(f"{v:.6f}" for v in q_all[kk]) + "\n")

    P = np.zeros((len(q_all), 3)); A = np.zeros((len(q_all), 3))
    for kk in range(len(q_all)):
        p, ax, _, _, _, _ = ik2.fk_jac(q_all[kk], pz_all[kk], TOOL)
        P[kk], A[kk] = p, ax
    sl = slice(n_ap, n_ap + n_sp)
    ep = np.linalg.norm(P[sl] - (wall - axis * a.standoff), axis=1)
    ea = np.degrees(np.arccos(np.clip(np.sum(A[sl] * axis, 1), -1, 1)))
    dq = np.diff(q_all, axis=0); d2 = np.diff(q_all, 2, axis=0)
    vmax = float(np.abs(dq).max() * a.rate)
    amax = float(np.abs(d2).max() * a.rate ** 2)
    row_times = [float((phase == i).sum()) / a.rate for i in range(rows)]
    arc_times = []
    for kind, ix, s0, s1 in seg:
        if kind == "arc":
            arc_times.append(float(((phase == -1) & (s_samples >= s0) &
                                    (s_samples <= s1)).sum()) / a.rate)
    # per-row path speed (cruise)
    row_speeds = [abs(a.y_hi - a.y_lo) / max(row_times[i], 1e-9) * 100.0
                  for i in range(rows)]
    rep = dict(frames=len(q_all), duration_s=float(t_all[-1]),
               spray_window_s=[a.t_on, a.t_on + a.spray_s],
               spray_s=float((n_sp - 1) / a.rate),
               row_times_s=[round(x, 3) for x in row_times],
               row_speeds_cm_s=[round(x, 2) for x in row_speeds],
               arc_times_s=[round(x, 3) for x in arc_times],
               turn_speed_factor=a.turn_speed_factor,
               rows_z=zs.tolist(), spacing=spacing, arc_radius=r,
               frames_per_row=[int((phase == i).sum()) for i in range(rows)],
               frames_per_arc=[int(((phase == -1) & (s_samples >= s0) &
                                    (s_samples <= s1)).sum())
                               for kind, ix, s0, s1 in seg if kind == "arc"],
               path=dict(max_pos_err_mm=float(ep[phase >= 0].max() * 1000),
                         max_axis_deg=float(ea[phase >= 0].max()),
                         turn_dev_max_mm=float(ep[phase < 0].max() * 1000)),
               joints=dict(vmax_rad_s=vmax, amax_rad_s2=amax,
                           q_min=q_all.min(0).tolist(), q_max=q_all.max(0).tolist()),
               config=vars(a))
    json.dump(rep, open(os.path.join(a.out_dir, "validation.json"), "w"), indent=1)
    json.dump(rep, open(os.path.join(a.out_dir, "timing.json"), "w"), indent=1)
    np.savez(os.path.join(a.out_dir, "wide_plan.npz"), t=t_all, q=q_all, pz=pz_all,
             P=P, A=A, wall=wall, axis=axis, phase=phase,
             s_samples=s_samples, spray_slice=np.array([n_ap, n_ap + n_sp]))
    print(f"[out] {csv}")
    print(f"[out] row err {ep[phase >= 0].max()*1000:.2f}mm axis {ea[phase >= 0].max():.2f}deg "
          f"turn dev {ep[phase < 0].max()*1000:.1f}mm vmax {vmax:.3f} amax {amax:.2f}")
    for i in range(rows):
        m = phase == i
        print(f"  row{i} z {zs[i]:.3f} pz {pz_rows[i]:.3f} t {row_times[i]:.2f}s "
              f"y {wall[m,1].min():+.3f}..{wall[m,1].max():+.3f} "
              f"err {ep[m].max()*1000:.2f}mm")
    print("arc times", [round(x, 3) for x in arc_times])


if __name__ == "__main__":
    main()
