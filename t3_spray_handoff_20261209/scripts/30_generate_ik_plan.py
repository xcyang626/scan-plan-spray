# -*- coding: utf-8 -*-
"""Rebuild the colleague base-1.0 m spray trajectory as a clean, straight,
IK-solved joint trajectory (same envelope / timing / stand heights).

Outputs:
  out/<name>/tiangong3_joint_trajectory_10.csv   (50 Hz, 4501 rows)
  out/<name>/validation.json
  out/<name>/path_preview.png
  out/ik_plan_fk.npz                             (target vs achieved, for checks)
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

# row windows of the source 7-row trajectory (frame indices at 50 Hz)
SRC_WINDOWS = [(385, 802), (922, 1336), (1380, 1853), (1965, 2376),
               (2412, 2888), (2929, 3385), (3423, 3881)]


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def minjerk(x):
    return smoothstep(x)


def make_row_profile(ramp_frac, n=20001):
    """Rest-to-rest displacement profile with a constant-speed middle.
    v(u) = smoothstep ramp up/down; s(u) = normalized integral."""
    u = np.linspace(0.0, 1.0, n)
    v = np.ones_like(u)
    m = u < ramp_frac
    v[m] = smoothstep(u[m] / ramp_frac)
    m = u > 1 - ramp_frac
    v[m] = smoothstep((1 - u[m]) / ramp_frac)
    s = np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) * 0.5 * np.diff(u))])
    s /= s[-1]
    return u, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tool", default="airbrush",
                    choices=["airbrush", "oldgun", "urdf"])
    ap.add_argument("--rows", type=int, default=7)
    ap.add_argument("--z-top", type=float, default=1.385)
    ap.add_argument("--z-bottom", type=float, default=0.970)
    ap.add_argument("--y-lo", type=float, default=-0.490)
    ap.add_argument("--y-hi", type=float, default=-0.140)
    ap.add_argument("--x-first", type=float, default=0.590)
    ap.add_argument("--x-last", type=float, default=0.615)
    ap.add_argument("--waist-rp-deg", type=float, default=10.0)
    ap.add_argument("--waist-yaw-deg", type=float, default=60.0)
    ap.add_argument("--shoulder-roll-hi", type=float, default=0.25)
    ap.add_argument("--turn-s", type=float, default=1.0)
    ap.add_argument("--ramp-s", type=float, default=0.5)
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--t-on", type=float, default=7.7)
    ap.add_argument("--t-off", type=float, default=77.7)
    ap.add_argument("--t-retract-end", type=float, default=85.0)
    ap.add_argument("--total", type=float, default=90.0)
    ap.add_argument("--smooth-window", type=int, default=7)
    ap.add_argument("--smooth-poly", type=int, default=3)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    tools = {"airbrush": np.array([0.0, -0.075, -0.1162]),
             "oldgun": np.array([-0.075, 0.0, -0.1162]),
             "urdf": np.array(T3.NOZZLE_OFFSET, float)}
    tool = tools[a.tool]

    # ---------------- source posture references ----------------
    d = np.genfromtxt(a.src_csv, delimiter=",", names=True)
    q_src = np.column_stack([d[c] for c in COLS])
    pz_src = d["stand_height_target_m"]
    pz_per_row = [float(np.mean(pz_src[s:e + 1])) for s, e in SRC_WINDOWS]
    if a.rows != len(SRC_WINDOWS):
        raise SystemExit("this rebuild is written for the 7-row source")
    z_rows = np.linspace(a.z_top, a.z_bottom, a.rows)
    x_rows = np.linspace(a.x_first, a.x_last, a.rows)

    # ---------------- schedule ----------------
    t_row = ((a.t_off - a.t_on) - (a.rows - 1) * a.turn_s) / a.rows
    if t_row <= 2 * a.ramp_s:
        raise SystemExit("row time too short for ramp")
    u_tab, s_tab = make_row_profile(a.ramp_s / t_row)
    n_spray = int(round((a.t_off - a.t_on) * a.rate)) + 1
    tsp = np.arange(n_spray) / a.rate          # 0 .. 70
    pos = np.zeros((n_spray, 3))
    pz_t = np.zeros(n_spray)
    row_id = np.full(n_spray, -1, int)
    t_cursor = 0.0
    for i in range(a.rows):
        m = (tsp >= t_cursor - 1e-9) & (tsp < t_cursor + t_row - 1e-9)
        u = (tsp[m] - t_cursor) / t_row
        y0, y1 = (a.y_lo, a.y_hi) if i % 2 == 0 else (a.y_hi, a.y_lo)
        pos[m, 0] = x_rows[i]
        pos[m, 1] = y0 + (y1 - y0) * np.interp(u, u_tab, s_tab)
        pos[m, 2] = z_rows[i]
        pz_t[m] = pz_per_row[i]
        row_id[m] = i
        t_cursor += t_row
        if i < a.rows - 1:
            m = (tsp >= t_cursor - 1e-9) & (tsp < t_cursor + a.turn_s - 1e-9)
            u = (tsp[m] - t_cursor) / a.turn_s
            edge = a.y_hi if i % 2 == 0 else a.y_lo
            out = 1.0 if edge == a.y_hi else -1.0
            pos[m, 0] = x_rows[i] + (x_rows[i + 1] - x_rows[i]) * minjerk(u)
            # smooth bump with zero velocity at both ends (no corner jerk)
            pos[m, 1] = edge + out * 0.012 * 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
            pos[m, 2] = z_rows[i] + (z_rows[i + 1] - z_rows[i]) * minjerk(u)
            pz_t[m] = pz_per_row[i] + (pz_per_row[i + 1] - pz_per_row[i]) * minjerk(u)
            row_id[m] = -1
            t_cursor += a.turn_s
    # the final sample lands exactly on the last row end
    y_end = a.y_hi if (a.rows - 1) % 2 == 0 else a.y_lo
    if row_id[-1] < 0:
        pos[-1] = [x_rows[-1], y_end, z_rows[-1]]
        pz_t[-1] = pz_per_row[-1]
        row_id[-1] = a.rows - 1
    # any uncovered frames (rounding) -> previous sample
    miss = row_id < 0
    if np.any(miss & (tsp > 0)):
        # fill by nearest previous sample
        idx = np.maximum.accumulate(np.where(~miss, np.arange(n_spray), 0))
        pos[miss] = pos[idx[miss]]
        pz_t[miss] = pz_t[idx[miss]]
        row_id[miss] = row_id[idx[miss]]

    # ---------------- IK bounds ----------------
    lo = ik2.LO.copy()
    hi = ik2.HI.copy()
    rp = np.radians(a.waist_rp_deg)
    lo[1:3] = -rp
    hi[1:3] = rp
    lo[0] = max(lo[0], -np.radians(a.waist_yaw_deg))
    hi[0] = min(hi[0], np.radians(a.waist_yaw_deg))
    hi[4] = min(hi[4], a.shoulder_roll_hi)
    # keep a small margin on the remaining arm joints
    lo[3:] += 0.01
    hi[3:] -= 0.01
    hi[4] = a.shoulder_roll_hi

    # ---------------- IK along the spray path ----------------
    q = np.zeros((n_spray, 10))
    errs = np.zeros(n_spray)
    angs = np.zeros(n_spray)
    seed = q_src[SRC_WINDOWS[0][0]].copy()
    t0 = time.time()
    for k in range(n_spray):
        tgt = pos[k]
        qk, e, ae = ik2.solve(tgt, pz_t[k], tool, seed, axis_t=(1, 0, 0),
                              roll_ref=(0, 0, 1), q_ref=seed, lo=lo, hi=hi,
                              iters=120, w_roll=0.05, w_null=0.0, tol=5e-7)
        if e > 2e-4:
            # retry from the deployed posture of this row
            i = row_id[k]
            s2 = q_src[SRC_WINDOWS[i][0] if i >= 0 else SRC_WINDOWS[0][0]].copy()
            qk2, e2, ae2 = ik2.solve(tgt, pz_t[k], tool, s2, axis_t=(1, 0, 0),
                                     roll_ref=(0, 0, 1), q_ref=s2, lo=lo, hi=hi,
                                     iters=400, w_roll=0.02, w_null=0.0, tol=5e-7)
            if e2 < e:
                qk, e, ae = qk2, e2, ae2
        q[k] = qk
        errs[k] = e
        angs[k] = ae
        seed = qk
        if k % 500 == 0:
            print(f"[ik] {k:4d}/{n_spray} err {e*1000:6.2f}mm ang {ae:5.2f}deg "
                  f"({time.time()-t0:.0f}s)")
    print(f"[ik] done {n_spray} frames, max err {errs.max()*1000:.2f} mm, "
          f"max axis {angs.max():.3f} deg, {time.time()-t0:.0f}s")

    # ---------------- approach / retract / hold ----------------
    q_fold = np.array([0, 0, 0, 0.35, -0.18, 0, -0.87, 0, 0, 0.0])
    pz_fold = 0.85
    n_ap = int(round(a.t_on * a.rate))          # frames 0..384
    q_ap = np.zeros((n_ap, 10))
    pz_ap = np.zeros(n_ap)
    for k in range(n_ap):
        u = k / n_ap
        q_ap[k] = q_fold + (q[0] - q_fold) * minjerk(u)
        pz_ap[k] = pz_fold + (pz_t[0] - pz_fold) * minjerk(u)
    n_rt = int(round((a.t_retract_end - a.t_off) * a.rate))   # 365 intervals
    q_rt = np.zeros((n_rt, 10))
    pz_rt = np.zeros(n_rt)
    for k in range(1, n_rt + 1):
        u = k / n_rt
        q_rt[k - 1] = q[-1] + (q_fold - q[-1]) * minjerk(u)
        pz_rt[k - 1] = pz_t[-1] + (pz_fold - pz_t[-1]) * minjerk(u)
    n_hold = int(round((a.total - a.t_retract_end) * a.rate))
    q_hd = np.tile(q_fold, (n_hold, 1))
    pz_hd = np.full(n_hold, pz_fold)

    q_all = np.vstack([q_ap, q, q_rt, q_hd])
    pz_all = np.concatenate([pz_ap, pz_t, pz_rt, pz_hd])
    t_all = np.arange(len(q_all)) / a.rate
    if len(q_all) != int(round(a.total * a.rate)) + 1:
        raise SystemExit(f"frame count {len(q_all)} != {int(round(a.total*a.rate))+1}")

    # ---------------- light smoothing ----------------
    if a.smooth_window >= 5:
        from scipy.signal import savgol_filter
        q_sm = savgol_filter(q_all, a.smooth_window, a.smooth_poly, axis=0,
                             mode="interp")
        # do not let the smoothing move the folded holds
        q_sm[:n_ap] = q_ap
        q_sm[n_ap + n_spray:] = q_all[n_ap + n_spray:]
        q_all = q_sm

    # ---------------- write CSV ----------------
    csv_path = os.path.join(a.out_dir, "tiangong3_joint_trajectory_10.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
        for k in range(len(q_all)):
            vals = [f"{t_all[k]:.6f}", f"{pz_all[k]:.6f}"] + \
                   [f"{v:.6f}" for v in q_all[k]]
            f.write(",".join(vals) + "\n")

    # ---------------- validate ----------------
    P = np.zeros((len(q_all), 3))
    A = np.zeros((len(q_all), 3))
    for k in range(len(q_all)):
        p, ax, lat, _, _, _ = ik2.fk_jac(q_all[k], pz_all[k], tool)
        P[k] = p
        A[k] = ax
    sl = slice(n_ap, n_ap + n_spray)
    ep = np.linalg.norm(P[sl] - pos, axis=1)
    ea = np.degrees(np.arccos(np.clip(np.sum(A[sl] * np.array([1, 0, 0]), 1), -1, 1)))
    dq = np.diff(q_all, axis=0)
    d2 = np.diff(q_all, 2, axis=0)
    dt = 1.0 / a.rate
    vmax = np.abs(dq).max() / dt
    amax = np.abs(d2).max() / dt ** 2
    jerk = np.abs(np.diff(q_all, 3, axis=0)).max() / dt ** 3
    rows_report = []
    for i in range(a.rows):
        m = row_id == i
        s = slice(n_ap + int(np.argmax(m)), n_ap + len(m) - int(np.argmax(m[::-1])))
        rr = dict(i=i, z=float(z_rows[i]), y0=float(pos[m, 1].min()),
                  y1=float(pos[m, 1].max()), x=float(x_rows[i]),
                  pos_err_max_mm=float(ep[m].max() * 1000),
                  z_dev_mm=float(np.ptp(P[sl][m, 2]) * 1000),
                  x_dev_mm=float(np.ptp(P[sl][m, 0]) * 1000),
                  axis_max_deg=float(ea[m].max()),
                  stand_height=float(pz_per_row[i]))
        rows_report.append(rr)
    report = dict(
        config=vars(a), tool=tool.tolist(),
        frames=len(q_all), duration_s=float(t_all[-1]),
        spray_window_s=[a.t_on, a.t_off],
        ik=dict(max_pos_err_mm=float(errs.max() * 1000),
                max_axis_err_deg=float(angs.max()),
                frames_over_0p2mm=int(np.sum(errs > 2e-4))),
        path=dict(max_pos_err_mm=float(ep.max() * 1000),
                  mean_pos_err_mm=float(ep.mean() * 1000),
                  max_axis_deg=float(ea.max())),
        joints=dict(vmax_rad_s=float(vmax), amax_rad_s2=float(amax),
                    jerk_max_rad_s3=float(jerk),
                    q_min=q_all.min(0).tolist(), q_max=q_all.max(0).tolist()),
        rows=rows_report,
        start_pose=q_all[0].tolist(), end_pose=q_all[-1].tolist(),
    )
    with open(os.path.join(a.out_dir, "validation.json"), "w") as f:
        json.dump(report, f, indent=1)
    np.savez(os.path.join(a.out_dir, "ik_plan_fk.npz"),
             t=t_all, q=q_all, pz=pz_all, P=P, A=A, target=pos,
             target_pz=pz_t, row_id=row_id, spray_slice=np.array([n_ap, n_ap + n_spray]))
    print(f"[out] {csv_path}")
    print(f"[out] max path err {ep.max()*1000:.3f} mm, axis {ea.max():.3f} deg, "
          f"vmax {vmax:.3f} rad/s, amax {amax:.2f} rad/s^2")
    for r in rows_report:
        print(f"  row{r['i']} z {r['z']:.3f} y {r['y0']:+.3f}..{r['y1']:+.3f} "
              f"err {r['pos_err_max_mm']:.2f}mm zdev {r['z_dev_mm']:.2f}mm "
              f"xdev {r['x_dev_mm']:.2f}mm axis {r['axis_max_deg']:.3f}deg")

    # ---------------- plot ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 2, figsize=(11, 8))
        ax = axs[0, 0]
        ax.plot(P[:, 1], P[:, 2], lw=0.8, label="rebuilt")
        ax.set_xlabel("y (m)"); ax.set_ylabel("z (m)"); ax.set_title("nozzle path")
        ax.grid(True); ax.axis("equal"); ax.legend()
        ax = axs[0, 1]
        ax.plot(t_all, P[:, 0], label="x")
        ax.plot(t_all, P[:, 1], label="y")
        ax.plot(t_all, P[:, 2], label="z")
        ax.set_xlabel("t (s)"); ax.set_title("nozzle xyz"); ax.grid(True); ax.legend()
        ax = axs[1, 0]
        for j, nm in enumerate(["wy", "wr", "wp", "sp", "sr", "sy", "ep", "ey", "wpr", "wrr"]):
            ax.plot(t_all, q_all[:, j], lw=0.8, label=nm)
        ax.set_xlabel("t (s)"); ax.set_title("joints (rad)"); ax.grid(True); ax.legend(ncol=2, fontsize=7)
        ax = axs[1, 1]
        ax.plot(t_all[:-1], np.abs(np.diff(q_all, axis=0)).max(1) * a.rate)
        ax.set_xlabel("t (s)"); ax.set_ylabel("max |dq| (rad/s)"); ax.grid(True)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "path_preview.png"), dpi=130)
    except Exception as exc:  # noqa: BLE001
        print("[plot] skipped:", exc)


if __name__ == "__main__":
    main()
