# -*- coding: utf-8 -*-
"""Rebuild v2: IK each straight row independently (source-seeded), joint-space
min-jerk turns / approach / retract. Avoids IK branch flips at row starts."""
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
SRC_WINDOWS = [(385, 802), (922, 1336), (1380, 1853), (1965, 2376),
               (2412, 2888), (2929, 3385), (3423, 3881)]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tool", default="airbrush",
                    choices=["airbrush", "oldgun", "urdf"])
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

    d = np.genfromtxt(a.src_csv, delimiter=",", names=True)
    q_src = np.column_stack([d[c] for c in COLS])
    pz_src = d["stand_height_target_m"]
    pz_rows = [float(np.mean(pz_src[s:e + 1])) for s, e in SRC_WINDOWS]
    z_rows = np.linspace(a.z_top, a.z_bottom, 7)
    x_rows = np.linspace(a.x_first, a.x_last, 7)

    t_row = ((a.t_off - a.t_on) - 6 * a.turn_s) / 7
    u_tab, s_tab = make_row_profile(a.ramp_s / t_row)
    n_spray = int(round((a.t_off - a.t_on) * a.rate)) + 1
    tsp = np.arange(n_spray) / a.rate

    # ---------------- phase schedule on the 50 Hz grid ----------------
    phase = np.full(n_spray, -2, int)     # -2 unassigned, -1 turn, >=0 row
    turn_id = np.full(n_spray, -1, int)
    t_cursor = 0.0
    for i in range(7):
        m = (tsp >= t_cursor - 1e-9) & (tsp < t_cursor + t_row - 1e-9)
        phase[m] = i
        t_cursor += t_row
        if i < 6:
            m = (tsp >= t_cursor - 1e-9) & (tsp < t_cursor + a.turn_s - 1e-9)
            phase[m] = -1
            turn_id[m] = i
            t_cursor += a.turn_s
    # tail sample: last row end
    if phase[-1] == -2:
        phase[-1] = 6
    # fill any tiny gaps with the previous phase
    bad = np.flatnonzero(phase == -2)
    if len(bad):
        prev = np.maximum.accumulate(np.where(phase != -2, np.arange(n_spray), 0))
        phase[bad] = phase[prev[bad]]
        turn_id[bad] = turn_id[prev[bad]]

    # ---------------- IK bounds ----------------
    lo = ik2.LO.copy()
    hi = ik2.HI.copy()
    rp = np.radians(a.waist_rp_deg)
    lo[1:3] = -rp
    hi[1:3] = rp
    lo[0] = max(lo[0], -np.radians(a.waist_yaw_deg))
    hi[0] = min(hi[0], np.radians(a.waist_yaw_deg))
    lo[3:] += 0.01
    hi[3:] -= 0.01
    hi[4] = a.shoulder_roll_hi

    # ---------------- solve rows ----------------
    pos = np.zeros((n_spray, 3))
    pz_t = np.zeros(n_spray)
    q_sp = np.zeros((n_spray, 10))
    row_err = {}
    t0 = time.time()
    for i in range(7):
        idx = np.flatnonzero(phase == i)
        y0, y1 = (a.y_lo, a.y_hi) if i % 2 == 0 else (a.y_hi, a.y_lo)
        t_start = tsp[idx[0]]
        u = (tsp[idx] - t_start) / t_row
        yy = y0 + (y1 - y0) * np.interp(u, u_tab, s_tab)
        pos[idx, 0] = x_rows[i]
        pos[idx, 1] = yy
        pos[idx, 2] = z_rows[i]
        pz_t[idx] = pz_rows[i]
        s_src, e_src = SRC_WINDOWS[i]
        src_idx = np.linspace(s_src, e_src, len(idx)).astype(int)
        seed = q_src[src_idx[0]].copy()
        errs = np.zeros(len(idx))
        for k, fi in enumerate(idx):
            qk, err, ang = ik2.solve(
                pos[fi], pz_t[fi], tool, seed, axis_t=(1, 0, 0),
                roll_ref=(0, 0, 1), q_ref=q_src[src_idx[k]], lo=lo, hi=hi,
                iters=100, w_roll=0.05, w_null=0.0, w_ref=0.0, tol=5e-7)
            q_sp[fi] = qk
            errs[k] = err
            seed = qk
        row_err[i] = float(errs.max())
        dd = np.abs(np.diff(q_sp[idx], axis=0)).max() if len(idx) > 1 else 0
        print(f"[row{i}] n{len(idx)} z {z_rows[i]:.3f} y {yy[0]:+.3f}->{yy[-1]:+.3f} "
              f"err {errs.max()*1000:.3f}mm maxstep {dd:.4f} ({dd*a.rate:.2f} rad/s) "
              f"({time.time()-t0:.0f}s)")

    # ---------------- joint-space turns ----------------
    turn_speed = []
    for i in range(6):
        idx = np.flatnonzero((phase == -1) & (turn_id == i))
        q0 = q_sp[np.flatnonzero(phase == i)[-1]]
        q1 = q_sp[np.flatnonzero(phase == i + 1)[0]]
        n = len(idx)
        u = (np.arange(1, n + 1)) / (n + 1)
        mj = smoothstep(u)[:, None]
        q_sp[idx] = q0[None, :] + (q1 - q0)[None, :] * mj
        pz_t[idx] = pz_rows[i] + (pz_rows[i + 1] - pz_rows[i]) * smoothstep(u)
        # straight-ish turn path for reporting (nozzle leaves the row edge)
        edge = a.y_hi if i % 2 == 0 else a.y_lo
        pos[idx, 0] = x_rows[i] + (x_rows[i + 1] - x_rows[i]) * smoothstep(u)
        pos[idx, 1] = edge + (0.012 if edge == a.y_hi else -0.012) * 0.5 * (1 - np.cos(2 * np.pi * u))
        pos[idx, 2] = z_rows[i] + (z_rows[i + 1] - z_rows[i]) * smoothstep(u)
        dq = np.abs(np.diff(np.vstack([q0[None, :], q_sp[idx], q1[None, :]]), axis=0)).max()
        turn_speed.append(float(dq * a.rate))
        print(f"[turn{i}] n{n} max dq {dq:.4f} rad/step -> {dq*a.rate:.2f} rad/s")

    # ---------------- approach / retract / hold ----------------
    q_fold = np.array([0, 0, 0, 0.35, -0.18, 0, -0.87, 0, 0, 0.0])
    pz_fold = 0.85
    n_ap = int(round(a.t_on * a.rate))
    q_ap = np.zeros((n_ap, 10))
    pz_ap = np.zeros(n_ap)
    for k in range(n_ap):
        u = k / n_ap
        q_ap[k] = q_fold + (q_sp[0] - q_fold) * smoothstep(u)
        pz_ap[k] = pz_fold + (pz_t[0] - pz_fold) * smoothstep(u)
    n_rt = int(round((a.t_retract_end - a.t_off) * a.rate))
    q_rt = np.zeros((n_rt, 10))
    pz_rt = np.zeros(n_rt)
    for k in range(1, n_rt + 1):
        u = k / n_rt
        q_rt[k - 1] = q_sp[-1] + (q_fold - q_sp[-1]) * smoothstep(u)
        pz_rt[k - 1] = pz_t[-1] + (pz_fold - pz_t[-1]) * smoothstep(u)
    n_hd = int(round((a.total - a.t_retract_end) * a.rate))
    q_hd = np.tile(q_fold, (n_hd, 1))
    pz_hd = np.full(n_hd, pz_fold)

    q_all = np.vstack([q_ap, q_sp, q_rt, q_hd])
    pz_all = np.concatenate([pz_ap, pz_t, pz_rt, pz_hd])
    t_all = np.arange(len(q_all)) / a.rate
    if len(q_all) != int(round(a.total * a.rate)) + 1:
        raise SystemExit(f"frames {len(q_all)} != {int(round(a.total*a.rate))+1}")

    q_raw = q_all.copy()
    if a.smooth_window >= 5:
        from scipy.signal import savgol_filter
        qs = savgol_filter(q_sp, a.smooth_window, a.smooth_poly, axis=0, mode="interp")
        q_all = np.vstack([q_ap, qs, q_rt, q_hd])

    # ---------------- write CSV ----------------
    csv_path = os.path.join(a.out_dir, "tiangong3_joint_trajectory_10.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
        for k in range(len(q_all)):
            f.write(f"{t_all[k]:.6f},{pz_all[k]:.6f}," +
                    ",".join(f"{v:.6f}" for v in q_all[k]) + "\n")

    # ---------------- validate ----------------
    P = np.zeros((len(q_all), 3))
    A = np.zeros((len(q_all), 3))
    for k in range(len(q_all)):
        p, ax, _, _, _, _ = ik2.fk_jac(q_all[k], pz_all[k], tool)
        P[k], A[k] = p, ax
    sl = slice(n_ap, n_ap + n_spray)
    ep = np.linalg.norm(P[sl] - pos, axis=1)
    ea = np.degrees(np.arccos(np.clip(A[sl, 0], -1, 1)))
    row_mask = phase >= 0
    dq = np.diff(q_all, axis=0)
    d2 = np.diff(q_all, 2, axis=0)
    vmax = np.abs(dq).max() * a.rate
    amax = np.abs(d2).max() * a.rate ** 2
    jerk = np.abs(np.diff(q_all, 3, axis=0)).max() * a.rate ** 3
    rows_report = []
    for i in range(7):
        m = phase == i
        rows_report.append(dict(
            i=i, z=float(z_rows[i]), y0=float(pos[m, 1].min()),
            y1=float(pos[m, 1].max()), x=float(x_rows[i]),
            pos_err_max_mm=float(ep[m].max() * 1000),
            z_dev_mm=float(np.ptp(P[sl][m, 2]) * 1000),
            x_dev_mm=float(np.ptp(P[sl][m, 0]) * 1000),
            axis_max_deg=float(ea[m].max()), stand_height=float(pz_rows[i])))
    report = dict(
        config=vars(a), tool=tool.tolist(), frames=len(q_all),
        duration_s=float(t_all[-1]), spray_window_s=[a.t_on, a.t_off],
        rows=rows_report,
        path=dict(max_pos_err_mm=float(ep[row_mask].max() * 1000),
                  mean_pos_err_mm=float(ep[row_mask].mean() * 1000),
                  max_axis_deg=float(ea[row_mask].max()),
                  turn_dev_max_mm=float(ep[~row_mask].max() * 1000)),
        joints=dict(vmax_rad_s=float(vmax), amax_rad_s2=float(amax),
                    jerk_max_rad_s3=float(jerk),
                    q_min=q_all.min(0).tolist(), q_max=q_all.max(0).tolist()),
        turn_speed_rad_s=turn_speed,
        row_ik_err_mm={str(k): float(v * 1000) for k, v in row_err.items()},
        start_pose=q_all[0].tolist(), end_pose=q_all[-1].tolist())
    with open(os.path.join(a.out_dir, "validation.json"), "w") as f:
        json.dump(report, f, indent=1)
    np.savez(os.path.join(a.out_dir, "ik_plan_fk.npz"), t=t_all, q=q_all,
             q_raw=q_raw, pz=pz_all, P=P, A=A, target=pos, target_pz=pz_t,
             phase=phase, turn_id=turn_id, spray_slice=np.array([n_ap, n_ap + n_spray]))
    print(f"[out] {csv_path}")
    print(f"[out] max path err {ep.max()*1000:.3f} mm axis {ea.max():.3f} deg "
          f"vmax {vmax:.3f} rad/s amax {amax:.2f} rad/s^2")
    for r in rows_report:
        print(f"  row{r['i']} z {r['z']:.3f} y {r['y0']:+.3f}..{r['y1']:+.3f} "
              f"err {r['pos_err_max_mm']:.2f}mm zdev {r['z_dev_mm']:.2f}mm "
              f"xdev {r['x_dev_mm']:.2f}mm axis {r['axis_max_deg']:.3f}deg")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 2, figsize=(11, 8))
        ax = axs[0, 0]
        ax.plot(P[:, 1], P[:, 2], lw=0.8)
        ax.set_xlabel("y (m)"); ax.set_ylabel("z (m)"); ax.set_title("nozzle path")
        ax.grid(True); ax.axis("equal")
        ax = axs[0, 1]
        ax.plot(t_all, P[:, 0], label="x")
        ax.plot(t_all, P[:, 1], label="y")
        ax.plot(t_all, P[:, 2], label="z")
        ax.set_xlabel("t (s)"); ax.set_title("nozzle xyz"); ax.grid(True); ax.legend()
        ax = axs[1, 0]
        for j, nm in enumerate(["wy", "wr", "wp", "sp", "sr", "sy", "ep", "ey", "wpr", "wrr"]):
            ax.plot(t_all, q_all[:, j], lw=0.8, label=nm)
        ax.set_xlabel("t (s)"); ax.set_title("joints (rad)"); ax.grid(True)
        ax.legend(ncol=2, fontsize=7)
        ax = axs[1, 1]
        ax.plot(t_all[:-1], np.abs(np.diff(q_all, axis=0)).max(1) * a.rate)
        ax.set_xlabel("t (s)"); ax.set_ylabel("max |dq| (rad/s)"); ax.grid(True)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "path_preview.png"), dpi=130)
    except Exception as exc:  # noqa: BLE001
        print("[plot] skipped:", exc)


if __name__ == "__main__":
    main()
