# -*- coding: utf-8 -*-
"""Retime 52b arc rows for equal row-center dose + joint-speed cap.

Reads the 52b wide_plan.npz, resamples each row's q path to a new frame count
(CubicSpline over path fraction, so the geometry and cruise speed shape are
kept), rebuilds each semicircular turn at --turn-speed-factor x the slower
adjacent row speed, and iterates until the row-center doses match and every
row stays under --vcap. Writes a 52-style CSV/npz/timing.json (no holds);
71_add_holds + 72b_smooth_apply_arc follow.

The dose metric counts rows AND turns, because the spray stays on through the
semicircles (the extra corner dose is part of the uniformity problem).
"""
import argparse
import json

import numpy as np
from scipy.interpolate import CubicSpline

import ik2

COLS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint",
        "wrist_roll_r_joint"]
TOOL = np.array([-0.075, 0.0, -0.14])
D = 0.43
SIGMA = 0.111 / 2.4477
RATE = 50.0
Y_C, Z_C = -0.25, 1.10


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def wall_axis(y, z, theta):
    K = np.tan(theta) / 0.37
    a = np.array([1.0, K * (y - Y_C), K * (z - Z_C)])
    return a / np.linalg.norm(a)


def footprint(Y, Z, c, a, d):
    ax = float(a[0]); th = np.arccos(np.clip(ax, -1, 1))
    ct, st = np.cos(th), np.sin(th)
    e1 = (a - np.array([ax, 0, 0])) / st if st > 1e-6 else np.array([0.0, 1.0, 0.0])
    e2 = np.array([0.0, -e1[2], e1[1]])
    dy = Y - c[1]; dz = Z - c[2]
    u = dy * e1[1] + dz * e1[2]
    v = dy * e2[1] + dz * e2[2]
    r2 = v * v + (u * ct) ** 2
    return np.exp(-r2 / (2 * SIGMA ** 2)) * ct / (d * d)


def fk_path(q, pz):
    P = np.zeros((len(q), 3)); A = np.zeros((len(q), 3))
    for k in range(len(q)):
        p, a, _, _, _, _ = ik2.fk_jac(q[k], pz[k], TOOL)
        P[k], A[k] = p, a
    return P, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--turn-speed-factor", type=float, default=2.4)
    ap.add_argument("--vcap", type=float, default=0.78)
    ap.add_argument("--target-spray-s", type=float, default=0.0,
                    help="after equal-dose retiming, uniformly scale the spray "
                         "segment to this duration (relative row doses unchanged)")
    ap.add_argument("--theta-deg", type=float, default=18.0)
    ap.add_argument("--tilt-yc", type=float, default=-0.25)
    ap.add_argument("--tilt-zc", type=float, default=1.10)
    a = ap.parse_args()
    global Y_C, Z_C
    Y_C, Z_C = a.tilt_yc, a.tilt_zc
    import os
    os.makedirs(a.out_dir, exist_ok=True)
    z = np.load(a.npz)
    q_all = z["q"]; pz_all = z["pz"]; phase = z["phase"]
    wall = z["wall"]; axis = z["axis"]
    n_ap, n_end = [int(x) for x in z["spray_slice"]]
    q_ap = q_all[:n_ap]; pz_ap = pz_all[:n_ap]
    q_rt = q_all[n_end:]; pz_rt = pz_all[n_end:]
    q_sp = q_all[n_ap:n_end]; pz_sp = pz_all[n_ap:n_end]
    rows_n = int(phase.max()) + 1

    def segments(mask):
        idx = np.flatnonzero(mask)
        cut = np.flatnonzero(np.diff(idx) > 1) + 1
        return [s for s in np.split(idx, cut) if len(s)]

    rows = []
    for i in range(rows_n):
        idx = segments(phase == i)[0]
        rows.append(dict(q=q_sp[idx], pz=float(pz_sp[idx[0]]),
                         wall=wall[idx], n=len(idx),
                         y0=float(wall[idx, 1].min()), y1=float(wall[idx, 1].max()),
                         z=float(np.median(wall[idx, 2]))))
    arcs = []
    for idx in segments(phase == -1):
        arcs.append(dict(q=q_sp[idx], pz=pz_sp[idx], wall=wall[idx],
                         axis=axis[idx], n=len(idx)))
    if len(arcs) != rows_n - 1:
        raise SystemExit(f"arcs {len(arcs)} != rows-1 {rows_n-1}")
    theta = np.radians(a.theta_deg)

    def row_speed(i, m):
        return abs(rows[i]["y1"] - rows[i]["y0"]) / (m[i] / RATE)

    def build(m):
        qs = []; pzs = []; walls = []; axes = []; ph = []
        frames_arc = []
        for i in range(rows_n):
            # Resample along WALL ARCLENGTH (not time): this removes any speed
            # ramp baked into the 52b row samples and makes every row uniform,
            # so row timing alone controls the row speed.
            n = int(round(m[i])) + 1
            wi = rows[i]["wall"]; qi = rows[i]["q"]
            ds = np.linalg.norm(np.diff(wi[:, 1:3], axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(ds)]); L = float(s[-1])
            su = np.linspace(0.0, L, n)
            qs.append(CubicSpline(s, qi, axis=0)(su))
            ys = np.linspace(wi[0, 1], wi[-1, 1], n)
            zz = np.full(n, rows[i]["z"])
            walls.append(np.column_stack([np.ones(n), ys, zz]))
            axes.append(np.array([wall_axis(y, zz[0], theta) for y in ys]))
            pzs.append(np.full(n, rows[i]["pz"]))
            ph.append(np.full(n, i))
            if i < rows_n - 1:
                # Rebuild the arc timing from the NEW row speeds: the arc starts
                # at v0, ramps to turn_factor*min(v0,v1), ends at v1. Resampling
                # the original arc q/geometry on that time base keeps the
                # junction speed-continuous even when an edge row is slowed a lot.
                w = arcs[i]["wall"]; qa = arcs[i]["q"]
                ds = np.linalg.norm(np.diff(w[:, 1:3], axis=0), axis=1)
                s = np.concatenate([[0.0], np.cumsum(ds)]); L = float(s[-1])
                v0 = row_speed(i, m); v1 = row_speed(i + 1, m)
                vp = a.turn_speed_factor * min(v0, v1)
                r = max(0.30 * L, 1e-6)
                vs = np.where(s <= r, v0 + (vp - v0) * smoothstep(s / r),
                              np.where(s >= L - r, v1 + (vp - v1) *
                                       smoothstep((L - s) / r), vp))
                ts = np.concatenate([[0.0], np.cumsum(
                    ds / (0.5 * (vs[1:] + vs[:-1])))])
                na = max(5, int(round(ts[-1] * RATE)) + 1)
                tu = np.linspace(0.0, ts[-1], na)
                qq = CubicSpline(ts, qa, axis=0)(tu)
                ys = CubicSpline(ts, w[:, 1])(tu)
                zz = CubicSpline(ts, w[:, 2])(tu)
                ww = np.column_stack([np.ones(na), ys, zz])
                aa = np.array([wall_axis(y, z, theta) for y, z in zip(ys, zz)])
                ss = np.interp(tu, ts, s)
                u = ss / max(L, 1e-12)
                pp = rows[i]["pz"] + (rows[i + 1]["pz"] - rows[i]["pz"]) * u
                qs.append(qq); pzs.append(pp); walls.append(ww); axes.append(aa)
                ph.append(np.full(na, -1))
                frames_arc.append(na)
        return (np.vstack(qs), np.concatenate(pzs), np.vstack(walls),
                np.vstack(axes), np.concatenate(ph), frames_arc)

    m = np.array([r["n"] - 1 for r in rows], float)

    def row_means(P, A, ph, ny=140, nz=120):
        y0, y1 = -0.85, 0.35
        z0 = min(r["z"] for r in rows) - 0.15
        z1 = max(r["z"] for r in rows) + 0.15
        Y = (y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)[None, :] * np.ones((nz, 1))
        Z = (z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz)[:, None] * np.ones((1, ny))
        yg = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
        zg = z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz
        dose = np.zeros_like(Y)
        for k in range(len(P)):
            if A[k, 0] <= 0.1:
                continue
            d = (1.0 - P[k, 0]) / A[k, 0]
            if d <= 0.05:
                continue
            dose += footprint(Y, Z, P[k] + A[k] * d, A[k], d) / RATE
        mb = (yg >= -0.56) & (yg <= 0.06)
        return np.array([float(dose[int(np.argmin(np.abs(zg - r["z"]))), mb].mean())
                         for r in rows])

    for it in range(a.iters):
        q, pz, w, axp, ph, fa = build(m)
        P, A = fk_path(q, pz)
        means = row_means(P, A, ph)
        ratio = means / means.mean()
        vmax = []
        for i in range(rows_n):
            idx = np.flatnonzero(ph == i)
            seg = q[idx[0]:idx[-1] + 1]
            vmax.append(float(np.abs(np.diff(seg, axis=0)).max() * RATE))
        vmax = np.array(vmax)
        total = (len(q) - 1) / RATE
        print(f"iter {it}: dose {np.round(ratio,3)} max/min {means.max()/means.min():.3f} "
              f"vmax {np.round(vmax,2)} spray {total:.1f}s")
        if np.max(np.abs(ratio - 1)) < 0.015 and np.all(vmax <= a.vcap):
            break
        m_dose = m / ratio ** 0.85
        m_floor = m * np.maximum(1.0, vmax / a.vcap)
        m = np.maximum(m_dose, m_floor)
        m = np.clip(m, 4.0 * RATE, 24.0 * RATE)

    q, pz, w, axp, ph, fa = build(m)
    if a.target_spray_s > 0:
        cur = (len(q) - 1) / RATE
        scale = a.target_spray_s / cur
        print(f"[target] spray {cur:.1f}s -> {a.target_spray_s:.1f}s "
              f"(row-time scale {scale:.3f})")
        m = m * scale
        q, pz, w, axp, ph, fa = build(m)
    q_out = np.vstack([q_ap, q, q_rt])
    pz_out = np.concatenate([pz_ap, pz, pz_rt])
    t_out = np.arange(len(q_out)) / RATE
    csv = os.path.join(a.out_dir, "tiangong3_joint_trajectory_10.csv")
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
        for k in range(len(q_out)):
            f.write(f"{t_out[k]:.6f},{pz_out[k]:.6f}," +
                    ",".join(f"{v:.6f}" for v in q_out[k]) + "\n")
    P, A = fk_path(q_out, pz_out)
    means = row_means(P[n_ap:n_ap + len(q)], A[n_ap:n_ap + len(q)], ph)
    dq = np.diff(q_out, axis=0); d2 = np.diff(q_out, 2, axis=0)
    row_times = [float((ph == i).sum()) / RATE for i in range(rows_n)]
    row_speeds = [abs(rows[i]["y1"] - rows[i]["y0"]) / row_times[i] * 100
                  for i in range(rows_n)]
    spray_s = (len(q) - 1) / RATE
    rep = dict(frames=len(q_out), duration_s=float(t_out[-1]),
               spray_s=float(spray_s),
               spray_window_s=[7.7, 7.7 + spray_s],
               row_times_s=[round(x, 3) for x in row_times],
               row_speeds_cm_s=[round(x, 2) for x in row_speeds],
               row_dose_rel=(means / means.mean()).round(3).tolist(),
               row_dose_max_min=float(means.max() / means.min()),
               frames_per_row=[int((ph == i).sum()) for i in range(rows_n)],
               frames_per_arc=fa,
               arc_times_s=[round(n / RATE, 3) for n in fa],
               turn_speed_factor=a.turn_speed_factor,
               rows_z=[r["z"] for r in rows],
               vmax=float(np.abs(dq).max() * RATE),
               amax=float(np.abs(d2).max() * RATE ** 2),
               row_vmax=[float(np.abs(np.diff(q[np.flatnonzero(ph == i)[0]:
                                                  np.flatnonzero(ph == i)[-1] + 1],
                                         axis=0)).max() * RATE) for i in range(rows_n)])
    json.dump(rep, open(os.path.join(a.out_dir, "timing.json"), "w"), indent=1)
    np.savez(os.path.join(a.out_dir, "wide_plan.npz"), t=t_out, q=q_out, pz=pz_out,
             P=P, A=A, wall=w, axis=axp, phase=ph,
             spray_slice=np.array([n_ap, n_ap + len(q)]))
    print("row times", rep["row_times_s"])
    print("row speeds", rep["row_speeds_cm_s"])
    print("row dose rel", rep["row_dose_rel"], "max/min", rep["row_dose_max_min"])
    print("vmax", rep["vmax"], "amax", rep["amax"], "spray_s", spray_s)
    print("arc frames", fa)
    print("out", csv)


if __name__ == "__main__":
    main()
