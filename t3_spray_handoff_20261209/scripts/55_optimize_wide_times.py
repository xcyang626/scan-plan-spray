# -*- coding: utf-8 -*-
"""Re-time the 9 wide rows to flatten row-to-row deposition (oblique model)."""
import argparse
import json
import os

import numpy as np
from scipy.interpolate import CubicSpline

import tiangong3_kinematics as T3
import ik2

COLS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint",
        "wrist_roll_r_joint"]
TOOL = np.array([0.0, -0.075, -0.1162])
SIGMA = 0.111 / 2.4477
D0 = 0.43
WALL_X = 1.0
RATE = 50.0
TURN_FRAMES = 50
TURN_INTERVALS = 51
ROWS = 9


def fk_path(q, pz):
    P = np.zeros((len(q), 3)); A = np.zeros((len(q), 3))
    for k in range(len(q)):
        p, a, _, _, _, _ = ik2.fk_jac(q[k], pz[k], TOOL)
        P[k], A[k] = p, a
    return P, A


def footprint(Y, Z, c, a, d):
    ax = float(a[0]); th = np.arccos(np.clip(ax, -1, 1))
    ct, st = np.cos(th), np.sin(th)
    if st > 1e-6:
        e1 = (a - np.array([ax, 0, 0])) / st
    else:
        e1 = np.array([0.0, 1.0, 0.0])
    e2 = np.array([0.0, -e1[2], e1[1]])
    dy = Y - c[1]; dz = Z - c[2]
    u = dy * e1[1] + dz * e1[2]
    v = dy * e2[1] + dz * e2[2]
    r2 = v * v + (u * ct) ** 2
    return np.exp(-r2 / (2 * SIGMA ** 2)) * ct / (d * d)


def row_means(P, A, phase, row_z, y0=-0.85, y1=0.35, z0=0.55, z1=1.65,
              ny=120, nz=110):
    Y = (y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)[None, :] * np.ones((nz, 1))
    Z = (z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz)[:, None] * np.ones((1, ny))
    yg = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    zg = z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz
    dose = np.zeros_like(Y)
    dt = 1.0 / RATE
    for k in range(len(P)):
        if phase[k] < 0:
            continue
        a = A[k]
        if a[0] <= 0.1:
            continue
        d = (WALL_X - P[k, 0]) / a[0]
        if d <= 0.05:
            continue
        dose += footprint(Y, Z, P[k] + a * d, a, d) * dt
    m = (yg >= -0.62 + 0.06) & (yg <= 0.12 - 0.06)
    out = []
    for z in row_z:
        j = int(np.argmin(np.abs(zg - z)))
        out.append(float(dose[j, m].mean()))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iters", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    z = np.load(a.npz)
    q_all = z["q"]; pz_all = z["pz"]; phase = z["phase"]
    n_ap, n_end = [int(x) for x in z["spray_slice"]]
    n_sp = n_end - n_ap
    q_sp = q_all[n_ap:n_end]; pz_sp = pz_all[n_ap:n_end]
    q_ap = q_all[:n_ap]; pz_ap = pz_all[:n_ap]
    q_rt = q_all[n_end:]; pz_rt = pz_all[n_end:]
    row_z = [1.44 - (1.44 - 0.76) / 8 * i for i in range(ROWS)]
    rows = []
    for i in range(ROWS):
        idx = np.flatnonzero(phase == i)
        rows.append(dict(q=q_sp[idx], pz=float(pz_sp[idx[0]]), n=len(idx)))
    turns = []
    for i in range(ROWS - 1):
        idx = np.flatnonzero(phase == -1)
        # split turns by order
        splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        turns = [q_sp[s] for s in splits]
    m = np.array([r["n"] - 1 for r in rows], float)
    target_sum = (n_sp - 1) - (ROWS - 1) * TURN_INTERVALS
    print("initial intervals", m.astype(int), "sum", m.sum(), "target", target_sum)

    def build(mvec):
        nvec = np.round(mvec).astype(int) + 1
        diff = (n_sp - 1) - (ROWS - 1) * TURN_INTERVALS + ROWS - nvec.sum()
        nvec[int(np.argmax(nvec))] += diff
        qs = []; pzs = []; ph = []
        for i in range(ROWS):
            u0 = np.linspace(0, 1, rows[i]["n"]); u1 = np.linspace(0, 1, nvec[i])
            qs.append(CubicSpline(u0, rows[i]["q"], axis=0)(u1))
            pzs.append(np.full(nvec[i], rows[i]["pz"]))
            ph.append(np.full(nvec[i], i))
            if i < ROWS - 1:
                qs.append(turns[i]); pzs.append(np.full(TURN_FRAMES, np.nan))
                ph.append(np.full(TURN_FRAMES, -1))
        return np.vstack(qs), np.concatenate(pzs), np.concatenate(ph)

    # turn pz: interpolate between rows (not used for dose, only output)
    def fill_turn_pz(pzs, ph):
        for i in range(ROWS - 1):
            idx = np.flatnonzero((ph == -1))
            splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            u = (np.arange(1, TURN_FRAMES + 1)) / (TURN_FRAMES + 1)
            pzs[splits[i]] = rows[i]["pz"] + (rows[i + 1]["pz"] - rows[i]["pz"]) * u
        return pzs

    for it in range(a.iters):
        qs, pzs, ph = build(m)
        pzs = fill_turn_pz(pzs, ph)
        P, A = fk_path(qs, pzs)
        means = row_means(P, A, ph, row_z)
        tgt = means.mean(); ratio = means / tgt
        print(f"iter {it}: means {np.round(means,3)} rel {np.round(ratio,3)} "
              f"max/min {means.max()/means.min():.3f}")
        if np.max(np.abs(ratio - 1)) < 0.02:
            break
        m = m / ratio ** 0.8
        m = np.clip(m, 8.0 * RATE, 16.0 * RATE)
        m = m * (target_sum / m.sum())
    qs, pzs, ph = build(m); pzs = fill_turn_pz(pzs, ph)
    if len(qs) != n_sp:
        raise SystemExit(f"spray frames {len(qs)} != {n_sp}")
    q_out = np.vstack([q_ap, qs, q_rt])
    pz_out = np.concatenate([pz_ap, pzs, pz_rt])
    t_out = np.arange(len(q_out)) / RATE
    csv = os.path.join(a.out_dir, "tiangong3_joint_trajectory_10.csv")
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
        for k in range(len(q_out)):
            f.write(f"{t_out[k]:.6f},{pz_out[k]:.6f}," +
                    ",".join(f"{v:.6f}" for v in q_out[k]) + "\n")
    P, A = fk_path(q_out, pz_out)
    means = row_means(P[n_ap:n_ap + n_sp], A[n_ap:n_ap + n_sp], ph, row_z)
    dq = np.diff(q_out, axis=0); d2 = np.diff(q_out, 2, axis=0)
    rep = dict(row_times_s=(m / RATE).round(3).tolist(),
               row_speeds_cm_s=(0.74 / (m / RATE) * 100).round(2).tolist(),
               row_dose_rel=(means / means.mean()).round(3).tolist(),
               row_dose_max_min=float(means.max() / means.min()),
               vmax=float(np.abs(dq).max() * RATE),
               amax=float(np.abs(d2).max() * RATE ** 2),
               frames=len(q_out), duration_s=float(t_out[-1]))
    json.dump(rep, open(os.path.join(a.out_dir, "timing.json"), "w"), indent=1)
    print("row times", rep["row_times_s"])
    print("row speeds cm/s", rep["row_speeds_cm_s"])
    print("row dose rel", rep["row_dose_rel"], "max/min", rep["row_dose_max_min"])
    print("vmax", rep["vmax"], "amax", rep["amax"])
    print("out", csv)


if __name__ == "__main__":
    main()
