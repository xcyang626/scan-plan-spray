# -*- coding: utf-8 -*-
"""Wide-plan timing: equal row dose + per-row joint-speed cap (0.78 rad/s)."""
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
TOOL = np.array([-0.075, 0.0, -0.14])
SIGMA = 0.111 / 2.4477
RATE = 50.0
TURN_FRAMES = 50
TURN_INTERVALS = 51
ROWS = 9
V_CAP = 0.78


def fk_path(q, pz):
    P = np.zeros((len(q), 3)); A = np.zeros((len(q), 3))
    for k in range(len(q)):
        p, a, _, _, _, _ = ik2.fk_jac(q[k], pz[k], TOOL)
        P[k], A[k] = p, a
    return P, A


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


def row_means(P, A, phase, row_z, ny=120, nz=110):
    y0, y1, z0, z1 = -0.85, 0.35, 0.55, 1.65
    Y = (y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)[None, :] * np.ones((nz, 1))
    Z = (z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz)[:, None] * np.ones((1, ny))
    yg = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    zg = z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz
    dose = np.zeros_like(Y)
    for k in range(len(P)):
        if phase[k] < 0 or A[k, 0] <= 0.1:
            continue
        d = (1.0 - P[k, 0]) / A[k, 0]
        if d <= 0.05:
            continue
        dose += footprint(Y, Z, P[k] + A[k] * d, A[k], d) / RATE
    m = (yg >= -0.56) & (yg <= 0.06)
    return np.array([float(dose[int(np.argmin(np.abs(zg - z))), m].mean()) for z in row_z])


def main():
    global TURN_FRAMES, TURN_INTERVALS
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iters", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    z = np.load(a.npz)
    q_all = z["q"]; pz_all = z["pz"]; phase = z["phase"]
    ROWS = int(phase.max()) + 1
    if ROWS > 1 and (phase == -1).any():
        TURN_FRAMES = int((phase == -1).sum() // (ROWS - 1))
        TURN_INTERVALS = TURN_FRAMES + 1
    n_ap, n_end = [int(x) for x in z["spray_slice"]]
    q_sp = q_all[n_ap:n_end]; pz_sp = pz_all[n_ap:n_end]
    q_ap = q_all[:n_ap]; pz_ap = pz_all[:n_ap]
    q_rt = q_all[n_end:]; pz_rt = pz_all[n_end:]
    if "wall" in z.files:
        wall = z["wall"]
        row_z = [float(np.median(wall[phase == i][:, 2])) for i in range(ROWS)]
    else:
        row_z = [1.44 - 0.085 * i for i in range(ROWS)]
    rows = []
    for i in range(ROWS):
        idx = np.flatnonzero(phase == i)
        rows.append(dict(q=q_sp[idx], pz=float(pz_sp[idx[0]]), n=len(idx)))
    idx = np.flatnonzero(phase == -1)
    splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    turns = [q_sp[s] for s in splits]
    if len(turns) != ROWS - 1:
        raise SystemExit(f"turns {len(turns)} != {ROWS-1}")
    m = np.array([r["n"] - 1 for r in rows], float)

    def build(mvec):
        nvec = np.round(mvec).astype(int) + 1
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

    def fill_turn_pz(pzs, ph):
        for i in range(ROWS - 1):
            idx = np.flatnonzero(ph == -1)
            sp = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            u = (np.arange(1, TURN_FRAMES + 1)) / (TURN_FRAMES + 1)
            pzs[sp[i]] = rows[i]["pz"] + (rows[i + 1]["pz"] - rows[i]["pz"]) * u
        return pzs

    for it in range(a.iters):
        qs, pzs, ph = build(m); pzs = fill_turn_pz(pzs, ph)
        P, A = fk_path(qs, pzs)
        means = row_means(P, A, ph, row_z)
        ratio = means / means.mean()
        # per-row joint speed
        vmax = np.zeros(ROWS)
        for i in range(ROWS):
            idx = np.flatnonzero(ph == i)
            seg = qs[idx[0]:idx[-1] + 1]
            vmax[i] = np.abs(np.diff(seg, axis=0)).max() * RATE if len(seg) > 1 else 0
        print(f"iter {it}: dose rel {np.round(ratio,3)} max/min {means.max()/means.min():.3f} "
              f"vmax {np.round(vmax,2)} total {sum(m)/RATE+8*TURN_INTERVALS/RATE:.1f}s")
        m_dose = m / ratio ** 0.8
        m_min = m * np.maximum(1.0, vmax / V_CAP)
        m = np.maximum(m_dose, m_min)
        m = np.clip(m, 5.0 * RATE, 22.0 * RATE)
        if np.max(np.abs(ratio - 1)) < 0.02 and np.all(vmax <= V_CAP + 1e-6):
            break
    qs, pzs, ph = build(m); pzs = fill_turn_pz(pzs, ph)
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
    means = row_means(P[n_ap:n_ap + len(qs)], A[n_ap:n_ap + len(qs)], ph, row_z)
    dq = np.diff(q_out, axis=0); d2 = np.diff(q_out, 2, axis=0)
    spray_s = (len(qs) - 1) / RATE
    rep = dict(row_times_s=(m / RATE).round(3).tolist(),
               row_speeds_cm_s=(0.74 / (m / RATE) * 100).round(2).tolist(),
               row_dose_rel=(means / means.mean()).round(3).tolist(),
               row_dose_max_min=float(means.max() / means.min()),
               vmax=float(np.abs(dq).max() * RATE),
               amax=float(np.abs(d2).max() * RATE ** 2),
               frames=len(q_out), duration_s=float(t_out[-1]),
               spray_s=float(spray_s), spray_window_s=[7.7, 7.7 + spray_s],
               row_vmax=[float(np.abs(np.diff(qs[np.flatnonzero(ph == i)[0]:
                                                       np.flatnonzero(ph == i)[-1] + 1], axis=0)).max() * RATE)
                         for i in range(ROWS)])
    json.dump(rep, open(os.path.join(a.out_dir, "timing.json"), "w"), indent=1)
    print("row times", rep["row_times_s"])
    print("row speeds", rep["row_speeds_cm_s"])
    print("row dose rel", rep["row_dose_rel"], "max/min", rep["row_dose_max_min"])
    print("vmax", rep["vmax"], "amax", rep["amax"], "spray_s", rep["spray_s"],
          "duration", rep["duration_s"])
    print("row vmax", np.round(rep["row_vmax"], 3))
    print("out", csv)


if __name__ == "__main__":
    main()
