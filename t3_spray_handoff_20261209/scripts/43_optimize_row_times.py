# -*- coding: utf-8 -*-
"""Re-time the rebuilt 7 rows to flatten row-to-row deposition.

The row-to-row dose is not flat with equal row times: the top/bottom rows have
only one neighbour (less Gaussian overlap) and the standoff drifts. This script
keeps the same joint paths (resampled in time) and redistributes the 70 s spray
window so each row-centre dose is equal.

Input:  out/ik_T70_v2/ik_plan_fk.npz (q, pz, phase, turn_id)
Output: out/ik_T70_v3/tiangong3_joint_trajectory_10.csv + validation
"""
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
TURN_FRAMES = 50
TURN_INTERVALS = 51
RATE = 50.0


def fk_path(q, pz):
    P = np.zeros((len(q), 3))
    for k in range(len(q)):
        p, _, _, _, _, _ = ik2.fk_jac(q[k], pz[k], TOOL)
        P[k] = p
    return P


def row_means(P, pz, phase, row_z, y_lo=-0.49, y_hi=-0.14,
              y0=-0.65, y1=0.05, z0=0.84, z1=1.52, ny=120, nz=110):
    Y = (y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)[None, :] * np.ones((nz, 1))
    Z = (z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz)[:, None] * np.ones((1, ny))
    yg = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    zg = z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz
    dose = np.zeros_like(Y)
    dt = 1.0 / RATE
    for k in range(len(P)):
        if phase[k] < 0:
            continue
        d = (1.0 - P[k, 0]) / 1.0        # axis is +x during rows
        if d <= 0.05:
            continue
        cy, cz = P[k, 1], P[k, 2]
        dose += np.exp(-((Y - cy) ** 2 + (Z - cz) ** 2) / (2 * SIGMA ** 2)) * dt * (D0 / d) ** 2
    m = (yg >= y_lo + 0.06) & (yg <= y_hi - 0.06)
    out = []
    for z in row_z:
        j = int(np.argmin(np.abs(zg - z)))
        out.append(float(dose[j, m].mean()))
    return np.array(out), dose, yg, zg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--damping", type=float, default=0.8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    z = np.load(a.npz)
    q_all = z["q"]
    pz_all = z["pz"]
    phase = z["phase"]
    turn_id = z["turn_id"]
    n_ap, n_sp_end = [int(x) for x in z["spray_slice"]]
    n_sp = n_sp_end - n_ap
    q_sp = q_all[n_ap:n_sp_end]
    pz_sp = pz_all[n_ap:n_sp_end]
    q_ap = q_all[:n_ap]
    q_rt = q_all[n_sp_end:]
    pz_ap = pz_all[:n_ap]
    pz_rt = pz_all[n_sp_end:]
    row_z = [1.385 - (1.385 - 0.970) / 6 * i for i in range(7)]

    rows = []
    for i in range(7):
        idx = np.flatnonzero(phase == i)
        rows.append(dict(q=q_sp[idx], pz=float(pz_sp[idx[0]]), n=len(idx)))
    turns = []
    for i in range(6):
        idx = np.flatnonzero((phase == -1) & (turn_id == i))
        turns.append(dict(q=q_sp[idx], pz=pz_sp[idx].copy()))
    m = np.array([r["n"] - 1 for r in rows], float)      # row intervals
    print("initial row intervals", m.astype(int), "sum", m.sum(), "+ turns", 6 * TURN_INTERVALS,
          "=", m.sum() + 6 * TURN_INTERVALS)
    target_sum = 3500 - 6 * TURN_INTERVALS

    def build(mvec):
        nvec = np.round(mvec).astype(int) + 1
        diff = (3500 - 6 * TURN_INTERVALS) + 7 - nvec.sum()
        nvec[int(np.argmax(nvec))] += diff
        qs = []
        pzs = []
        ph = []
        for i in range(7):
            u0 = np.linspace(0, 1, rows[i]["n"])
            u1 = np.linspace(0, 1, nvec[i])
            cs = CubicSpline(u0, rows[i]["q"], axis=0)
            qs.append(cs(u1))
            pzs.append(np.full(nvec[i], rows[i]["pz"]))
            ph.append(np.full(nvec[i], i))
            if i < 6:
                qs.append(turns[i]["q"])
                pzs.append(turns[i]["pz"])
                ph.append(np.full(TURN_FRAMES, -1))
        return np.vstack(qs), np.concatenate(pzs), np.concatenate(ph)

    for it in range(a.iters):
        qs, pzs, ph = build(m)
        P = fk_path(qs, pzs)
        means, dose, yg, zg = row_means(P, pzs, ph, row_z)
        tgt = means.mean()
        ratio = means / tgt
        print(f"iter {it}: row means {np.round(means, 3)}  rel {np.round(ratio, 3)}  "
              f"max/min {means.max()/means.min():.3f}  frames {len(qs)}")
        if np.max(np.abs(ratio - 1)) < 0.02:
            break
        m_new = m / ratio ** a.damping
        m_new = np.clip(m_new, 6.0 * RATE, 13.0 * RATE)
        m_new = m_new * (target_sum / m_new.sum())
        m = m_new
    qs, pzs, ph = build(m)
    # verify frame count
    if len(qs) != n_sp:
        raise SystemExit(f"spray frames {len(qs)} != {n_sp}")
    # assemble
    q_out = np.vstack([q_ap, qs, q_rt])
    pz_out = np.concatenate([pz_ap, pzs, pz_rt])
    t_out = np.arange(len(q_out)) / RATE
    csv = os.path.join(a.out_dir, "tiangong3_joint_trajectory_10.csv")
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
        for k in range(len(q_out)):
            f.write(f"{t_out[k]:.6f},{pz_out[k]:.6f}," +
                    ",".join(f"{v:.6f}" for v in q_out[k]) + "\n")
    # validate
    P = fk_path(q_out, pz_out)
    dq = np.diff(q_out, axis=0)
    d2 = np.diff(q_out, 2, axis=0)
    vmax = np.abs(dq).max() * RATE
    amax = np.abs(d2).max() * RATE ** 2
    means, dose, yg, zg = row_means(P[n_ap:n_ap + n_sp], pz_out[n_ap:n_ap + n_sp],
                                    ph, row_z)
    # row straightness
    rows_rep = []
    for i in range(7):
        idx = np.flatnonzero(ph == i) + n_ap
        rows_rep.append(dict(i=i, z=float(row_z[i]),
                             z_ptp_mm=float(np.ptp(P[idx, 2]) * 1000),
                             x_ptp_mm=float(np.ptp(P[idx, 0]) * 1000),
                             y_span=float(np.ptp(P[idx, 1])),
                             dose=float(means[i])))
    rep = dict(row_intervals=m.round(1).tolist(),
               row_times_s=(m / RATE).round(3).tolist(),
               row_speeds_cm_s=(0.35 / (m / RATE) * 100).round(2).tolist(),
               row_dose=means.round(4).tolist(),
               row_dose_rel=(means / means.mean()).round(3).tolist(),
               row_dose_max_min=float(means.max() / means.min()),
               vmax=vmax, amax=amax, rows=rows_rep)
    with open(os.path.join(a.out_dir, "validation.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print("final row times", rep["row_times_s"])
    print("final row speeds cm/s", rep["row_speeds_cm_s"])
    print("final row dose rel", rep["row_dose_rel"], "max/min", rep["row_dose_max_min"])
    print("vmax", vmax, "amax", amax)
    for r in rows_rep:
        print(f"  row{r['i']} z {r['z']:.3f} zptp {r['z_ptp_mm']:.2f}mm "
              f"xptp {r['x_ptp_mm']:.2f}mm yspan {r['y_span']:.3f} dose {r['dose']:.3f}")
    print("out", csv)


if __name__ == "__main__":
    main()
