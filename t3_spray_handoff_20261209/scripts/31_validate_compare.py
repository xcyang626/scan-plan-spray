# -*- coding: utf-8 -*-
"""Compare the rebuilt IK trajectory with the original colleague trajectory."""
import argparse
import json
import os

import numpy as np

import tiangong3_kinematics as T3
import ik2

COLS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint",
        "wrist_roll_r_joint"]
SRC_WINDOWS = [(385, 802), (922, 1336), (1380, 1853), (1965, 2376),
               (2412, 2888), (2929, 3385), (3423, 3881)]
TOOL = np.array([0.0, -0.075, -0.1162])


def load(csv):
    d = np.genfromtxt(csv, delimiter=",", names=True)
    q = np.column_stack([d[c] for c in COLS])
    pz = d["stand_height_target_m"]
    t = d["time_s"]
    return t, q, pz


def fk_path(q, pz):
    P = np.zeros((len(q), 3))
    A = np.zeros((len(q), 3))
    L = np.zeros((len(q), 3))
    for k in range(len(q)):
        p, a, lat, _, _, _ = ik2.fk_jac(q[k], pz[k], TOOL)
        P[k], A[k], L[k] = p, a, lat
    return P, A, L


def hf_resid(x, k=5):
    from scipy.ndimage import uniform_filter1d
    return x - uniform_filter1d(x, size=k, axis=0, mode="nearest")


def metrics(t, q, pz, windows, label):
    dt = float(np.median(np.diff(t)))
    P, A, L = fk_path(q, pz)
    v = np.gradient(q, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    ang = np.degrees(np.arccos(np.clip(A[:, 0], -1, 1)))
    r = hf_resid(q)
    rp = hf_resid(P)
    rows = []
    for i, (s, e) in enumerate(windows):
        sl = slice(s, e + 1)
        rows.append(dict(
            i=i, t0=float(t[s]), t1=float(t[e]),
            z_mean=float(np.mean(P[sl, 2])),
            z_ptp_mm=float(np.ptp(P[sl, 2]) * 1000),
            x_ptp_mm=float(np.ptp(P[sl, 0]) * 1000),
            x_mean=float(np.mean(P[sl, 0])),
            y_span=float(np.ptp(P[sl, 1])),
            z_slope_mm_per_m=float(np.polyfit(P[sl, 1], P[sl, 2], 1)[0] * 1000),
            axis_mean_deg=float(np.mean(ang[sl])),
            axis_max_deg=float(np.max(ang[sl])),
        ))
    out = dict(
        label=label, frames=len(t), duration_s=float(t[-1]),
        vmax=float(np.abs(v).max()), amax=float(np.abs(a).max()),
        jerk_rms=float(np.sqrt(np.mean(j ** 2))),
        hf_joint_mrad=[float(x) for x in np.sqrt(np.mean(r ** 2, axis=0)) * 1000],
        hf_nozzle_mm=[float(x) for x in np.sqrt(np.mean(rp ** 2, axis=0)) * 1000],
        sign_flips=[int(x) for x in np.sum(np.abs(np.diff(np.sign(v), axis=0)) > 0, axis=0)],
        rows=rows,
        q_min=q.min(0).tolist(), q_max=q.max(0).tolist(),
        pz_range=[float(pz.min()), float(pz.max())],
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--new-npz", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0, q0, pz0 = load(a.src)
    t1, q1, pz1 = load(a.new)
    m0 = metrics(t0, q0, pz0, SRC_WINDOWS, "original")
    z = np.load(a.new_npz)
    n_ap = int(z["spray_slice"][0])
    row_id = z["phase"] if "phase" in z else z["row_id"]
    wins = []
    for i in range(7):
        idx = np.flatnonzero(row_id == i) + n_ap
        wins.append((int(idx[0]), int(idx[-1])))
    m1 = metrics(t1, q1, pz1, wins, "rebuilt")
    rep = dict(original=m0, rebuilt=m1)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)

    def show(m):
        print(f"== {m['label']} ==")
        print(f" vmax {m['vmax']:.3f} rad/s  amax {m['amax']:.2f} rad/s^2  "
              f"jerk_rms {m['jerk_rms']:.1f}")
        print(" HF joint (mrad):", np.round(m["hf_joint_mrad"], 2))
        print(" HF nozzle (mm):", np.round(m["hf_nozzle_mm"], 2))
        print(" sign flips:", m["sign_flips"])
        for r in m["rows"]:
            print(f"  row{r['i']}: z {r['z_mean']:.3f} zptp {r['z_ptp_mm']:6.2f}mm "
                  f"slope {r['z_slope_mm_per_m']:+7.1f}mm/m xptp {r['x_ptp_mm']:5.2f}mm "
                  f"x {r['x_mean']:.3f} yspan {r['y_span']:.3f} "
                  f"axis {r['axis_mean_deg']:5.2f}/{r['axis_max_deg']:5.2f}deg")
    show(m0)
    show(m1)


if __name__ == "__main__":
    main()
