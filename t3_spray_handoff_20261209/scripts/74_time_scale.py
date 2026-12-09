# -*- coding: utf-8 -*-
"""Scale the spray segment duration of the final wide CSV (path unchanged).

k = new_spray_time / old_spray_time.  Only the spray segment (rows + turns)
is time-scaled; approach, 1 s post-spray hold, retract and end hold stay.
Joint velocities scale ~1/k, accelerations ~1/k^2, deposited dose ~1/k.
"""
import argparse
import json
import os

import numpy as np
from scipy.interpolate import CubicSpline

COLS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint",
        "wrist_roll_r_joint"]
RATE = 50.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--timing", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--k", type=float, nargs="+",
                    default=[1.30, 1.15, 1.00, 0.85, 0.70])
    a = ap.parse_args()
    d = np.genfromtxt(a.csv, delimiter=",", names=True)
    q = np.column_stack([d[c] for c in COLS])
    pz = d["stand_height_target_m"]
    t = d["time_s"]
    tim = json.load(open(a.timing))
    on, off = tim["spray_window_s"]
    i0 = int(round(on * RATE))
    i1 = int(round(off * RATE))
    assert abs(t[i0] - on) < 1e-6 and abs(t[i1] - off) < 1e-6, (t[i0], t[i1])
    n_sp = i1 - i0 + 1
    u0 = np.arange(n_sp) / RATE
    q_sp = q[i0:i1 + 1]
    pz_sp = pz[i0:i1 + 1]
    q_spl = CubicSpline(u0, q_sp, axis=0)
    pz_spl = CubicSpline(u0, pz_sp)

    os.makedirs(a.out_root, exist_ok=True)
    summary = []
    for k in a.k:
        n_new = int(round((n_sp - 1) * k)) + 1
        dur_new = (n_new - 1) / RATE
        unew = np.arange(n_new) / RATE
        qn = q_spl(unew / k)
        pzn = pz_spl(unew / k)
        delta = dur_new - (n_sp - 1) / RATE
        t_new = np.concatenate([t[:i0], on + unew, t[i1 + 1:] + delta])
        q_out = np.vstack([q[:i0], qn, q[i1 + 1:]])
        pz_out = np.concatenate([pz[:i0], pzn, pz[i1 + 1:]])
        dq = np.diff(q_out, axis=0); d2 = np.diff(q_out, 2, axis=0)
        spray_q = qn
        v_sp = float(np.abs(np.diff(spray_q, axis=0)).max() * RATE) if len(spray_q) > 1 else 0.0
        a_sp = float(np.abs(np.diff(spray_q, 2, axis=0)).max() * RATE ** 2) if len(spray_q) > 2 else 0.0
        vmax = float(np.abs(dq).max() * RATE)
        amax = float(np.abs(d2).max() * RATE ** 2)
        tag = f"k{k:.2f}".replace(".", "p")
        out = os.path.join(a.out_root, tag)
        os.makedirs(out, exist_ok=True)
        csv = os.path.join(out, "tiangong3_joint_trajectory_10.csv")
        with open(csv, "w", encoding="utf-8", newline="") as f:
            f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
            for i in range(len(q_out)):
                f.write(f"{t_new[i]:.6f},{pz_out[i]:.6f}," +
                        ",".join(f"{v:.6f}" for v in q_out[i]) + "\n")
        rep = dict(k=k, spray_s=dur_new, spray_window_s=[on, on + dur_new],
                   duration_s=float(t_new[-1]), frames=len(q_out),
                   vmax=vmax, amax=amax, spray_vmax=v_sp, spray_amax=a_sp,
                   dose_rel=k,
                   row_times_s=(np.array(tim["row_times_s"]) * k).round(3).tolist(),
                   row_speeds_cm_s=(np.array(tim["row_speeds_cm_s"]) / k).round(2).tolist())
        json.dump(rep, open(os.path.join(out, "timing.json"), "w"), indent=1)
        summary.append(rep)
        print(f"k={k:.2f} spray {dur_new:6.2f}s total {t_new[-1]:6.2f}s "
              f"vmax {vmax:.3f} ({v_sp:.3f} spray) amax {amax:.2f} ({a_sp:.2f} spray) "
              f"dose {k:.2f}x -> {csv}")
    json.dump(summary, open(os.path.join(a.out_root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
