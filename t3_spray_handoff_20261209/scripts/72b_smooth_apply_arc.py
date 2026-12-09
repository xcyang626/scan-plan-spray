# -*- coding: utf-8 -*-
"""Smooth + verify a wide-arc CSV (variable-length semicircular turns).

72_smooth_apply.py assumes every turn has the same frame count; 52b writes
per-arc frame counts in timing.json. This version maps the CSV spray segment
one-to-one onto the npz wall/axis path (no retiming), checks rows AND arcs,
then writes the savgol-smoothed CSV.
"""
import argparse
import json

import numpy as np
from scipy.signal import savgol_filter

import ik2

COLS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint",
        "wrist_roll_r_joint"]
TOOL = np.array([-0.075, 0.0, -0.14])
D = 0.43
RATE = 50.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--timing", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--poly", type=int, default=3)
    ap.add_argument("--start-frames", type=int, default=100)
    ap.add_argument("--ap-frames", type=int, default=385)
    a = ap.parse_args()
    d = np.genfromtxt(a.csv, delimiter=",", names=True)
    q = np.column_stack([d[c] for c in COLS]); pz = d["stand_height_target_m"]
    t = d["time_s"]
    tim = json.load(open(a.timing))
    z = np.load(a.npz)
    wall = z["wall"]; axp = z["axis"]; ph = z["phase"]
    n_sp = len(ph)
    spray0 = a.start_frames + a.ap_frames
    assert len(q) >= spray0 + n_sp, (len(q), spray0, n_sp)
    assert np.allclose(t[spray0:spray0 + n_sp],
                       spray0 / RATE + np.arange(n_sp) / RATE), "spray time base"
    qs = q.copy()
    if a.window >= 5:
        qs = savgol_filter(q, a.window, a.poly, axis=0, mode="interp")
    d2 = np.abs(np.diff(qs, 2, axis=0)).max() * RATE ** 2
    vmax = np.abs(np.diff(qs, axis=0)).max() * RATE
    errs = np.zeros(n_sp); angs = np.zeros(n_sp)
    for k in range(n_sp):
        pn = wall[k] - axp[k] * D
        p, ax, _, _, _, _ = ik2.fk_jac(qs[spray0 + k], pz[spray0 + k], TOOL)
        errs[k] = np.linalg.norm(p - pn)
        angs[k] = np.degrees(np.arccos(np.clip(ax @ axp[k], -1, 1)))
    rows = int(ph.max()) + 1
    print(f"window {a.window}: amax {d2:.2f} rad/s2 vmax {vmax:.3f} rad/s "
          f"path max {errs.max()*1000:.2f}mm mean {errs.mean()*1000:.3f}mm "
          f"axis max {angs.max():.2f}deg")
    for i in range(rows):
        m = ph == i
        print(f"  row{i}: err max {errs[m].max()*1000:.2f}mm axis {angs[m].max():.2f}deg "
              f"frames {int(m.sum())} t {m.sum()/RATE:.2f}s")
    m = ph < 0
    print(f"  arcs: err max {errs[m].max()*1000:.2f}mm axis {angs[m].max():.2f}deg "
          f"frames {int(m.sum())} t {m.sum()/RATE:.2f}s")
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
        for k in range(len(qs)):
            f.write(f"{t[k]:.6f},{pz[k]:.6f}," +
                    ",".join(f"{v:.6f}" for v in qs[k]) + "\n")
    print("out", a.out)


if __name__ == "__main__":
    main()
