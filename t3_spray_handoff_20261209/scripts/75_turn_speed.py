# -*- coding: utf-8 -*-
"""Compress the 8 turn segments of the wide CSV (row paths unchanged).

M = new turn frames (50 = 1.0 s baseline, 40 = 0.8 s, 35 = 0.7 s).
Rows keep their timing; spray window shrinks by 8*(50-M)/50 s.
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
    ap.add_argument("--frames", type=int, nargs="+", default=[40, 35])
    a = ap.parse_args()
    d = np.genfromtxt(a.csv, delimiter=",", names=True)
    q = np.column_stack([d[c] for c in COLS])
    pz = d["stand_height_target_m"]
    t = d["time_s"]
    tim = json.load(open(a.timing))
    on, off = tim["spray_window_s"]
    i0 = int(round(on * RATE))
    i1 = int(round(off * RATE))
    n1 = [int(round(T * RATE)) + 1 for T in tim["row_times_s"]]
    n_rows = len(n1)
    # walk spray: row n1[i], then 50 turn frames (except after last row)
    cur = i0
    blocks = []  # (kind, start, count)
    for i, n in enumerate(n1):
        blocks.append(("row", cur, n)); cur += n
        if i < n_rows - 1:
            blocks.append(("turn", cur, 50)); cur += 50
    assert cur == i1 + 1, (cur, i1)
    os.makedirs(a.out_root, exist_ok=True)
    summary = []
    for M in a.frames:
        qs = []; pzs = []; ts = []
        delta = 0.0
        for kind, st, n in blocks:
            if kind == "row":
                qs.append(q[st:st + n]); pzs.append(pz[st:st + n])
                ts.append(t[st:st + n] + delta)
            else:
                u = np.arange(n) / (n - 1)
                un = np.arange(M) / (M - 1)
                sp = CubicSpline(u, q[st:st + n], axis=0)
                qs.append(sp(un)); pzs.append(CubicSpline(u, pz[st:st + n])(un))
                ts.append(on + (t[st] - on) + un * (n - 1) / RATE + delta)
                delta += (M - n) / RATE
        q_sp = np.vstack(qs); pz_sp = np.concatenate(pzs); t_sp = np.concatenate(ts)
        pre = np.arange(1, 51) / 51  # 1 s post-spray hold kept
        q_pre = np.tile(q_sp[-1], (len(pre), 1)); pz_pre = np.full(len(pre), pz_sp[-1])
        t_pre = t_sp[-1] + pre / RATE
        q_out = np.vstack([q[:i0], q_sp, q_pre, q[i1 + 51:]])
        pz_out = np.concatenate([pz[:i0], pz_sp, pz_pre, pz[i1 + 51:]])
        t_out = np.concatenate([t[:i0], t_sp, t_pre, t[i1 + 51:] + delta])
        tag = f"turn{M}"
        out = os.path.join(a.out_root, tag); os.makedirs(out, exist_ok=True)
        csv = os.path.join(out, "tiangong3_joint_trajectory_10.csv")
        with open(csv, "w", encoding="utf-8", newline="") as f:
            f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
            for i in range(len(q_out)):
                f.write(f"{t_out[i]:.6f},{pz_out[i]:.6f}," +
                        ",".join(f"{v:.6f}" for v in q_out[i]) + "\n")
        dq = np.diff(q_out, axis=0); d2 = np.diff(q_out, 2, axis=0)
        dqs = np.diff(q_sp, axis=0); d2s = np.diff(q_sp, 2, axis=0)
        rep = dict(turn_frames=M, spray_s=float(t_sp[-1] - on),
                   spray_window_s=[on, float(t_sp[-1])],
                   duration_s=float(t_out[-1]), frames=len(q_out),
                   vmax=float(np.abs(dq).max() * RATE),
                   amax=float(np.abs(d2).max() * RATE ** 2),
                   spray_vmax=float(np.abs(dqs).max() * RATE),
                   spray_amax=float(np.abs(d2s).max() * RATE ** 2))
        json.dump(rep, open(os.path.join(out, "timing.json"), "w"), indent=1)
        summary.append(rep)
        print(f"M={M} ({M/50:.1f}s turn) spray {rep['spray_s']:.2f}s total {rep['duration_s']:.2f}s "
              f"vmax {rep['vmax']:.3f} amax {rep['amax']:.2f} -> {csv}")
    json.dump(summary, open(os.path.join(a.out_root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
