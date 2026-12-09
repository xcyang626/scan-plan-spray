# -*- coding: utf-8 -*-
"""Finalize the wide plan: (1) along-row dose flattening (cos-theta flux +
centre bump), (2) explicit start settle hold and end return hold.

Input : out/ik_wide_v3/tiangong3_joint_trajectory_10.csv + timing.json
Output: out/ik_wide_final/tiangong3_joint_trajectory_10.csv + timing.json
"""
import argparse
import json
import os

import numpy as np

import tiangong3_kinematics as T3
import ik2
from importlib import util as _u

_sp = _u.spec_from_file_location("w", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "66_optimize_wide_times2.py"))
W = _u.module_from_spec(_sp); _sp.loader.exec_module(W)

COLS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint",
        "wrist_roll_r_joint"]
TOOL = np.array([0.0, -0.075, -0.1162])
RATE = 50.0
ROWS = 9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--timing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--start-hold", type=float, default=2.0)
    ap.add_argument("--end-hold", type=float, default=8.0)
    ap.add_argument("--pre-retract-hold", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    d = np.genfromtxt(a.csv, delimiter=",", names=True)
    q_all = np.column_stack([d[c] for c in COLS])
    pz_all = d["stand_height_target_m"]
    t_all = d["time_s"]
    timing = json.load(open(a.timing))
    row_t = list(timing["row_times_s"])
    n_ap = 385
    n_rt = 615
    spray_frames = len(q_all) - n_ap - n_rt
    q_sp = q_all[n_ap:n_ap + spray_frames].copy()
    pz_sp = pz_all[n_ap:n_ap + spray_frames].copy()
    q_ap = q_all[:n_ap]; pz_ap = pz_all[:n_ap]
    q_rt = q_all[n_ap + spray_frames:]; pz_rt = pz_all[n_ap + spray_frames:]

    # reconstruct phase from row times
    nvec = [int(round(T * RATE)) + 1 for T in row_t]
    diff = spray_frames - (sum(nvec) + (ROWS - 1) * 50)
    nvec[int(np.argmax(nvec))] += diff
    phase = np.empty(spray_frames, int)
    cur = 0
    for i in range(ROWS):
        phase[cur:cur + nvec[i]] = i
        cur += nvec[i]
        if i < ROWS - 1:
            phase[cur:cur + 50] = -1
            cur += 50
    assert cur == spray_frames, (cur, spray_frames)
    rows = []
    for i in range(ROWS):
        idx = np.flatnonzero(phase == i)
        rows.append(dict(q=q_sp[idx], pz=float(pz_sp[idx[0]]), n=len(idx), z=1.44 - 0.085 * i))
    idx = np.flatnonzero(phase == -1)
    splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    turns = [q_sp[s] for s in splits]

    def fk(q, pz):
        P = np.zeros((len(q), 3)); A = np.zeros((len(q), 3))
        for k in range(len(q)):
            p, ax, _, _, _, _ = ik2.fk_jac(q[k], pz[k], TOOL)
            P[k], A[k] = p, ax
        return P, A

    def build(mvec):
        qs = []; pzs = []; ph = []
        for i in range(ROWS):
            n = int(mvec[i])
            qs.append(rows[i]["q"]); pzs.append(np.full(n, rows[i]["pz"]))
            ph.append(np.full(n, i))
            if i < ROWS - 1:
                qs.append(turns[i]); pzs.append(np.full(50, np.nan)); ph.append(np.full(50, -1))
        return np.vstack(qs), np.concatenate(pzs), np.concatenate(ph)

    def retime_one(qrow, pz, n_new):
        P, A = fk(qrow, np.full(len(qrow), pz))
        y = P[:, 1]; cos = np.clip(A[:, 0], 0.5, 1.0)
        z = float(np.median(P[:, 2]))
        bump = np.ones(len(y))
        if abs(z - 1.10) < 0.09:
            amp = 0.12 if abs(z - 1.10) < 1e-3 else 0.06
            bump += amp * np.exp(-((y + 0.25) / 0.10) ** 2)
        f = cos / cos.mean() * bump
        w = 1.0 / f
        cum = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) * 0.5)])
        s = np.linspace(0, cum[-1], n_new)
        qn = np.column_stack([np.interp(s, cum, qrow[:, j]) for j in range(10)])
        return qn, cum[-1] / (len(qrow) - 1)

    def fill_turn_pz(pzs, ph, rows):
        for i in range(ROWS - 1):
            idx = np.flatnonzero(ph == -1)
            sp = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            u = (np.arange(1, 51)) / 51
            pzs[sp[i]] = rows[i]["pz"] + (rows[i + 1]["pz"] - rows[i]["pz"]) * u
        return pzs

    def row_means(qs, pzs, ph):
        P, A = fk(qs, pzs)
        return W.row_means(P, A, ph, [1.44 - 0.085 * i for i in range(ROWS)])

    # keep the original row paths; n = current row frame count
    base = [dict(q=r["q"], pz=r["pz"], z=r["z"]) for r in rows]
    n = np.array([r["n"] for r in rows], float)
    target_rows = 118.8 * RATE - (ROWS - 1) * 51 + ROWS   # row frames total
    for it in range(a.iters):
        rows = []
        for i in range(ROWS):
            qn, _ = retime_one(base[i]["q"], base[i]["pz"], int(round(n[i])))
            rows.append(dict(q=qn, pz=base[i]["pz"], n=len(qn), z=base[i]["z"]))
        qs, pzs, ph = build([r["n"] for r in rows]); pzs = fill_turn_pz(pzs.copy(), ph, rows)
        means = row_means(qs, pzs, ph)
        ratio = means / means.mean()
        print(f"iter {it}: dose rel {np.round(ratio,3)} max/min {means.max()/means.min():.3f} "
              f"n {[r['n'] for r in rows]}")
        n_int = (n - 1) / ratio ** 0.8
        n_int = np.clip(n_int, 8 * RATE, 22 * RATE)
        n_int *= (target_rows - ROWS) / n_int.sum()
        n = np.round(n_int) + 1
    rows = []
    for i in range(ROWS):
        qn, _ = retime_one(base[i]["q"], base[i]["pz"], int(round(n[i])))
        rows.append(dict(q=qn, pz=base[i]["pz"], n=len(qn), z=base[i]["z"]))
    qs, pzs, ph = build([r["n"] for r in rows]); pzs = fill_turn_pz(pzs.copy(), ph, rows)
    means = row_means(qs, pzs, ph)
    # assemble with holds
    q_fold = np.array([0, 0, 0, 0.35, -0.18, 0, -0.87, 0, 0, 0.0])
    n_start = int(round(a.start_hold * RATE))
    n_pre = int(round(a.pre_retract_hold * RATE))
    n_end = int(round(a.end_hold * RATE))
    q_start = np.tile(q_fold, (n_start, 1)); pz_start = np.full(n_start, 0.85)
    q_pre = np.tile(qs[-1], (n_pre, 1)); pz_pre = np.full(n_pre, pzs[-1])
    # q_rt = retract (365) + old hold (250); rebuild end hold
    q_retr = q_rt[:365]; pz_retr = pz_rt[:365]
    q_end = np.tile(q_fold, (n_end, 1)); pz_end = np.full(n_end, 0.85)
    q_out = np.vstack([q_start, q_ap, qs, q_pre, q_retr, q_end])
    pz_out = np.concatenate([pz_start, pz_ap, pzs, pz_pre, pz_retr, pz_end])
    t_out = np.arange(len(q_out)) / RATE
    csv = os.path.join(a.out_dir, "tiangong3_joint_trajectory_10.csv")
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write("time_s,stand_height_target_m," + ",".join(COLS) + "\n")
        for k in range(len(q_out)):
            f.write(f"{t_out[k]:.6f},{pz_out[k]:.6f}," +
                    ",".join(f"{v:.6f}" for v in q_out[k]) + "\n")
    n_spray = len(qs)
    on = (n_start + n_ap) / RATE
    off = on + (n_spray - 1) / RATE
    dq = np.diff(q_out, axis=0); d2 = np.diff(q_out, 2, axis=0)
    rep = dict(frames=len(q_out), duration_s=float(t_out[-1]),
               spray_window_s=[on, off], spray_s=(n_spray - 1) / RATE,
               row_times_s=(np.array([r["n"] - 1 for r in rows]) / RATE).round(3).tolist(),
               row_speeds_cm_s=(0.74 / (np.array([r["n"] - 1 for r in rows]) / RATE) * 100).round(2).tolist(),
               row_dose_rel=(means / means.mean()).round(3).tolist(),
               row_dose_max_min=float(means.max() / means.min()),
               vmax=float(np.abs(dq).max() * RATE),
               amax=float(np.abs(d2).max() * RATE ** 2),
               start_hold_s=a.start_hold, pre_retract_hold_s=a.pre_retract_hold,
               end_hold_s=a.end_hold)
    json.dump(rep, open(os.path.join(a.out_dir, "timing.json"), "w"), indent=1)
    print("row times", rep["row_times_s"])
    print("row speeds", rep["row_speeds_cm_s"])
    print("row dose rel", rep["row_dose_rel"], "max/min", rep["row_dose_max_min"])
    print("vmax", rep["vmax"], "amax", rep["amax"], "spray", rep["spray_window_s"],
          "duration", rep["duration_s"])
    print("out", csv)



if __name__ == "__main__":
    main()
