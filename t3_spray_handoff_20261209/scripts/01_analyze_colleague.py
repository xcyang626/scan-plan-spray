# -*- coding: utf-8 -*-
"""Quantify the colleague deploy trajectory: FK nozzle path, rows, standoff,
speed, angle, and jitter metrics (joint + Cartesian)."""
import os, sys, json
import numpy as np

import tiangong3_kinematics as T3   # sets T3_URDF via env

CSV = os.environ.get("CSV", "/home/xx/yxc/colleague_inspect_20261202/"
    "colleague_base100_deploy_20261126/colleague_base100_s10_T70_deploy_20261126/"
    "tiangong3_joint_trajectory_10.csv")
WALL_X = float(os.environ.get("WALL_X", "1.0"))   # panel plane in base frame

d = np.genfromtxt(CSV, delimiter=",", names=True)
t = d["time_s"]
cols = ["waist_yaw_joint","waist_roll_joint","waist_pitch_joint",
        "shoulder_pitch_r_joint","shoulder_roll_r_joint","shoulder_yaw_r_joint",
        "elbow_pitch_r_joint","elbow_yaw_r_joint","wrist_pitch_r_joint","wrist_roll_r_joint"]
q = np.column_stack([d[c] for c in cols])
ph = d["stand_height_target_m"]
N = len(t)
dt = float(np.median(np.diff(t)))

# --- FK: nozzle point + spray axis (wrist -z) in base frame
def fk(qrow, pz):
    p, R = T3.fk_end(T3.WAIST + T3.ARM_R, qrow, pelvis_z=pz)
    # nozzle point = wrist_roll frame origin + R_wrist @ NOZZLE_OFFSET
    pn = p + R @ np.array(T3.NOZZLE_OFFSET)
    axis = R @ np.array(T3.NOZZLE_AXIS)
    # forearm/wrist frame z-axis also useful: R[:,2]
    return pn, axis, R

P = np.zeros((N,3)); A = np.zeros((N,3)); RR = np.zeros((N,3,3))
for i in range(N):
    P[i], A[i], RR[i] = fk(q[i], ph[i])

# velocity / accel / jerk
def diffs(x):
    v = np.gradient(x, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    return v, a, j

Jv, Ja, Jj = diffs(q)
Pv, Pa, Pj = diffs(P)
Av, Aa, Aj = diffs(A)

# --- row segmentation by z plateaus during the path. Identify quasi-static-velocity
# spray rows: use nozzle z and forward motion.
# Print phase summary first
print(f"CSV {os.path.basename(CSV)}  N={N}  T={t[-1]:.3f}s  dt={dt*1000:.1f}ms")
print(f"stand height {ph.min():.3f}..{ph.max():.3f}")
print(f"nozzle x {P[:,0].min():.3f}..{P[:,0].max():.3f}  wall {WALL_X:.3f} -> "
      f"standoff {WALL_X-P[:,0].max():.3f}..{WALL_X-P[:,0].min():.3f}")
print(f"nozzle y {P[:,1].min():.3f}..{P[:,1].max():.3f}  z {P[:,2].min():.3f}..{P[:,2].max():.3f}")

# spray axis angle to wall normal (-x direction is toward wall? nozzle spray axis should point +x)
ang = np.degrees(np.arccos(np.clip(A[:,0], -1, 1)))   # axis vs +x
print(f"spray axis vs +x: {ang.min():.1f}..{ang.max():.1f} deg; "
      f"A x {A[:,0].min():.3f}..{A[:,0].max():.3f}")

# --- Find rows: during constant z phases with |vy| significant
# simple: detect intervals where |Pxyz'| > 1 cm/s
spd = np.linalg.norm(Pv, axis=1)
moving = spd > 0.01
# contiguous intervals
edges = np.flatnonzero(np.diff(moving.astype(int)) != 0) + 1
segs = np.split(np.arange(N), edges)
segs = [s for s in segs if len(s) > 5 and moving[s[0]]]
print(f"\nmoving segments: {len(segs)}")
rows = []
for s in segs:
    zmid = np.median(P[s,2]); y0, y1 = P[s[0],1], P[s[-1],1]
    length = abs(y1-y0)
    dur = t[s[-1]]-t[s[0]]
    straight_rms = 0
    rows.append(dict(i0=int(s[0]), i1=int(s[-1]), t0=float(t[s[0]]), t1=float(t[s[-1]]),
                     z=float(zmid), y0=float(y0), y1=float(y1), len=length, dur=dur,
                     speed=length/dur if dur>0 else 0,
                     xrms=float(np.std(P[s,0])), zrms=float(np.std(P[s,2]))))
    print(f"  [{s[0]:4d}:{s[-1]:4d}] t {t[s[0]]:6.2f}-{t[s[-1]]:6.2f} z={zmid:.3f} "
          f"y {y0:+.3f}->{y1:+.3f} len {length:.3f} dur {dur:5.2f} v {length/dur*100:5.2f}cm/s "
          f"xstd {np.std(P[s,0])*1000:4.1f}mm zstd {np.std(P[s,2])*1000:4.1f}mm "
          f"standoff {WALL_X-np.mean(P[s,0]):.3f}")

# --- jitter metrics on the whole trajectory and on rows only
print("\n== Jitter ==")
print(f"joint |v|max {np.abs(Jv).max():.3f} rad/s  |a|max {np.abs(Ja).max():.2f} rad/s^2 "
      f"|jerk|rms {np.sqrt(np.mean(Jj**2)):.1f} rad/s^3")
# high-frequency band energy of joint signal: residual after 5-sample moving average
def hf_resid(x, k=5):
    kk = np.ones(k)/k
    sm = np.apply_along_axis(lambda c: np.convolve(c, kk, mode='same'), 0, x)
    return x - sm
r = hf_resid(q)
print("joint HF(>~10Hz) resid rms per joint (mrad):",
      np.round(np.sqrt(np.mean(r**2, axis=0))*1000, 2))
print(f"nozzle HF resid rms (mm): {np.sqrt(np.mean(hf_resid(P)**2, axis=0))*1000}")
# zero crossings of velocity (sign flips = dithering)
sign = np.sign(Jv)
flips = np.sum(np.abs(np.diff(sign, axis=0)) > 0, axis=0)
print("velocity sign flips per joint:", flips, f"(N={N})")

# cartesian line deviation per row: fit line in z=const plane, x should be const
print("\nRow straightness (deviation from best-fit line in y-z; x const):")
for r_ in rows:
    s = np.arange(r_["i0"], r_["i1"]+1)
    yy, zz, xx = P[s,1], P[s,2], P[s,0]
    # fit z = a*y+b
    a, b = np.polyfit(yy, zz, 1)
    dz = zz - (a*yy+b)
    print(f"  row z~{r_['z']:.2f}: z-slope {a*100:+.3f} cm/m, z-dev rms {np.std(dz)*1000:5.1f}mm "
          f"max {np.abs(dz).max()*1000:5.1f}mm, x-dev rms {np.std(xx)*1000:4.1f}mm")

out = dict(csv=CSV, dt=dt, N=N, rows=rows,
           joint_vmax=float(np.abs(Jv).max()), joint_amax=float(np.abs(Ja).max()),
           joint_jerk_rms=float(np.sqrt(np.mean(Jj**2))),
           hf_joint_rms=[float(v) for v in np.sqrt(np.mean(r**2, axis=0))],
           hf_nozzle_rms=[float(v) for v in np.sqrt(np.mean(hf_resid(P)**2, axis=0))],
           standoff=[float(WALL_X-P[:,0].max()), float(WALL_X-P[:,0].min())],
           ang=[float(ang.min()), float(ang.max())])
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "out",
                                 "colleague_analysis.json"), "w"), indent=1)
np.savez(os.path.join(os.path.dirname(__file__), "..", "out", "colleague_fk.npz"),
         t=t, q=q, ph=ph, P=P, A=A)
print("\nwrote out/colleague_analysis.json + out/colleague_fk.npz")
