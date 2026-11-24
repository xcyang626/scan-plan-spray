#!/usr/bin/env python3
"""Smooth the feasible per-bin target speed into a C1 time warp with joint caps."""
import numpy as np, h5py
from scipy.ndimage import gaussian_filter1d
import timedomain as TD
import validate as V

D = V.load(); G = TD.bins(D)
w_target = np.load("/tmp/coll_work_20261124/profile.npz")["w"]
v_target = G["dsb"] / w_target
kmin = np.maximum(G["qdmax"], 1.0 * np.sqrt(G["qddmax"]))  # will be scaled by safety below
k_raw = G["v_old"] / v_target

def build(scale, sigma_s, acc_safety, extra_slow=0.0):
    km = kmin.copy()
    km = np.maximum(G["qdmax"], acc_safety * np.sqrt(G["qddmax"]))
    sig = sigma_s / 0.1
    k = scale * k_raw
    for _ in range(4):
        k = gaussian_filter1d(k, sig, mode="nearest")
        k = np.maximum(k, km)
    return k

def total(scale, sigma_s, acc_safety):
    return build(scale, sigma_s, acc_safety).sum() * 0.1

for safety in [1.0, 1.15, 1.3]:
    lo, hi = 0.5, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if total(mid, 0.2, safety) > 100: hi = mid
        else: lo = mid
    scale = (lo + hi) / 2
    k = build(scale, 0.2, safety)
    tn = TD.warp(D, dict(i0=D["i0"], i1=D["i1"]), k)
    tout, qn, ln, hn = V.retimed_q(D, tn)
    q100 = qn[::10]; qd = np.diff(q100, axis=0) / 0.01; qa = np.diff(qd, axis=0) / 0.01
    ins = (tout >= 35) & (tout <= 135); told = tout.copy(); told[ins] = np.interp(tout[ins], tn, D["t"][D["i0"]:D["i1"] + 1])
    imp = np.stack([np.interp(told, D["t"], D["imp"][:, j]) for j in range(3)], 1)
    tcp = np.stack([np.interp(told, D["t"], D["tcp"][:, j]) for j in range(3)], 1)
    ax = np.stack([np.interp(told, D["t"], D["ax"][:, j]) for j in range(3)], 1)
    U, Vg, C = V.dep_map(imp[ins], tcp[ins], ax[ins], np.ones(ins.sum(), bool))
    m = V.metrics(U, Vg, C)
    print(f"safety {safety:.2f} scale {scale:.3f} k {k.min():.3f}-{k.max():.3f} |qd| {np.abs(qd).max():.3f} "
          f"|qa| {np.abs(qa).max():.2f} CV {m['cv']:.4f} min {m['min']*100:+.1f}% max {m['max']*100:+.1f}% inside {m['inside']*100:.1f}%")
    np.savez(f"/tmp/coll_work_20261124/k_smooth_{safety}.npz", k=k, scale=scale, safety=safety)
