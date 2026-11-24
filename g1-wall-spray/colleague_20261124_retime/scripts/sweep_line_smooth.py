#!/usr/bin/env python3
"""Smooth the line-optimized weights and measure 2D line flatness + joint accel."""
import sys, numpy as np
from scipy.ndimage import gaussian_filter1d
import validate as V, timedomain as TD

tag = sys.argv[1]
z = np.load(f'/tmp/line_w_{tag}.npz'); w0 = z['w']
D = V.load()
rows = [0.60, 0.75, 0.90, 1.05, 1.20, 1.35, 1.50, 1.65]
Vlim = np.array([0.25, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35])
Alim = np.array([0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
for sig in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80]:
    w = gaussian_filter1d(w0, sig / 0.1, mode="nearest")
    w = w / w.sum() * 100.0
    k = w / 0.1
    tn = TD.warp(D, dict(i0=D['i0'], i1=D['i1']), k)
    tout, qn, ln, hn = V.retimed_q(D, tn)
    q100 = qn[::10]; qd = np.diff(q100, axis=0) / 0.01; qa = np.diff(qd, axis=0) / 0.01
    l100 = ln[::10]; ld = np.diff(l100, axis=0) / 0.01; la = np.diff(ld, axis=0) / 0.01
    ins = (tout >= 35) & (tout <= 135); told = tout.copy()
    told[ins] = np.interp(tout[ins], tn, D['t'][D['i0']:D['i1'] + 1])
    imp = np.stack([V.map_coordinates(D['imp'][:, j], [told / 0.001], order=3, mode='nearest') for j in range(3)], 1)[ins]
    tcp = np.stack([V.map_coordinates(D['tcp'][:, j], [told / 0.001], order=3, mode='nearest') for j in range(3)], 1)[ins]
    ax = np.stack([V.map_coordinates(D['ax'][:, j], [told / 0.001], order=3, mode='nearest') for j in range(3)], 1)[ins]
    U, Vg, C = V.dep_map(imp, tcp, ax, np.ones(len(imp), bool))
    worst = worst_mid = 0
    for zr in rows:
        iv = np.argmin(np.abs(Vg[0, :] - zr))
        for inset, key in [(0.0, "full"), (0.04, "mid")]:
            m = (U[:, 0] >= -0.475 + inset) & (U[:, 0] <= 0.27 - inset)
            line = C[m, iv]; dev = line / line.mean() - 1
            ww = np.abs(dev).max()
            if key == "full": worst = max(worst, ww)
            else: worst_mid = max(worst_mid, ww)
    print(f"sig {sig:.2f}: sum {w.sum():.2f} |qd|max {np.abs(qd).max():.3f} "
          f"qdratio {np.max(np.abs(qd)/Vlim):.2f} |qa|max {np.abs(qa).max():.2f} "
          f"qaratio {np.max(np.abs(qa)/Alim):.2f} legqa {np.abs(la).max():.1f} "
          f"line full {worst*100:.1f}% mid-4cm {worst_mid*100:.1f}%")
