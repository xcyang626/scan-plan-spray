# -*- coding: utf-8 -*-
"""Scan the reachable wall region at base 1.0 m, standoff 0.43 m, with an
oblique spray (alpha >= 60 deg to the wall plane, i.e. <=30 deg from normal).

Wall point p_w=(1, y, z); nozzle p = p_w - a*d; a tilted outward from the panel
centre (y_c, z_c) so the gun stays more central while the spray hits the edge.
"""
import argparse
import json
import os

import numpy as np

import ik2

D = 0.43
THETA = np.radians(30.0)          # 30 deg from normal = 60 deg to wall plane
Y_C, Z_C = -0.315, 1.1775


def solve_point(y, z, pz, theta=THETA):
    uy, uz = y - Y_C, z - Z_C
    n = np.hypot(uy, uz)
    if n < 1e-6:
        uy, uz = 0.0, 0.0
    else:
        uy, uz = uy / n, uz / n
    a = np.array([np.cos(theta), np.sin(theta) * uy, np.sin(theta) * uz])
    p = np.array([1.0, y, z]) - a * D
    lo = ik2.LO.copy(); hi = ik2.HI.copy()
    lo[1:3] = -np.radians(10); hi[1:3] = np.radians(10)
    lo[0] = max(lo[0], -np.radians(60)); hi[0] = min(hi[0], np.radians(60))
    hi[4] = min(hi[4], 0.30)
    seed = np.array([0, 0, 0, -1.5, 0.1, 0, -0.3, 0, 0.3, 0.0])
    best = None
    for s in (seed, np.array([0.3, 0, 0, -1.8, -0.2, 0, -0.2, 0, 0.4, 0]),
              np.array([-0.3, 0, 0, -1.2, 0.2, 0, -0.5, 0, 0.2, 0])):
        q, e, ae = ik2.solve(p, pz, np.array([-0.075, 0., -0.14]), s,
                             axis_t=a, roll_ref=(0, 0, 1), lo=lo, hi=hi,
                             iters=120, w_roll=0.03, w_null=0.0, w_ref=0.0)
        m = ik2.margin(q, lo, hi)
        score = e + 0.0005 * ae - 0.001 * min(m, 0.05)
        if best is None or score < best[0]:
            best = (score, q, e, ae, m)
    return best[2], best[3], best[4], best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.10)
    ap.add_argument("--y0", type=float, default=-0.90)
    ap.add_argument("--y1", type=float, default=0.50)
    ap.add_argument("--z0", type=float, default=0.50)
    ap.add_argument("--z1", type=float, default=1.70)
    ap.add_argument("--out", default="out/wall_scan.json")
    a = ap.parse_args()
    ys = np.arange(a.y0, a.y1 + 1e-9, a.step)
    zs = np.arange(a.z0, a.z1 + 1e-9, a.step)
    pzs = [0.695, 0.73, 0.77, 0.81, 0.85]
    grid = np.zeros((len(zs), len(ys)))
    qs = {}
    for j, z in enumerate(zs):
        for i, y in enumerate(ys):
            best = None
            for pz in pzs:
                e, ae, m, q = solve_point(y, z, pz)
                if e < 2e-4 and ae < 0.5 and m > 0.005:
                    score = -m
                    if best is None or score < best[0]:
                        best = (score, pz, q, e, ae, m)
            if best is not None:
                grid[j, i] = 1.0
                qs[f"{y:.3f},{z:.3f}"] = dict(pz=best[1], q=best[2].tolist(),
                                              err=best[3], ang=best[4], margin=best[5])
        print(f"z={z:.2f}: {int(grid[j].sum())}/{len(ys)} feasible")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(ys=ys.tolist(), zs=zs.tolist(), grid=grid.tolist(),
                   theta_deg=30.0, d=D, points=qs), open(a.out, "w"), indent=1)
    print("wrote", a.out)
    # print a compact map
    for j in range(len(zs) - 1, -1, -1):
        print(f"{zs[j]:.2f} " + "".join("#" if v else "." for v in grid[j]))


if __name__ == "__main__":
    main()
