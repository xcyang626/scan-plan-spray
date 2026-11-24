#!/usr/bin/env python3
"""Retiming optimization for the colleague's fixed path.

Variables: time weight w_b (s) for each 0.1 s path bin.  The geometric path is
untouched; only how long the nozzle spends on each bin changes.

Dose model: Gaussian, D95 = 0.15 m at 0.70 m standoff, sigma ~ d, cos(theta),
mass conserving (d0/d)^2.  Deposition matrix A: dose per second of dwell.
"""
import json, os, sys
import numpy as np
import h5py
import scipy.sparse as sp
from scipy.optimize import lsq_linear
from scipy.signal import savgol_filter

H5 = "/home/yang/文档/xwechat_files/wxid_17b0g8k9vrk922_b4da/msg/file/2026-11/trajectory.hdf5"
OUT = "/tmp/coll_work_20261124"
GRID = 0.006
D95 = 0.15
D0 = 0.70
BIN_S = 0.1
V_LIM = np.array([0.25, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35])
A_LIM = np.array([0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
RECT = (-0.475, 0.27, 0.60, 1.65)

def load():
    with h5py.File(H5, "r") as f:
        t = f["time_s"][:]
        on = f["spray_on"][:].astype(bool)
        imp = f["impact_xyz_m"][:]
        tcp = f["tcp_xyz_m"][:]
        ax = f["spray_axis"][:]
        q = f["work_position_rad"][:]
    i0, i1 = np.where(on)[0][[0, -1]]
    sl = slice(i0, i1 + 1)
    return dict(t=t[sl] - t[i0], imp=imp[sl], tcp=tcp[sl], ax=ax[sl], q=q[sl], i0=i0, i1=i1, tfull=t, qfull=q)

def build(d, scale=1.0, outside_weight=0.5):
    imp, tcp, ax, q, t = d["imp"], d["tcp"], d["ax"], d["q"], d["t"]
    n = len(t)
    nb = int(round((t[-1] - t[0]) / BIN_S))
    binof = np.minimum((np.arange(n) / (BIN_S * 1000)).astype(int), nb - 1)
    # per-bin geometry
    pb = np.zeros((nb, 2)); db = np.zeros(nb); cb = np.zeros(nb); tb = np.zeros((nb, 2))
    dsb = np.zeros(nb); qdmax = np.zeros(nb); qddmax = np.zeros(nb)
    ds = np.r_[0.0, np.linalg.norm(np.diff(imp, axis=0), axis=1)]
    standoff = np.linalg.norm(imp - tcp, axis=1)
    cosv = np.clip(ax[:, 0] / np.linalg.norm(ax, axis=1), 0, 1)
    qd = np.gradient(q, t, axis=0)
    qdd = np.stack([savgol_filter(q[:, j], 101, 2, deriv=2, delta=0.001) for j in range(8)], 1)
    for b in range(nb):
        m = binof == b
        pb[b] = imp[m, 1:].mean(0)
        db[b] = standoff[m].mean(); cb[b] = cosv[m].mean(); tb[b] = np.array([ax[m, 1].mean(), ax[m, 2].mean()])
        dsb[b] = ds[m].sum()
        qdmax[b] = np.max(np.abs(qd[m]) / V_LIM)
        qddmax[b] = np.max(np.abs(qdd[m]) / A_LIM)
    # grid
    u0, u1, v0, v1 = -0.66, 0.46, 0.46, 1.80
    nu = int(round((u1 - u0) / GRID)) + 1; nv = int(round((v1 - v0) / GRID)) + 1
    U, V = np.meshgrid(u0 + GRID * np.arange(nu), v0 + GRID * np.arange(nv), indexing="ij")
    k = (D95 / 2) / 1.96 / D0
    rows = []; cols = []; vals = []
    cell_area = GRID * GRID
    for b in range(nb):
        sig = k * db[b]
        # projected footprint: ellipse stretched along the in-plane tilt direction
        e_t = np.array([tb[b][0], tb[b][1]])
        nrm = np.linalg.norm(e_t)
        if nrm < 1e-6:
            e_t = np.array([0.0, 1.0])
        else:
            e_t = e_t / nrm
        e_p = np.array([-e_t[1], e_t[0]])
        sig_par = sig / max(cb[b], 1e-3)
        peak = 1.0 / (2 * np.pi * sig * sig_par)
        iu = int(round((pb[b][0] - u0) / GRID)); iv = int(round((pb[b][1] - v0) / GRID))
        h = int(np.ceil(3.5 * sig_par / GRID))
        a0, a1 = max(0, iu - h), min(nu, iu + h + 1); c0, c1 = max(0, iv - h), min(nv, iv + h + 1)
        du = U[a0:a1, c0:c1] - pb[b][0]; dv = V[a0:a1, c0:c1] - pb[b][1]
        rp = du * e_t[0] + dv * e_t[1]; rq = du * e_p[0] + dv * e_p[1]
        patch = peak * np.exp(-(rp * rp) / (2 * sig_par * sig_par) - (rq * rq) / (2 * sig * sig))
        ii, jj = np.meshgrid(np.arange(a0, a1), np.arange(c0, c1), indexing="ij")
        rows.append((ii * nv + jj).ravel()); cols.append(np.full(ii.size, b)); vals.append(patch.ravel())
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(nu * nv, nb))
    Uf = U.ravel(); Vf = V.ravel()
    inside = (Uf >= RECT[0]) & (Uf <= RECT[1]) & (Vf >= RECT[2]) & (Vf <= RECT[3])
    # column mass check (per second)
    mass = np.asarray(A.sum(0)).ravel() * cell_area
    print(f"bin mass/s median {np.median(mass):.4f} range {mass.min():.4f}-{mass.max():.4f}")
    return dict(A=A, U=U, V=V, inside=inside, nb=nb, pb=pb, db=db, cb=cb, tb=tb, dsb=dsb,
                qdmax=qdmax, qddmax=qddmax, t=t, q=q, imp=imp, tcp=tcp, ax=ax,
                binof=binof, cell_area=cell_area, dU=GRID)

def metrics(U, V, C, rect=RECT, border=0.0):
    u0, u1, v0, v1 = rect
    m = (U >= u0 + border) & (U <= u1 - border) & (V >= v0 + border) & (V <= v1 - border)
    c = C[m]; mean = c.mean(); dev = c / mean - 1.0
    ins = (U >= u0) & (U <= u1) & (V >= v0) & (V <= v1)
    return dict(min=dev.min(), max=dev.max(), cv=dev.std(),
                p01=np.percentile(dev, 1), p99=np.percentile(dev, 99),
                inside=C[ins].sum() / C.sum())

def field_from_w(g, w, rect=RECT):
    C = (g["A"] @ w).reshape(g["U"].shape)
    return C

def main():
    d = load()
    print("spray samples", len(d["t"]), "duration", d["t"][-1])
    g = build(d)
    nb = g["nb"]
    area = (RECT[1] - RECT[0]) * (RECT[3] - RECT[2])
    total_mass = 100.0 * 1.0  # Q=1, 100 s
    h = total_mass / area
    # current field (1 kHz samples, uniform 1 ms)
    Ccur = field_from_w(g, np.full(nb, BIN_S))
    mcur = metrics(g["U"], g["V"], Ccur)
    print(f"CURRENT  mean {Ccur.mean():.2f}  min {mcur['min']*100:+.1f}% max {mcur['max']*100:+.1f}% "
          f"CV {mcur['cv']:.3f} inside {mcur['inside']*100:.1f}%  (grid {GRID*1000:.0f}mm)")

    # bounds
    wmin = BIN_S * np.maximum(g["qdmax"], 0.5 * np.sqrt(g["qddmax"]))
    wmin = np.maximum(wmin, g["dsb"] / 0.25)          # hard speed cap 0.25 m/s
    wmax = np.maximum(wmin, g["dsb"] / 0.02)          # min speed 0.02 m/s
    wmax = np.minimum(wmax, 3 * BIN_S)
    print(f"bounds: wmin {wmin.min():.3f}-{wmin.max():.3f}  (sum {wmin.sum():.1f}s)  wmax max {wmax.max():.3f}")
    # objective rows: inside target h, outside target 0
    din = g["inside"]
    win = np.where(din, 1.0, 0.5)
    rows_list = [g["A"]]
    for b in range(nb):
        pass
    # smoothness (first difference) and time constraint
    Dm = sp.diags([-np.ones(nb - 1), np.ones(nb - 1)], [0, 1], shape=(nb - 1, nb))
    D2 = sp.diags([np.ones(nb - 2), -2 * np.ones(nb - 2), np.ones(nb - 2)], [0, 1, 2], shape=(nb - 2, nb))
    mu = 3.0; mu2 = 30.0
    trow = sp.csr_matrix(np.ones((1, nb)) / 1000.0)  # weight
    target = np.concatenate([np.where(din, h, 0.0), np.zeros(nb - 1), np.zeros(nb - 2), [100.0 / 1000.0]])
    Aw = sp.vstack([sp.diags(win) @ g["A"], mu * Dm, mu2 * D2, 1e4 * trow]).tocsr()
    bvec = target
    print(f"A {Aw.shape} nnz {Aw.nnz}")
    res = lsq_linear(Aw, bvec, bounds=(wmin, wmax), method="trf", lsq_solver="lsmr",
                     lsmr_tol="auto", verbose=1, max_iter=800)
    w = res.x
    print("solve", res.status, res.message, "cost", res.cost, "sum w", w.sum())
    Copt = field_from_w(g, w)
    mopt = metrics(g["U"], g["V"], Copt)
    print(f"OPT      min {mopt['min']*100:+.1f}% max {mopt['max']*100:+.1f}% CV {mopt['cv']:.3f} "
          f"inside {mopt['inside']*100:.1f}%")
    print(f"speed: median {np.median(g['dsb']/w):.4f} min {(g['dsb']/w).min():.4f} max {(g['dsb']/w).max():.4f}")
    np.savez(f"{OUT}/opt1.npz", w=w, wmin=wmin, wmax=wmax, dsb=g["dsb"], pb=g["pb"], db=g["db"],
             cb=g["cb"], Ccur=Ccur, Copt=Copt, U=g["U"], V=g["V"], inside=g["inside"])

if __name__ == "__main__":
    main()
