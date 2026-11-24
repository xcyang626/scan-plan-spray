#!/usr/bin/env python3
"""Per-row line flatness optimization (1D lines at the 8 row heights)."""
import numpy as np, scipy.sparse as sp
from scipy.optimize import minimize
from retime import load, build, BIN_S

d = load(); g = build(d)
nb = g["nb"]; dsb = g["dsb"]; pb = g["pb"]; db = g["db"]; cb = g["cb"]; tb = g["tb"]
rows = np.array([0.60, 0.75, 0.90, 1.05, 1.20, 1.35, 1.50, 1.65])
Y = np.arange(-0.50, 0.30 + 1e-9, 0.002)
ny = len(Y)
k = (0.15 / 2) / 1.96 / 0.70

def build_line_A():
    A = sp.lil_matrix((len(rows) * ny, nb))
    for b in range(nb):
        sig = k * db[b]
        e_t = np.array(tb[b], float); nrm = np.linalg.norm(e_t)
        e_t = np.array([0.0, 1.0]) if nrm < 1e-9 else e_t / nrm
        e_p = np.array([-e_t[1], e_t[0]])
        sig_par = sig / max(cb[b], 1e-3)
        peak = 1.0 / (2 * np.pi * sig * sig_par)
        for r, zr in enumerate(rows):
            dy = Y - pb[b, 0]; dz = zr - pb[b, 1]
            rp = dy * e_t[0] + dz * e_t[1]; rq = dy * e_p[0] + dz * e_p[1]
            val = peak * np.exp(-rp * rp / (2 * sig_par * sig_par) - rq * rq / (2 * sig * sig))
            A[r * ny:(r + 1) * ny, b] = val[:, None]
    return A.tocsr()

A = build_line_A()
print("A", A.shape, "nnz", A.nnz)

def solve(V, Al, tag, mu=0.3, mu2=3.0):
    qdmax = np.zeros(nb); qddmax = np.zeros(nb)
    # per-bin max from the geometry (reuse g's joint caps)
    qdmax = g["qdmax"]; qddmax = g["qddmax"]
    wmin = np.maximum.reduce([BIN_S * qdmax, BIN_S * np.sqrt(qddmax) * 0.8, dsb / 0.25])
    # V/Al scaling relative to the colleague's limits
    wmin = wmin  # qdmax already normalized to 0.25/0.35; keep for reference
    # recompute caps for this limit set is not available from g; use a scale factor
    wmin = np.maximum(BIN_S * g["qdmax"] * (0.35 / V), BIN_S * np.sqrt(g["qddmax"]) * 0.8 * np.sqrt(1.0 / Al), dsb / 0.25)
    wmax = np.maximum(wmin, dsb / 0.02); wmax = np.minimum(wmax, 0.3)
    D1 = sp.diags([-np.ones(nb - 1), np.ones(nb - 1)], [0, 1], shape=(nb - 1, nb))
    D2 = sp.diags([np.ones(nb - 2), -2 * np.ones(nb - 2), np.ones(nb - 2)], [0, 1, 2], shape=(nb - 2, nb))
    w0 = np.full(nb, 0.1)
    h = float((A @ w0).mean())
    b = np.full(A.shape[0], h)
    AtA = A.T @ A; Atb = A.T @ b
    D1tD1 = D1.T @ D1; D2tD2 = D2.T @ D2
    def fg(x):
        r = A @ x - b
        f = r @ r + mu * np.sum((D1 @ x) ** 2) + mu2 * np.sum((D2 @ x) ** 2) + 1e8 * (x.sum() - 100.0) ** 2
        grad = 2 * (AtA @ x - Atb) + 2 * mu * (D1tD1 @ x) + 2 * mu2 * (D2tD2 @ x) + 2e8 * (x.sum() - 100.0)
        return f, grad
    x0 = np.clip(w0, wmin, wmax)
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=list(zip(wmin, wmax)),
                   options=dict(maxiter=5000, maxls=80, ftol=1e-15, gtol=1e-11))
    w = res.x
    C = (A @ w).reshape(len(rows), ny)
    print(f"\n[{tag}] sum {w.sum():.3f}  w {w.min():.3f}-{w.max():.3f}  {res.message[:40]}")
    worst_full = worst_mid = 0
    for r, zr in enumerate(rows[::-1]):
        rr = len(rows) - 1 - r
        line = C[rr]
        mfull = (Y >= -0.475) & (Y <= 0.27)
        mmid = (Y >= -0.42) & (Y <= 0.22)
        df = line[mfull] / line[mfull].mean() - 1
        dm = line[mmid] / line[mmid].mean() - 1
        worst_full = max(worst_full, np.abs(df).max()); worst_mid = max(worst_mid, np.abs(dm).max())
        print(f"  z={zr:.2f}: full max|dev| {np.abs(df).max()*100:5.1f}%  CV {df.std():.3f} | mid max|dev| {np.abs(dm).max()*100:5.1f}%")
    print(f"  WORST full {worst_full*100:.1f}%  mid {worst_mid*100:.1f}%")
    np.savez(f"/tmp/line_w_{tag}.npz", w=w, wmin=wmin, wmax=wmax)

solve(0.35, 1.0, "colleague")
solve(0.90, 4.0, "realT3")
solve(10.0, 100.0, "nofeaslimit")
