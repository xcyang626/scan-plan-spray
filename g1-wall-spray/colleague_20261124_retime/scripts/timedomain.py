#!/usr/bin/env python3
"""Time-domain retiming: k(t) = dt_new/dt_old, smooth, capped by joint limits.

Target: straight row bins at one wall speed, everything else at original speed.
"""
import numpy as np, h5py
from scipy.ndimage import gaussian_filter1d

H5 = "/home/yang/文档/xwechat_files/wxid_17b0g8k9vrk922_b4da/msg/file/2026-11/trajectory.hdf5"
T0, T1 = 35.0, 135.0
BIN_N = 100
V_LIM = np.array([0.25, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35])
A_LIM = np.array([0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
ROW_Z = np.array([0.60, 0.75, 0.90, 1.05, 1.20, 1.35, 1.50, 1.65])

def load():
    with h5py.File(H5, "r") as f:
        t = f["time_s"][:]; on = f["spray_on"][:].astype(bool)
        imp = f["impact_xyz_m"][:]; q = f["work_position_rad"][:]
    i0, i1 = np.where(on)[0][[0, -1]]
    return dict(t=t, imp=imp, q=q, i0=i0, i1=i1)

def bins(d):
    i0, i1 = d["i0"], d["i1"]; imp = d["imp"][i0:i1 + 1]; q = d["q"][i0:i1 + 1]
    nb = (i1 - i0 + 1) // BIN_N
    ds = np.r_[0.0, np.linalg.norm(np.diff(imp, axis=0), axis=1)]
    pb = np.zeros((nb, 2)); dsb = np.zeros(nb); qdmax = np.zeros(nb); qddmax = np.zeros(nb)
    straight = np.zeros(nb, bool)
    # derivatives at 100 Hz (the 1 kHz double difference is numerical noise)
    q100 = q[::10]
    qd100 = np.gradient(q100, 0.01, axis=0)
    qdd100 = np.gradient(qd100, 0.01, axis=0)
    qdd100 = np.stack([gaussian_filter1d(qdd100[:, j], 1.0) for j in range(8)], 1)
    for b in range(nb):
        sl = slice(b * BIN_N, (b + 1) * BIN_N)
        pb[b] = imp[sl, 1:].mean(0); dsb[b] = ds[sl].sum()
        sl100 = slice(b * BIN_N // 10, (b + 1) * BIN_N // 10)
        qdmax[b] = np.max(np.abs(qd100[sl100]) / V_LIM)
        qddmax[b] = np.max(np.abs(qdd100[sl100]) / A_LIM)
        zok = abs(pb[b][1] - ROW_Z[np.abs(ROW_Z - pb[b][1]).argmin()]) < 0.003
        dy = np.diff(imp[sl, 1])
        mono = np.all(dy >= -1e-6) or np.all(dy <= 1e-6)
        straight[b] = zok and mono
    return dict(nb=nb, pb=pb, dsb=dsb, qdmax=qdmax, qddmax=qddmax, straight=straight,
                v_old=dsb / (BIN_N * 0.001))

def build_k(d, g, v_row, sigma_s=0.20, acc_safety=1.15, protect_qd=0.30):
    nb = g["nb"]; v_old = g["v_old"]
    target = np.ones(nb)
    m = g["straight"] & (g["qdmax"] < protect_qd)
    target[m] = v_old[m] / v_row
    kmin = np.maximum(g["qdmax"], acc_safety * np.sqrt(g["qddmax"]))
    k = np.maximum(target, kmin)
    sig = sigma_s / (BIN_N * 0.001)
    for _ in range(3):
        k = gaussian_filter1d(k, sig, mode="nearest")
        k = np.maximum(k, kmin)
    return k

def warp(d, g, k):
    i0, i1 = d["i0"], d["i1"]
    kk = np.repeat(k, BIN_N)
    assert len(kk) == i1 - i0 + 1
    cs = np.cumsum(kk) * 0.001
    tn = T0 + (cs - cs[0])
    return tn

if __name__ == "__main__":
    d = load(); g = bins(d)
    print(f"straight {g['straight'].sum()}/{g['nb']}  path {g['dsb'].sum():.3f} m")
    def total(v):
        return build_k(d, g, v).sum() * 0.1
    lo, hi = 0.02, 0.20
    print("T at bounds", total(lo), total(hi))
    for _ in range(60):
        mid = (lo + hi) / 2
        if total(mid) > 100: lo = mid
        else: hi = mid
    v_row = (lo + hi) / 2
    k = build_k(d, g, v_row); tn = warp(d, g, k)
    print(f"v_row {v_row:.4f}  total {tn[-1]-tn[0]:.3f}  k {k.min():.3f}-{k.max():.3f}")
    np.savez("/tmp/coll_work_20261124/kprofile.npz", k=k, v_row=v_row, dsb=g["dsb"],
             straight=g["straight"], qdmax=g["qdmax"], qddmax=g["qddmax"], v_old=g["v_old"])
