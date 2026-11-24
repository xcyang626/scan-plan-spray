#!/usr/bin/env python3
"""Validate a retiming profile: smooth warp, joint/leg limits, deposition map."""
import numpy as np, h5py, sys, json
from scipy.ndimage import gaussian_filter1d, map_coordinates

H5 = "/home/yang/文档/xwechat_files/wxid_17b0g8k9vrk922_b4da/msg/file/2026-11/trajectory.hdf5"
T0, T1 = 35.0, 135.0
BIN_N = 100

def load():
    with h5py.File(H5, "r") as f:
        t = f["time_s"][:]; on = f["spray_on"][:].astype(bool)
        imp = f["impact_xyz_m"][:]; tcp = f["tcp_xyz_m"][:]; ax = f["spray_axis"][:]
        q = f["work_position_rad"][:]; leg = f["leg_position_rad"][:]
        htar = f["height_target_m"][:]
    i0, i1 = np.where(on)[0][[0, -1]]
    return dict(t=t, on=on, imp=imp, tcp=tcp, ax=ax, q=q, leg=leg, htar=htar, i0=i0, i1=i1)

def smooth_speed(w, dsb, sigma_s=0.25, ramp_s=0.35, v_floor=0.006):
    nb = len(w); tc = T0 + (np.arange(nb) + 0.5) * 0.1
    v_bin = dsb / w
    v_s = gaussian_filter1d(v_bin, sigma_s / 0.1, mode="nearest")
    vt = np.arange(T0, T1 + 1e-9, 0.001)
    v = np.interp(vt, tc, v_s)
    nr = max(1, int(ramp_s / 0.001))
    r = 0.5 - 0.5 * np.cos(np.pi * np.arange(nr) / nr)
    v_start = max(v_bin[0] * 0.2, v_floor); v_end = max(v_bin[-1] * 0.2, v_floor)
    v[:nr] = v_start + (v[:nr] - v_start) * r
    v[-nr:] = v_end + (v[-nr:] - v_end) * r[::-1]
    return v, vt

def warp(v, d):
    imp = d["imp"][d["i0"]:d["i1"] + 1]
    ds = np.r_[0.0, np.linalg.norm(np.diff(imp, axis=0), axis=1)]
    vv = np.maximum(v[:-1], 0.002)
    tn = np.cumsum(ds / vv)
    tn = T0 + (tn - tn[0]) / (tn[-1] - tn[0]) * (T1 - T0)
    return tn

def retimed_q(d, tn, dt_out=0.001):
    t = d["t"]; q = d["q"]; leg = d["leg"]; htar = d["htar"]
    tout = np.arange(0.0, 170.0 + 1e-9, dt_out)
    ins = (tout >= T0) & (tout <= T1)
    told = tout.copy(); told[ins] = np.interp(tout[ins], tn, t[d["i0"]:d["i1"] + 1])
    idx = told / (t[1] - t[0])
    qn = np.stack([map_coordinates(q[:, j], [idx], order=3, mode="nearest") for j in range(8)], 1)
    ln = np.stack([map_coordinates(leg[:, j], [idx], order=3, mode="nearest") for j in range(12)], 1)
    hn = map_coordinates(htar, [idx], order=3, mode="nearest")
    return tout, qn, ln, hn

def dep_map(imp, tcp, ax, on, step=0.005, d95=0.15, d0=0.70):
    u0, u1, v0, v1 = -0.60, 0.40, 0.50, 1.75
    nu = int(round((u1 - u0) / step)) + 1; nv = int(round((v1 - v0) / step)) + 1
    U, V = np.meshgrid(u0 + step * np.arange(nu), v0 + step * np.arange(nv), indexing="ij")
    C = np.zeros_like(U)
    k = (d95 / 2) / 1.96 / d0
    for i in np.where(on)[0]:
        p = imp[i]; dd = np.linalg.norm(tcp[i] - np.array([1.45, p[1], p[2]])); sig = k * dd
        cos = max(0.0, ax[i, 0] / np.linalg.norm(ax[i]))
        peak = 1.0 / (2 * np.pi * sig * sig)
        iu = int(round((p[1] - u0) / step)); iv = int(round((p[2] - v0) / step))
        h = int(np.ceil(3.5 * sig / step))
        a0, a1 = max(0, iu - h), min(nu, iu + h + 1); c0, c1 = max(0, iv - h), min(nv, iv + h + 1)
        du = U[a0:a1, c0:c1] - p[1]; dv = V[a0:a1, c0:c1] - p[2]
        C[a0:a1, c0:c1] += peak * np.exp(-(du * du + dv * dv) / (2 * sig * sig)) * 0.001
    return U, V, C

def metrics(U, V, C, rect=(-0.475, 0.27, 0.60, 1.65)):
    u0, u1, v0, v1 = rect
    m = (U >= u0) & (U <= u1) & (V >= v0) & (V <= v1); c = C[m]; mean = c.mean(); dev = c / mean - 1
    ins = m
    return dict(min=float(dev.min()), max=float(dev.max()), cv=float(dev.std()),
                inside=float(C[ins].sum() / C.sum()))

if __name__ == "__main__":
    npz = sys.argv[1]; sig = float(sys.argv[2]); ramp = float(sys.argv[3])
    d = load(); z = np.load(npz); w = z["w"]; dsb = z["dsb"]
    V = np.array([0.25, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35]); A = np.array([0.6, 1, 1, 1, 1, 1, 1, 1])
    v, vt = smooth_speed(w, dsb, sig, ramp)
    tn = warp(v, d)
    tout, qn, ln, hn = retimed_q(d, tn)
    q100 = qn[::10]; qd = np.diff(q100, axis=0) / 0.01; qa = np.diff(qd, axis=0) / 0.01
    l100 = ln[::10]; ld = np.diff(l100, axis=0) / 0.01; la = np.diff(ld, axis=0) / 0.01
    # retimed impact for deposition (1 kHz, use original samples mapped by tn)
    ins = (tout >= T0) & (tout <= T1)
    told = tout.copy(); told[ins] = np.interp(tout[ins], tn, d["t"][d["i0"]:d["i1"] + 1])
    imp_new = np.stack([np.interp(told, d["t"], d["imp"][:, j]) for j in range(3)], 1)
    tcp_new = np.stack([np.interp(told, d["t"], d["tcp"][:, j]) for j in range(3)], 1)
    ax_new = np.stack([np.interp(told, d["t"], d["ax"][:, j]) for j in range(3)], 1)
    m_spray = (tout >= T0) & (tout <= T1)
    imp_new = imp_new[m_spray]; tcp_new = tcp_new[m_spray]; ax_new = ax_new[m_spray]
    U, Vg, C = dep_map(imp_new, tcp_new, ax_new, np.ones(len(tn), bool))
    m = metrics(U, Vg, C)
    print(json.dumps(dict(profile=npz, sigma=sig, ramp=ramp,
                          v_med=float(np.median(v)), v_min=float(v.min()), v_max=float(v.max()),
                          joint_speed_max=float(np.abs(qd).max()),
                          joint_speed_ratio=float(np.max(np.abs(qd) / V)),
                          joint_accel_max=float(np.abs(qa).max()),
                          joint_accel_ratio=float(np.max(np.abs(qa) / A)),
                          leg_speed_max=float(np.abs(ld).max()),
                          leg_accel_max=float(np.abs(la).max()),
                          pelvis_rate_max=float(np.abs(np.diff(hn) / 0.01).max()),
                          deposit=m), indent=2))
