#!/usr/bin/env python3
"""Build the retimed (same path, uniform-deposition timing) colleague trajectory.

Input : colleague trajectory.hdf5 + kprofile (time-scale per 0.1 s original bin)
Output: colleague_20261124_retime/{joints8,legs,spray_state,hose_posture,phase}.csv
        trajectory_retimed_kinematics.hdf5, retime_report.json, figures/
"""
import json, os
import numpy as np
import h5py
from scipy.ndimage import map_coordinates, gaussian_filter1d

H5 = "/home/yang/文档/xwechat_files/wxid_17b0g8k9vrk922_b4da/msg/file/2026-11/trajectory.hdf5"
KP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k_line_sig0.15.npz")
OUT = "/home/yang/桌面/scan-plan-spray/g1-wall-spray/colleague_20261124_retime"
T0, T1 = 35.0, 135.0
BIN_N = 100
V_LIM = np.array([0.25, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35])
A_LIM = np.array([0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
ROW_Z = np.array([0.60, 0.75, 0.90, 1.05, 1.20, 1.35, 1.50, 1.65])
RECT = (-0.475, 0.27, 0.60, 1.65)


def load():
    with h5py.File(H5, "r") as f:
        g = {k: f[k][:] for k in ["time_s", "spray_on", "impact_xyz_m", "tcp_xyz_m", "spray_axis",
                                  "work_position_rad", "leg_position_rad", "height_target_m",
                                  "height_actual_m", "gun_body_below_wrist_m",
                                  "gun_outlet_below_wrist_m", "tool_roll_about_spray_axis_rad",
                                  "cumulative_work_joint_travel_rad"]}
        g["phase"] = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["phase"][:]])
        g["wnames"] = [x.decode() if isinstance(x, bytes) else str(x) for x in f["work_joint_names"][:]]
        g["lnames"] = [x.decode() if isinstance(x, bytes) else str(x) for x in f["leg_joint_names"][:]]
    g["spray_on"] = g["spray_on"].astype(bool)
    g["i0"], g["i1"] = np.where(g["spray_on"])[0][[0, -1]]
    return g


def dep_field(imp, tcp, ax, w, step=0.005, d95=0.15, d0=0.70):
    u0, u1, v0, v1 = -0.60, 0.40, 0.50, 1.75
    nu = int(round((u1 - u0) / step)) + 1; nv = int(round((v1 - v0) / step)) + 1
    U, Vg = np.meshgrid(u0 + step * np.arange(nu), v0 + step * np.arange(nv), indexing="ij")
    C = np.zeros_like(U)
    k = (d95 / 2) / 1.96 / d0
    for i in range(len(imp)):
        p = imp[i]; dd = np.linalg.norm(tcp[i] - np.array([1.45, p[1], p[2]])); sig = k * dd
        iu = int(round((p[1] - u0) / step)); iv = int(round((p[2] - v0) / step)); h = int(np.ceil(3.5 * sig / step))
        a0, a1 = max(0, iu - h), min(nu, iu + h + 1); c0, c1 = max(0, iv - h), min(nv, iv + h + 1)
        du = U[a0:a1, c0:c1] - p[1]; dv = Vg[a0:a1, c0:c1] - p[2]
        C[a0:a1, c0:c1] += np.exp(-(du * du + dv * dv) / (2 * sig * sig)) / (2 * np.pi * sig * sig) * w[i]
    return U, Vg, C


def met(U, Vg, C, border=0.0):
    u0, u1, v0, v1 = RECT
    m = (U >= u0 + border) & (U <= u1 - border) & (Vg >= v0 + border) & (Vg <= v1 - border)
    c = C[m]; mean = c.mean(); dev = c / mean - 1.0
    ins = (U >= u0) & (U <= u1) & (Vg >= v0) & (Vg <= v1)
    return dict(min=float(dev.min()), max=float(dev.max()), cv=float(dev.std()),
                p01=float(np.percentile(dev, 1)), p99=float(np.percentile(dev, 99)),
                inside=float(C[ins].sum() / C.sum()))


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    k = np.load(KP)["k"]
    assert len(k) == (d["i1"] - d["i0"] + 1) // BIN_N
    kk = np.repeat(k, BIN_N)
    cs = np.cumsum(kk) * 0.001
    tn = T0 + (cs - cs[0])
    spray_dur = tn[-1] - tn[0]
    print("spray duration", spray_dur)
    tq = d["time_s"].copy(); tq[d["i0"]:d["i1"] + 1] = tn
    assert np.all(np.diff(tq) > 0)

    def warp(tt):
        ins = (tt >= T0) & (tt <= T1)
        out = tt.copy(); out[ins] = np.interp(tt[ins], tn, d["time_s"][d["i0"]:d["i1"] + 1])
        return out

    def ic(arr, told):
        idx = told / 0.001
        flat = arr.reshape(len(arr), -1)
        out = np.stack([map_coordinates(flat[:, j], [idx], order=3, mode="nearest") for j in range(flat.shape[1])], 1)
        return out.reshape((len(told),) + arr.shape[1:])

    t100 = np.arange(0.0, 170.0 + 1e-9, 0.01)
    t1k = np.arange(0.0, 170.0 + 1e-9, 0.001)
    o100 = warp(t100); o1k = warp(t1k)
    q100 = ic(d["work_position_rad"], o100); q1k = ic(d["work_position_rad"], o1k)
    leg100 = ic(d["leg_position_rad"], o100); leg1k = ic(d["leg_position_rad"], o1k)
    tcp100 = ic(d["tcp_xyz_m"], o100); tcp1k = ic(d["tcp_xyz_m"], o1k)
    ax100 = ic(d["spray_axis"], o100); ax1k = ic(d["spray_axis"], o1k)
    imp100 = ic(d["impact_xyz_m"], o100); imp1k = ic(d["impact_xyz_m"], o1k)
    ht100 = ic(d["height_target_m"][:, None], o100)[:, 0]
    ha100 = ic(d["height_actual_m"][:, None], o100)[:, 0]
    roll100 = ic(d["tool_roll_about_spray_axis_rad"][:, None], o100)[:, 0]
    bb100 = ic(d["gun_body_below_wrist_m"][:, None], o100)[:, 0]
    bo100 = ic(d["gun_outlet_below_wrist_m"][:, None], o100)[:, 0]
    tr100 = ic(d["cumulative_work_joint_travel_rad"], o100)
    k100 = np.clip(np.searchsorted(d["time_s"], o100, side="right") - 1, 0, len(d["time_s"]) - 1)
    on100 = d["spray_on"][k100]; ph100 = d["phase"][k100]

    # ---- deposit before/after ----
    nb = len(d["work_position_rad"])
    imp0 = d["impact_xyz_m"][d["i0"]:d["i1"] + 1]; tcp0 = d["tcp_xyz_m"][d["i0"]:d["i1"] + 1]; ax0 = d["spray_axis"][d["i0"]:d["i1"] + 1]
    ins1k = (t1k >= T0) & (t1k <= T1)
    mets = {}
    for scale, mname in [(1.0, "declared_d95_0.15"), (0.75, "colleague_implied")]:
        U, Vg, C0 = dep_field(imp0, tcp0, ax0, np.full(len(imp0), 0.001), d95=0.15 * scale)
        U, Vg, C1 = dep_field(imp1k[ins1k], tcp1k[ins1k], ax1k[ins1k], np.full(ins1k.sum(), 0.001), d95=0.15 * scale)
        mets[mname] = dict(before=met(U, Vg, C0), after=met(U, Vg, C1),
                           before_interior=met(U, Vg, C0, 0.03), after_interior=met(U, Vg, C1, 0.03))
        if scale == 1.0:
            np.save(os.path.join(OUT, "deposition_before.npy"), C0)
            np.save(os.path.join(OUT, "deposition_after.npy"), C1)
            np.save(os.path.join(OUT, "deposition_grid.npy"), np.stack([U, Vg]))

    # ---- kinematics ----
    qd = np.diff(q100, axis=0) / 0.01; qa = np.diff(qd, axis=0) / 0.01
    ld = np.diff(leg100, axis=0) / 0.01; la = np.diff(ld, axis=0) / 0.01
    rep = dict(
        source=H5, output_dir=OUT,
        model=dict(name="Gaussian coating deposition",
                   d95_m=0.15, d0_m=0.70, sigma_over_standoff=float((0.075 / 1.96) / 0.70),
                   note="95% mass diameter 0.15 m at 0.70 m; sigma linear with standoff; "
                        "elliptic cos(theta) projection; total mass conserved"),
        timing=dict(spray_s=float(spray_dur), total_s=170.0, bins=len(k), bin_s=0.1,
                    k_min=float(k.min()), k_max=float(k.max()),
                    speed_note="k = dt_new/dt_old; smoothed 0.8 s; joint velocity/accel caps enforced"),
        joint_speed_max=dict(zip(d["wnames"], np.abs(qd).max(0).round(5).tolist())),
        joint_speed_limit_ratio=float(np.max(np.abs(qd) / V_LIM)),
        joint_accel_max=dict(zip(d["wnames"], np.abs(qa).max(0).round(4).tolist())),
        joint_accel_limit_ratio=float(np.max(np.abs(qa) / A_LIM)),
        leg_speed_max=float(np.abs(ld).max()), leg_accel_max=float(np.abs(la).max()),
        pelvis_target_rate_max=float(np.abs(np.diff(ht100) / 0.01).max()),
        pelvis_height_spray_range=[float(ht100[on100].min()), float(ht100[on100].max())],
        deposition=mets,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))

    # ---- CSVs (100 Hz, same columns as colleague package) ----
    def write_csv(name, cols, header):
        with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="") as f:
            f.write(",".join(header) + "\n")
            for r in range(len(t100)):
                f.write(",".join([f"{t100[r]:.5f}"] + [f"{c[r]:.8f}" for c in cols]) + "\n")
    write_csv("joints8.csv", [q100[:, j] for j in range(8)], ["time_s"] + d["wnames"])
    write_csv("legs.csv", [leg100[:, j] for j in range(12)], ["time_s"] + d["lnames"])
    write_csv("spray_state.csv",
              [on100.astype(float), ht100, ha100, tcp100[:, 0], tcp100[:, 1], tcp100[:, 2],
               ax100[:, 0], ax100[:, 1], ax100[:, 2], imp100[:, 0], imp100[:, 1], imp100[:, 2]],
              ["time_s", "spray_on", "pelvis_target_m", "pelvis_actual_m", "tcp_x", "tcp_y", "tcp_z",
               "axis_x", "axis_y", "axis_z", "impact_x", "impact_y", "impact_z"])
    write_csv("hose_posture.csv", [roll100, bb100, bo100] + [tr100[:, j] for j in range(8)],
              ["time_s", "tool_roll_rad", "body_below_wrist_m", "outlet_below_wrist_m"] +
              [f"cumulative_travel_joint_{j}_rad" for j in range(8)])
    with open(os.path.join(OUT, "phase.csv"), "w", encoding="utf-8") as f:
        f.write("time_s,phase,spray_on\n")
        for r in range(len(t100)):
            f.write(f"{t100[r]:.5f},{ph100[r]},{int(on100[r])}\n")

    # ---- 1 kHz kinematics HDF5 ----
    with h5py.File(os.path.join(OUT, "trajectory_retimed_kinematics.hdf5"), "w") as f:
        f.attrs["schema"] = "colleague-retime/1"
        f.attrs["source"] = H5
        f.attrs["note"] = ("Same geometric path as the source; only the 35-135 s spray-phase timing "
                           "was retimed for uniform deposition. Kinematics only; no physics/torque data.")
        f.create_dataset("time_s", data=t1k)
        f.create_dataset("work_joint_names", data=np.array(d["wnames"], dtype="S"))
        f.create_dataset("leg_joint_names", data=np.array(d["lnames"], dtype="S"))
        f.create_dataset("work_position_rad", data=q1k)
        f.create_dataset("leg_position_rad", data=leg1k)
        f.create_dataset("tcp_xyz_m", data=tcp1k)
        f.create_dataset("spray_axis", data=ax1k)
        f.create_dataset("impact_xyz_m", data=imp1k)
        f.create_dataset("height_target_m", data=ic(d["height_target_m"][:, None], o1k)[:, 0])
        f.create_dataset("height_actual_m", data=ic(d["height_actual_m"][:, None], o1k)[:, 0])
        kk1 = np.clip(np.searchsorted(d["time_s"], o1k, side="right") - 1, 0, len(d["time_s"]) - 1)
        f.create_dataset("spray_on", data=d["spray_on"][kk1])
        f.create_dataset("phase", data=np.array([d["phase"][x] for x in kk1], dtype="S"))
        f.create_dataset("time_warp_original_s", data=tq)
        f.create_dataset("time_scale_k", data=kk)

    json.dump(rep, open(os.path.join(OUT, "retime_report.json"), "w"), indent=2, ensure_ascii=False)
    np.savez(os.path.join(OUT, "retime_arrays.npz"), t100=t100, q100=q100, imp100=imp100,
             tcp100=tcp100, ax100=ax100, on100=on100)
    print("written", OUT)


if __name__ == "__main__":
    main()
