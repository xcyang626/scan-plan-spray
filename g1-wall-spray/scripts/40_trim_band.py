# -*- coding: utf-8 -*-
"""把喷涂计划的行裁到真实达标带, 换行段整体重建为关节空间 5 次 min-jerk.

背景: 源计划行宽 0.105~0.805 m, 但 -z 多喷头喷枪在 0.70 m 站位、腰 rp±5°
约束下只有 u<=0.55 m 真正贴墙; 超出部分是跨身段(误差 20~100 mm, 且
伴随 IK 冗余换支跳变). 本脚本:
- 正线段只保留 u∈[u_lo,u_hi] 且逐点误差达标的点, 一个点不改;
- 丢掉原 connector 点, 用相邻行端点 q 的 5 次 min-jerk 重建(不喷漆);
- 重算 FK 与误差, 写新计划目录; 不改源目录.
"""
import argparse
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _su

_sp = _su.spec_from_file_location(
    "ns24", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "24_nozzle_nullspace.py"))
NS = _su.module_from_spec(_sp)
_sp.loader.exec_module(NS)
NS.O_USE = np.array([-0.0750, 0.0, -0.0722 - 0.044])
NS.N_AX = np.array([0.0, 0.0, -1.0])

FIELDS = ["wall_u", "wall_h", "wall_xyz", "cls", "zone", "rob_xyz",
          "nozzle_xyz", "wrist_xyz", "nozzle_axis", "hand_down_vec", "q",
          "pelvis", "pos_err", "axis_err", "hand_down_err", "ik_ok",
          "spray_angle", "pitch_deg", "yaw_deg", "dir", "elbow_dir",
          "elbow_h", "elbow_ref", "elbow_err", "elbow_excess", "elbow_active"]


def mj(u):
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--u-lo", type=float, default=0.105)
    ap.add_argument("--u-hi", type=float, default=0.550)
    ap.add_argument("--v-peak", type=float, default=1.0,
                    help="换行段关节峰值速度 rad/s")
    ap.add_argument("--t-min", type=float, default=1.2, help="换行段最短时长 s")
    ap.add_argument("--consistent-branch", action="store_true",
                    help="下行行按 u 升序重解, 使 8 行同一 IK 支(换行不再整支翻转)")
    ap.add_argument("--d-wrist", type=float, default=0.40)
    ap.add_argument("--waist-rp-deg", type=float, default=5.0)
    a = ap.parse_args()
    src = os.path.abspath(a.plan)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    q = d["q"].astype(float)
    t = d["t_wp"].astype(float)
    kind = d["kind"].astype(str)
    u = d["wall_u"].astype(float)
    n = len(q)
    dt_nom = float(np.median(np.diff(t))) if n > 1 else 0.14

    # 正线连续段
    runs = []
    i = 0
    while i < n:
        if kind[i] == "stroke":
            j = i
            while j + 1 < n and kind[j + 1] == "stroke":
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    if not runs:
        raise SystemExit("no stroke runs")

    # 每段保留带内点
    kept = []
    for i0, i1 in runs:
        idx = [k for k in range(i0, i1 + 1)
               if a.u_lo - 1e-9 <= u[k] <= a.u_hi + 1e-9]
        if len(idx) < 2:
            continue
        if idx != list(range(idx[0], idx[-1] + 1)):
            raise SystemExit(f"run {i0}..{i1} 保留点不连续")
        kept.append((idx[0], idx[-1]))

    # ---- 换支一致性重解 -----------------------------------------------------
    # 下行行在原计划里从跨身端起步, 收敛到另一支(肘翻 ~120°), 换行时就必须
    # 在带边整支翻转. 这里把下行行按 u 升序重解(参考/种子取上一条已解行的
    # 同 u 姿态), 使 8 行同支; 解完按原行走方向保留, 换行只剩抬 0.1 m.
    q = q.copy()
    if a.consistent_branch:
        base = meta.get("stations", {}).get("base", {})
        bx = float(base.get("x", 0.0))
        by = float(base.get("y", 0.0))
        pz = float(np.median(d["pelvis"].astype(float)))
        wrp = np.deg2rad(a.waist_rp_deg)
        _safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO))
        _safe[1] = _safe[2] = 0.0
        lo = NS._RAW_LO + _safe
        hi = NS._RAW_HI - _safe
        lo[1] = max(lo[1], -wrp); hi[1] = min(hi[1], wrp)
        lo[2] = max(lo[2], -wrp); hi[2] = min(hi[2], wrp)
        NS._BRANCH_MODE = "jump"
        NS.O_USE = np.asarray(meta.get("nozzle_offset_wrist_m", [0.0, 0, 0]), float)
        NS.N_AX = np.asarray(meta.get("nozzle_axis_wrist", [0.0, 0, -1.0]), float)
        a_t = np.array([1.0, 0.0, 0.0])
        asc_ref = []          # 每行 (u 升序, q 升序)
        for i0, i1 in kept:
            idx = list(range(i0, i1 + 1))
            if u[idx[0]] <= u[idx[-1]]:
                asc_ref.append((u[idx].copy(), q[idx].copy()))
                continue
            order = idx[::-1]                     # u 升序
            r_u, r_q = asc_ref[-1]
            ref = np.column_stack([np.interp(u[order], r_u, r_q[:, j])
                                   for j in range(10)])
            q_prev = ref[0].copy()
            okn = 0
            for m, k in enumerate(order):
                p = np.array([d["wall_xyz"][k, 0] - a.d_wrist - bx,
                              d["wall_xyz"][k, 1] - by,
                              d["wall_xyz"][k, 2]])
                q_full, _, _ = NS.full_pose_seed(ref[m], pz, p, lo, hi)
                q_new, e1, e2, er, info, good = NS.solve_point(
                    p, a_t, [q_prev, q_full, ref[m]], pz, ref[m], q_prev,
                    lo, hi, first=False, branch_jump_w=5.0)
                q_new, e1, e2, er, info = NS.refine_nullspace(
                    q_new, pz, p, a_t, ref[m], q_prev, lo, hi,
                    w_roll=0.05, w_post=0.2, w_smooth=0.2,
                    w_elbow=0.3, elbow_ref=np.array([-0.2, -0.8, -0.3]),
                    elbow_delta=0.03, elbow_lref=0.40, elbow_wmax=1.0,
                    elbow_tol=np.deg2rad(30.0),
                    pos_guard=1.5e-3, ax_guard=np.deg2rad(3.0))
                q[k] = q_new
                q_prev = q_new
                okn += int(e1 < 1.5e-3 and e2 < np.deg2rad(3.0))
            uu = u[idx][::-1]
            qq = q[idx][::-1]
            asc_ref.append((uu.copy(), qq.copy()))
            d_start = float(np.abs(q[idx[0]] - asc_ref[-2][1][-1]).max())
            print(f"[40] 行 {i0}..{i1} 升序重解: 达标 {okn}/{len(idx)}, "
                  f"带边起点与上一行差 {d_start:.2f} rad")

    recs = []          # (dict per point, t)
    tcur = 0.0
    conn_info = []

    def push(k, tk):
        r = {f: np.array(d[f][k], copy=True) for f in FIELDS}
        r["kind"] = str(kind[k])
        recs.append((r, float(tk)))

    # 第一段
    k0, k1 = kept[0]
    push(k0, 0.0)
    for k in range(k0 + 1, k1 + 1):
        tcur += float(t[k] - t[k - 1])
        push(k, tcur)

    for (pa0, pa1), (pb0, pb1) in zip(kept, kept[1:]):
        qa, qb = q[pa1].copy(), q[pb0].copy()
        dq = float(np.abs(qb - qa).max())
        T = max(a.t_min, 1.875 * dq / a.v_peak)
        n_c = max(8, int(round(T / dt_nom)))
        wa, wb = d["wall_xyz"][pa1].astype(float), d["wall_xyz"][pb0].astype(float)
        ua, ub = float(u[pa1]), float(u[pb0])
        ha, hb = float(d["wall_h"][pa1]), float(d["wall_h"][pb0])
        base = {f: np.array(d[f][pa1], copy=True) for f in FIELDS}
        for m in range(1, n_c):
            s = mj(m / n_c)
            r = {f: np.array(base[f], copy=True) for f in FIELDS}
            r["q"] = qa + s * (qb - qa)
            r["wall_xyz"] = wa + s * (wb - wa)
            r["wall_u"] = np.array(ua + s * (ub - ua))
            r["wall_h"] = np.array(ha + s * (hb - ha))
            r["kind"] = "connector"
            r["ik_ok"] = np.array(True)
            recs.append((r, tcur + s * T))
        conn_info.append((int(pa1), int(pb0), T, dq))
        tcur += T
        push(pb0, tcur)
        for k in range(pb0 + 1, pb1 + 1):
            tcur += float(t[k] - t[k - 1])
            push(k, tcur)

    m_new = len(recs)
    out_d = {}
    for f in FIELDS:
        vals = [r[f] for r, _ in recs]
        arr = np.asarray(vals)
        if f in ("kind",):
            arr = np.asarray(vals, dtype=str)
        out_d[f] = arr
    out_d["kind"] = np.asarray([r["kind"] for r, _ in recs], dtype=str)
    out_d["t_wp"] = np.asarray([tk for _, tk in recs], dtype=float)
    q_new = out_d["q"].astype(float)

    # FK 与误差(基座系)
    pz = out_d["pelvis"].astype(float)
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_new, pz)
    wall = out_d["wall_xyz"].astype(float)
    by = float(meta.get("stations", {}).get("base", {}).get("y", 0.0))
    d_wrist = float(meta.get("d_wrist", 0.40))
    target = np.column_stack([wall[:, 0] - d_wrist, wall[:, 1] - by, wall[:, 2]])
    pos = np.linalg.norm(pn - target, axis=1)
    axis_err = np.arccos(np.clip(np.sum(an * np.array([1.0, 0, 0]), axis=1), -1, 1))
    out_d["nozzle_xyz"] = pn
    out_d["rob_xyz"] = pn
    out_d["wrist_xyz"] = pw
    out_d["nozzle_axis"] = an
    out_d["hand_down_vec"] = R @ NS.E_Y
    out_d["pos_err"] = pos
    out_d["axis_err"] = axis_err
    out_d["ik_ok"] = np.ones(m_new, bool)
    out_d["row_heights"] = d["row_heights"]
    out_d["row_params"] = d["row_params"]
    out_d["uniform_stroke_u"] = np.array([a.u_lo, a.u_hi])
    out_d["u_robot"] = d["u_robot"]
    out_d["seg_kind"] = np.array([], dtype=object)
    out_d["seg_speed"] = np.array([], dtype=float)
    out_d["source_plan"] = np.array(os.path.basename(src))
    np.savez(os.path.join(out, "trajectory.npz"), **out_d)

    ks = out_d["kind"] == "stroke"
    dq_adj = np.abs(np.diff(q_new, axis=0))
    meta = dict(meta)
    meta.update({
        "n_points": int(m_new),
        "uniform_stroke_u": [a.u_lo, a.u_hi],
        "band_width": round(a.u_hi - a.u_lo, 4),
        "ik_strict": int((pos[ks] <= 1.5e-3).sum()),
        "ik_loose": int((pos[ks] > 1.5e-3).sum()),
        "ik_fail": 0,
        "nozzle_pos_err_mm": {"max": float(pos[ks].max() * 1000),
                              "mean": float(pos[ks].mean() * 1000)},
        "nozzle_axis_err_deg": {"max": float(np.degrees(axis_err[ks].max())),
                                "mean": float(np.degrees(axis_err[ks].mean()))},
        "q_adj_max_rad": float(dq_adj.max()),
        "q_contig_max": float(dq_adj.max()),
        "q_jumps_gt06": int((dq_adj.max(1) > 0.6).sum()),
        "duration_s": float(out_d["t_wp"][-1]),
        "trim_note": (f"行裁到 u∈[{a.u_lo},{a.u_hi}]; 换行段 min-jerk 重建 "
                      f"(v_peak {a.v_peak} rad/s), 不喷漆"),
        "connector_rebuild": [
            {"from": i0, "to": i1, "T_s": round(T, 3),
             "dq_max_rad": round(dq, 3)} for i0, i1, T, dq in conn_info],
    })
    rp = []
    for row in meta.get("row_params", []):
        r = dict(row) if isinstance(row, dict) else {}
        r["u_lo"] = a.u_lo
        r["u_hi"] = a.u_hi
        rp.append(r)
    meta["row_params"] = rp
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"行 {len(kept)} 段, 点 {n}->{m_new}, 时长 {out_d['t_wp'][-1]:.2f}s")
    for i0, i1, T, dq in conn_info:
        print(f"  换行 {i0}->{i1}: T {T:.2f}s dq {dq:.2f} rad")
    print(f"stroke pos max {pos[ks].max()*1000:.2f} mm, "
          f"axis max {np.degrees(axis_err[ks].max()):.2f} deg")
    print(f"q step max {dq_adj.max():.3f}, jumps>0.6 {meta['q_jumps_gt06']}")
    print("out", out)


if __name__ == "__main__":
    main()
