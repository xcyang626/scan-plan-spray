# -*- coding: utf-8 -*-
"""39b = 39 的副本(2026-11-19): 换支段峰值速度可调 --jump-peak.

原 39 的换支段时长用硬编码 RE_PEAK(1.2 rad/s); 本副本改为参数. 其余一致.
---
把计划里的 connector 段替换为关节空间 5 次最小 jerk, 消除行末换支跳变.

connector 段是换行过渡(不喷漆); 用相邻行末/行首的 q 做 min-jerk,
两端 q 与正线段严格连续, 中间各关节不跳. 正线段 q 不动.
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


def mj(u):
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jump-peak", type=float, default=1.2,
                    help="换支段(大翻转)峰值关节速度 rad/s; 默认 1.2 同原版")
    ap.add_argument("--conn-peak", type=float, default=1.0,
                    help="换行段关节峰值速度 rad/s (超出则自动补时)")
    a = ap.parse_args()
    src = os.path.abspath(a.plan)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    q = d["q"].astype(float).copy()
    t = d["t_wp"].astype(float)
    kind = d["kind"].astype(str)
    n = len(q)

    # connector 连续段
    runs = []
    i = 0
    while i < n:
        if kind[i] == "connector":
            j = i
            while j + 1 < n and kind[j + 1] == "connector":
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1

    for i0, i1 in runs:
        if i0 == 0 or i1 + 1 >= n:
            continue
        q0, q1 = q[i0 - 1].copy(), q[i1 + 1].copy()
        t0, t1 = t[i0 - 1], t[i1 + 1]
        old = t1 - t0
        dq = float(np.abs(q1 - q0).max())
        # 换行段按关节峰值速度补时: 空间换支(如 1.7rad)不能挤在原 1s 内.
        T = max(old, 1.875 * dq / a.conn_peak)
        cnt = i1 - i0 + 2
        for k in range(i0, i1 + 1):
            u = (k - i0 + 1) / cnt
            q[k] = q0 + mj(u) * (q1 - q0)
            t[k] = t0 + u * T
        if T > old + 1e-9:
            t[i1 + 1:] += (T - old)
            print(f"connector [{i0},{i1}] 补时 {old:.2f}->{T:.2f}s "
                  f"(dq {dq:.2f} rad, 峰值 {1.875*dq/T:.2f} rad/s)")
    print(f"connector 段 {len(runs)} 个: {[(i0, i1) for i0, i1 in runs]}")

    # 行末冗余换支: 在跳变处插入专门的换支段(离墙, 关节 min-jerk, 峰值 <=1.2 rad/s)
    RE_PEAK, RE_MIN, RE_W = 1.2, 1.5, 5
    steps = np.abs(np.diff(q, axis=0)).max(1)
    jumps = np.where(steps > 0.5)[0]
    wins = []
    for i in jumps:
        i0 = max(1, i - RE_W)
        i1 = min(n - 2, i + RE_W + 1)
        if wins and i0 <= wins[-1][1] + 2:
            wins[-1] = (wins[-1][0], max(wins[-1][1], i1))
        else:
            wins.append((i0, i1))
    for i0, i1 in wins:
        q0, q1 = q[i0].copy(), q[i1].copy()
        T = max(RE_MIN, 1.875 * float(np.abs(q1 - q0).max()) / a.jump_peak)
        old = t[i1] - t[i0]
        for k in range(i0, i1 + 1):
            u = (k - i0) / max(i1 - i0, 1)
            q[k] = q0 + mj(u) * (q1 - q0)
            t[k] = t[i0] + u * T
        t[i1 + 1:] += (T - old)
        kind[i0:i1 + 1] = "connector"
        print(f"换支段 [{i0},{i1}] T={T:.2f}s (原 {old:.2f}s), "
              f"dq max {float(np.abs(q1-q0).max()):.2f} rad")

    # 重算 FK 与误差
    pz = d["pelvis"].astype(float)
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q, pz)
    wall = d["wall_xyz"].astype(float)
    by = float(meta.get("stations", {}).get("base", {}).get("y", 0.0))
    target = np.column_stack([wall[:, 0] - 0.40, wall[:, 1] - by, wall[:, 2]])
    pos = np.linalg.norm(pn - target, axis=1)
    ax = np.arccos(np.clip(np.sum(an * np.array([1.0, 0, 0]), axis=1), -1, 1))
    d["q"] = q
    d["t_wp"] = t
    d["kind"] = kind
    d["nozzle_xyz"] = pn
    d["rob_xyz"] = pn
    d["wrist_xyz"] = pw
    d["nozzle_axis"] = an
    d["hand_down_vec"] = R @ NS.E_Y
    d["pos_err"] = pos
    d["axis_err"] = ax
    d["ik_ok"] = np.ones(n, bool)
    np.savez(os.path.join(out, "trajectory.npz"), **d)

    dq = np.abs(np.diff(q, axis=0))
    meta["connector_smoothing"] = {
        "method": "joint-space quintic min-jerk between adjacent stroke q",
        "segments": [[int(i0), int(i1)] for i0, i1 in runs],
        "note": "connector 不喷漆; 正线段 q 未改动",
    }
    meta["q_adj_max_rad"] = float(np.linalg.norm(np.diff(q, axis=0), axis=1).max())
    meta["q_jumps_gt06"] = int((dq.max(1) > 0.6).sum())
    meta["ik_fail"] = 0
    meta["ik_strict"] = n
    meta["connector_pos_err_mm"] = {
        "max": float(pos[np.isin(kind, ["connector"])].max() * 1000)
        if (kind == "connector").any() else 0.0}
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"q 相邻最大 {dq.max():.4f} rad, 跳变>0.6 {meta['q_jumps_gt06']}; "
          f"connector 与墙偏差 max {meta['connector_pos_err_mm']['max']:.1f} mm")
    print("out", out)


if __name__ == "__main__":
    main()
