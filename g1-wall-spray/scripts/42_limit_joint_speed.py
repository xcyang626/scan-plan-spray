# -*- coding: utf-8 -*-
"""按关节速度上限重定时(只拉伸时间轴, 不改路径/不停枪).

喷涂要求: 喷头中途不能关, 路径必须连续贴墙; 但拐角处时间轴可能给出
很短的 dt, 导致个别关节瞬时速度偏高(实测 2.3 rad/s). 本脚本逐点保证
dt >= max|dq| / v_max, 并设绝对最小 dt; 只拉伸时间, 不放慢整条路径.
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--v-max", type=float, default=1.2, help="关节峰值速度 rad/s")
    ap.add_argument("--dt-min", type=float, default=0.01, help="绝对最小时间步 s")
    a = ap.parse_args()
    src = os.path.abspath(a.plan)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    q = d["q"].astype(float)
    t = d["t_wp"].astype(float).copy()
    dq = np.abs(np.diff(q, axis=0)).max(1)
    n = len(t)
    t2 = np.empty(n)
    t2[0] = t[0]
    n_lim = 0
    for i in range(1, n):
        need = max(float(t[i] - t[i - 1]), dq[i - 1] / a.v_max, a.dt_min)
        if need > float(t[i] - t[i - 1]) + 1e-9:
            n_lim += 1
        t2[i] = t2[i - 1] + need
    d["t_wp"] = t2
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    dt = np.diff(t2)
    v = dq / np.maximum(dt, 1e-9)
    meta["time_remap"] = {
        "v_max_rad_s": a.v_max, "dt_min_s": a.dt_min,
        "stretched_points": int(n_lim),
        "note": "只拉伸时间轴; 路径 q 未改; 喷头全程连续",
    }
    meta["duration_s"] = float(t2[-1])
    meta["q_adj_max_rad"] = float(dq.max())
    meta["q_jumps_gt06"] = int((dq > 0.6).sum())
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[42] 点 {n}, 时长 {t[-1]:.1f}->{t2[-1]:.1f}s, 拉伸 {n_lim} 处; "
          f"关节峰值 {v.max():.2f} rad/s; 最大步 {dq.max():.3f} rad")
    print("[42] out", out)


if __name__ == "__main__":
    main()
