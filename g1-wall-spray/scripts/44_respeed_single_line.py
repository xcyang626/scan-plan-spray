# -*- coding: utf-8 -*-
"""单直线工艺测试: 只改喷涂速度, 复用已验收的几何.

工艺参数对比要求"同一条线、同一个起停位置, 只变速度". 43 每次改 --speed
都会重跑整轮搜索(分钟级), 且可能落到另一条支/另一个行高. 本脚本直接读
43 的计划, 复用 q/us 路径, 只重算直线段时间轴与启停事件.

规则与 43 完全一致:
  dt_i = max(du_i / speed, dq_i / v_max, dt_min)   # 关节速度门只拉伸时间
  起步/回位段沿用源计划的时间轴(与速度无关)
  启停时刻从新 t_wp 的实际下标取, 不在名义 pre_s 上推算

用法:
  python3 scripts/44_respeed_single_line.py \
      --plan station/t3_plans/plan_20261111_line08b \
      --speed 0.06 --out station/t3_plans/plan_20261111_line08b_s060
后续(与 43 相同):
  <isaac_py> scripts/21_plan_to_vendor_csv.py --traj <out>/trajectory.npz \
      --meta <out>/trajectory_meta.json --out <out>/tiangong3_joint_trajectory_10.csv
"""
import argparse
import json
import os
import shutil

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="43 生成的单直线计划目录")
    ap.add_argument("--out", required=True, help="新计划目录(不要覆盖源计划)")
    ap.add_argument("--speed", type=float, required=True, help="新喷涂速度 m/s")
    ap.add_argument("--v-max", type=float, default=None,
                    help="关节峰值速度门 rad/s; 默认沿用源计划")
    ap.add_argument("--dt-min", type=float, default=None,
                    help="最小步长 s; 默认沿用源计划")
    ap.add_argument("--off-lead", type=float, default=None,
                    help="直线结束前关枪 s; 默认沿用源时间轴")
    ap.add_argument("--on-lag", type=float, default=None,
                    help="直线开始后开枪 s; 默认沿用源时间轴")
    ap.add_argument("--first-on-lead", type=float, default=0.0)
    ap.add_argument("--last-off-lag", type=float, default=0.0)
    a = ap.parse_args()
    if a.speed <= 0:
        ap.error("--speed 必须 > 0")
    src = os.path.abspath(a.plan)
    out = os.path.abspath(a.out)
    if os.path.abspath(src) == out:
        ap.error("--out 不能等于 --plan (源计划保留)")

    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    tl_src = json.load(open(os.path.join(src, "spray_timeline.json"),
                            encoding="utf8"))
    sl = meta["single_line"]
    n_pre = int(meta["start_return"]["pre_points"])
    n_line = int(sl["n_points"])
    t_src = np.asarray(tj["t_wp"], float)
    q = np.asarray(tj["q"], float)
    us = np.asarray(tj["wall_u"], float)
    if len(t_src) != len(q):
        raise SystemExit("[44] t_wp/q 长度不一致")
    n_post = len(q) - n_pre - (n_line - 1)
    if n_post < 1:
        raise SystemExit("[44] 计划结构不是 43 单直线(起步/直线/回位)")

    v_max = float(a.v_max if a.v_max is not None
                  else meta.get("timing", {}).get("v_max_rad_s", 1.2))
    dt_min = float(a.dt_min if a.dt_min is not None
                   else meta.get("timing", {}).get("dt_min_s", 0.01))
    off_lead = float(a.off_lead if a.off_lead is not None
                     else tl_src.get("off_lead_s", 0.15))
    on_lag = float(a.on_lag if a.on_lag is not None
                   else tl_src.get("on_lag_s", 0.0))

    # 源计划的直线点: 距起点 n_pre-1 .. n_pre-1+n_line-1 (首点并入 start 段)
    i0 = n_pre - 1
    us_line = us[i0:i0 + n_line].copy()
    q_line = q[i0:i0 + n_line].copy()
    du = np.diff(us_line)
    dq = np.abs(np.diff(q_line, axis=0)).max(1)
    dt = np.maximum(du / a.speed, np.maximum(dq / v_max, dt_min))
    t_line = np.concatenate([[0.0], np.cumsum(dt)])
    v_act = du / dt

    t_pre = t_src[:n_pre].copy()
    t_line_abs = t_pre[-1] + t_line
    post0 = n_pre + n_line - 1
    t_post_rel = t_src[post0:] - t_src[post0 - 1]
    t_new = np.concatenate([t_pre, t_line_abs[1:], t_line_abs[-1] + t_post_rel])
    if len(t_new) != len(t_src):
        raise SystemExit(f"[44] 时间轴重排长度 {len(t_new)} != {len(t_src)}")

    # 启停: 与 43 同口径 —— 首个 stroke 点(直线第 2 点)开枪, 末点前 off_lead 关
    t_line_start = float(t_line_abs[0])
    t_line_end = float(t_line_abs[-1])
    t_st0 = float(t_line_abs[1])
    t_on = max(0.0, t_st0 + on_lag - a.first_on_lead)
    t_off = min(float(t_new[-1]), t_line_end - off_lead + a.last_off_lag)
    if t_off - t_on < 0.3:
        mid = 0.5 * (t_on + t_off)
        t_on, t_off = mid - 0.15, mid + 0.15
    u_on = float(np.interp(t_on, t_line_abs, us_line))
    u_off = float(np.interp(t_off, t_line_abs, us_line))

    os.makedirs(out, exist_ok=True)
    arrays = {k: tj[k] for k in tj.files}
    arrays["t_wp"] = t_new
    np.savez(os.path.join(out, "trajectory.npz"), **arrays)

    meta = dict(meta)
    meta["duration_s"] = float(t_new[-1])
    meta["single_line"] = dict(sl)
    meta["single_line"].update({
        "speed_mps": float(a.speed),
        "stroke_duration_s": float(t_line[-1]),
        "line_start_s": t_line_start,
        "line_end_s": t_line_end,
        "pre_stretch_s": sl.get("pre_stretch_s", 0.0),
        "speed_actual_min_mps": float(v_act.min()),
        "speed_actual_max_mps": float(v_act.max()),
    })
    meta["timing"] = dict(meta.get("timing", {}))
    meta["timing"].update({"speed_mps": float(a.speed), "v_max_rad_s": v_max,
                           "dt_min_s": dt_min,
                           "note": "直线恒速; 关节速度门只拉伸时间, 路径未改"})
    meta["respeed"] = {"from": os.path.basename(src),
                       "speed_mps": float(a.speed),
                       "path_unchanged": True}
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)

    tl = dict(tl_src)
    tl.update({
        "plan": out,
        "duration_s": round(float(t_new[-1]), 3),
        "line_start_s": round(t_line_start, 3),
        "line_end_s": round(t_line_end, 3),
        "off_lead_s": off_lead, "on_lag_s": on_lag,
        "n_rows": 1,
        "rows": [{"row": 1, "t_on": round(t_on, 3), "t_off": round(t_off, 3),
                  "duration": round(t_off - t_on, 3)}],
        "intervals": [[round(t_on, 3), round(t_off, 3)]],
        "events": [{"t": round(t_on, 3), "state": 1},
                   {"t": round(t_off, 3), "state": 0}],
        "speed_mps": a.speed,
        "sprayed_u": [round(u_on, 4), round(u_off, 4)],
        "sprayed_length_m": round(u_off - u_on, 4),
    })
    json.dump(tl, open(os.path.join(out, "spray_timeline.json"), "w",
                       encoding="utf8"), ensure_ascii=False, indent=1)
    for name in ("wall_path.csv", "robot_path.csv"):
        p = os.path.join(src, name)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, name))

    print(f"[44] {os.path.basename(src)} @ {sl['speed_mps']:.3f} -> "
          f"{a.speed:.3f} m/s (路径不改)")
    print(f"[44] 直线 {n_line} 点 长 {us_line[-1]-us_line[0]:.4f} m, "
          f"实际 {v_act.min():.4f}~{v_act.max():.4f} m/s, "
          f"走线 {t_line[-1]:.2f}s")
    print(f"[44] 合计 {len(t_new)} 点 {t_new[-1]:.2f}s; "
          f"开 {t_on:.3f}s (u={u_on:.3f}) 关 {t_off:.3f}s (u={u_off:.3f}) "
          f"实喷 {u_off-u_on:.3f} m")
    if v_act.min() < 0.95 * a.speed:
        print(f"[44][提示] 关节速度门把最低线速度拉到 {v_act.min():.4f} m/s "
              f"(< 95% 目标); 需要严格恒速可提高 --v-max")
    print(f"[44] 输出 {out}")
    print(f"[44] 后续: python3 scripts/21_plan_to_vendor_csv.py "
          f"--traj {out}/trajectory.npz --meta {out}/trajectory_meta.json "
          f"--out {out}/tiangong3_joint_trajectory_10.csv")


if __name__ == "__main__":
    main()
