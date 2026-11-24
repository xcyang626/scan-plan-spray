# -*- coding: utf-8 -*-
"""从喷涂计划生成喷枪开关时间轴(与动作时间轴同基准).

规则(用户 2026-11-11 定稿):
  开始喷涂 -> 开喷涂机; 走到竖直换行段 -> 关; 走完竖直段 -> 再开;
  结束喷涂 -> 关. 竖直段不喷, 避免在带边重复喷涂.

时间基准 = trajectory.npz 的 t_wp, 与 21 导出的动作 CSV 时间列一致.
边距:
  --off-lead: 水平段结束前多少秒关枪(默认 0.15s, 约 5mm, 防拐角拖尾)
  --on-lag:   水平段开始后多少秒开枪(默认 0.15s, 防拐角重复)
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--off-lead", type=float, default=0.15)
    ap.add_argument("--on-lag", type=float, default=0.15)
    ap.add_argument("--min-on-s", type=float, default=0.3)
    ap.add_argument("--first-on-lead", type=float, default=0.0,
                    help="第一行提前开枪秒数(需要预压时用, 会朝空气喷)")
    ap.add_argument("--last-off-lag", type=float, default=0.0,
                    help="最后一行延后关枪秒数(需要吹净时用)")
    a = ap.parse_args()
    plan = os.path.abspath(a.plan)
    d = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    t = d["t_wp"].astype(float)
    kind = d["kind"].astype(str)
    n = len(t)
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
    events = []
    intervals = []
    rows = []
    for r, (i0, i1) in enumerate(runs):
        t_on = float(t[i0]) + (0.0 if r == 0 else a.on_lag)
        t_off = float(t[i1]) - a.off_lead
        if r == 0:
            t_on -= a.first_on_lead
        if r == len(runs) - 1:
            t_off += a.last_off_lag
        if t_off - t_on < a.min_on_s:
            mid = 0.5 * (t_on + t_off)
            t_on, t_off = mid - a.min_on_s / 2, mid + a.min_on_s / 2
        t_on = max(0.0, t_on)
        intervals.append([round(t_on, 3), round(t_off, 3)])
        rows.append({"row": r + 1, "t_on": round(t_on, 3),
                     "t_off": round(t_off, 3),
                     "duration": round(t_off - t_on, 3)})
    for t_on, t_off in intervals:
        events.append({"t": t_on, "state": 1})
        events.append({"t": t_off, "state": 0})
    events.sort(key=lambda e: e["t"])
    out = {
        "plan": plan,
        "duration_s": round(float(t[-1]), 3),
        "time_base": "trajectory.npz:t_wp",
        "off_lead_s": a.off_lead,
        "on_lag_s": a.on_lag,
        "n_rows": len(rows),
        "rows": rows,
        "intervals": intervals,
        "events": events,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[timeline] {len(rows)} 行 -> {len(events)} 个开关事件, "
          f"总时长 {t[-1]:.1f}s")
    for r in rows:
        print(f"  行{r['row']}: 开 {r['t_on']:.2f}s  关 {r['t_off']:.2f}s  "
              f"({r['duration']:.2f}s)")
    print("out", a.out)


if __name__ == "__main__":
    main()
