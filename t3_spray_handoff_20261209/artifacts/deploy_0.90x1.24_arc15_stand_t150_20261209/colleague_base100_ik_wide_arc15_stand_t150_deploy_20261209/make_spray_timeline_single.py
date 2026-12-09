#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成单次连续喷的喷枪时间轴（任务时间基准，第一行前 lead 秒开，最后一行末关）."""
import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--stroke-window", nargs=2, type=float, default=[7.70, 87.70])
ap.add_argument("--lead", type=float, default=0.0)
ap.add_argument("--off-lag", type=float, default=0.0)
a = ap.parse_args()
t_on = max(0.0, a.stroke_window[0] - a.lead)
t_off = a.stroke_window[1] + a.off_lag
out = {"time_base": "action.json:step.time_s", "mode": "single_continuous",
       "lead_s": a.lead, "off_lag_s": a.off_lag,
       "stroke_window_s": a.stroke_window,
       "intervals": [[round(t_on, 3), round(t_off, 3)]],
       "events": [{"t": round(t_on, 3), "state": 1},
                  {"t": round(t_off, 3), "state": 0}]}
json.dump(out, open(a.out, "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(f"[timeline] 开 {t_on:.2f}s 关 {t_off:.2f}s -> {a.out}")
