#!/usr/bin/env python3
"""动作库/策略的喷涂指标.

一期先做 motion 静态统计（不需要 mjlab）：
- 帧数/时长/帧率
- 角度范围（α，枪轴-墙面）
- 路径长度、速度
- 关节速度峰值、限位裕量
- 喷嘴-墙距离范围

策略 rollout 指标（喷嘴误差、覆盖、平滑、稳定）需要 mjlab 环境，接口留在
`policy_metrics()`，在目标机上补。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from supermimic_t3.paths import URDF_FILE  # noqa: E402


def _joint_limits() -> dict[str, tuple[float, float]]:
    import xml.etree.ElementTree as ET

    out = {}
    for j in ET.parse(URDF_FILE).getroot().iter("joint"):
        if j.get("type") != "revolute":
            continue
        lim = j.find("limit")
        if lim is not None:
            out[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return out


def motion_stats(path: Path) -> dict:
    d = np.load(path)
    meta_p = path.with_suffix(".json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    q = d["joint_pos"]
    qd = d["joint_vel"]
    fps = float(d["fps"]) if "fps" in d.files else 50.0
    ang = d["angle_ref_deg"] if "angle_ref_deg" in d.files else None
    path_s = d["path_s"] if "path_s" in d.files else None
    noz = d["nozzle_pos_w"] if "nozzle_pos_w" in d.files else None
    out = {
        "file": str(path),
        "frames": int(q.shape[0]),
        "duration_s": round(q.shape[0] / fps, 2),
        "fps": fps,
        "joints": int(q.shape[1]),
        "bodies": int(d["body_pos_w"].shape[1]),
        "angle_min_deg": round(float(ang.min()), 2) if ang is not None else None,
        "angle_max_deg": round(float(ang.max()), 2) if ang is not None else None,
        "path_length_m": round(float(path_s[-1]), 3) if path_s is not None else None,
        "speed_mps": round(float(path_s[-1]) / (q.shape[0] / fps), 4) if path_s is not None else None,
        "joint_vel_max_rad_s": round(float(np.abs(qd).max()), 3),
        "nozzle_wall_dist_min_m": round(float(0.70 - noz[:, 0].max()), 4) if noz is not None else None,
    }
    lim = _joint_limits()
    names = meta.get("joint_names", [])
    if names and lim:
        margins = []
        for i, n in enumerate(names):
            if n in lim:
                lo, hi = lim[n]
                margins.append(float(min(q[:, i].min() - lo, hi - q[:, i].max())))
        out["joint_limit_margin_min_rad"] = round(min(margins), 4) if margins else None
    return out


def policy_metrics(*args, **kwargs):
    """TODO: 在 mjlab 环境里滚策略，算喷嘴/角度/覆盖/平滑/稳定。"""
    raise NotImplementedError(
        "策略 rollout 指标需要 mjlab 环境；在目标机接入 env + actor 后实现。"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("motion", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args()
    rows = [motion_stats(p) for p in args.motion]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for r in rows:
            print(f"\n[{Path(r['file']).name}]")
            for k, v in r.items():
                if k != "file":
                    print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
