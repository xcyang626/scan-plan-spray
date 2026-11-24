#!/usr/bin/env python3
"""批量把 plan 目录转成 motion npz，并打印汇总表.

用法：
    python supermimic_t3/motion/make_library.py \
        --plans 'g1-wall-spray/station/t3_plans/plan_*' \
        --out motion_lib/pilot
    # 只转有 trajectory.npz 的目录；q 必须是 10 列（24_nozzle_nullspace 输出）

注意：角度变体（60/70/80°）需要先给 24_nozzle_nullspace 加 `--spray-angle-deg`
并重跑 IK，见 `angle_variants.py`。本脚本只做转换，不改参考。
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

# 允许直接 `python supermimic_t3/motion/make_library.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from supermimic_t3.motion.convert_plan import DEFAULT_LEFT_ARM, convert  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", nargs="+", required=True, help="plan 目录/glob")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--left-arm", type=str, default=",".join(str(x) for x in DEFAULT_LEFT_ARM))
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    dirs: list[Path] = []
    for pat in args.plans:
        for p in glob.glob(pat):
            p = Path(p)
            if (p / "trajectory.npz").exists():
                dirs.append(p)
    if not dirs:
        raise SystemExit("没有找到带 trajectory.npz 的 plan 目录")

    args.out.mkdir(parents=True, exist_ok=True)
    left = tuple(float(x) for x in args.left_arm.split(","))
    rows = []
    for p in sorted(set(dirs)):
        out = args.out / f"{p.name}.npz"
        try:
            meta = convert(p, out, fps=args.fps, left_arm=left, check=not args.no_check)
            rows.append((p.name, meta["frames"], meta["duration_s"],
                         meta["angle_ref_deg_range"], meta["path_length_m"]))
        except Exception as e:  # noqa: BLE001
            print(f"[SKIP] {p.name}: {e}")
    print("\n== 汇总 ==")
    print(f"{'plan':40s} {'frames':>7s} {'dur_s':>8s} {'angle_deg':>18s} {'path_m':>8s}")
    for name, n, dur, ang, path in rows:
        print(f"{name:40s} {n:7d} {dur:8.1f} {str([round(x,1) for x in ang]):>18s} {path:8.2f}")
    (args.out / "library.json").write_text(
        json.dumps([{"plan": r[0], "frames": r[1], "duration_s": r[2],
                     "angle_deg": r[3], "path_m": r[4]} for r in rows],
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
