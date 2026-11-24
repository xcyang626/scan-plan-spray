#!/usr/bin/env python3
"""最小烟测：短计划 -> 全 31 关节 motion，检查形状/角度；尝试 import 资产模块.

用法：
    python setup/smoke_test.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supermimic_t3.paths import BASELINE_PLAN, MOTION_LIB_DIR  # noqa: E402


def main() -> None:
    import numpy as np

    from supermimic_t3.motion.convert_plan import convert

    out = MOTION_LIB_DIR / "_smoke" / "baseline.npz"
    meta = convert(BASELINE_PLAN, out, fps=50.0, check=True)
    d = np.load(out)
    assert d["joint_pos"].shape[1] == 31, d["joint_pos"].shape
    assert d["body_pos_w"].shape[1] == 33, d["body_pos_w"].shape
    assert d["joint_pos"].shape[0] == meta["frames"]
    print(f"[PASS] motion: {meta['frames']} 帧, angle={meta['angle_ref_deg_range']}")

    import supermimic_t3.assets.tiangong3 as t3

    print(f"[PASS] asset module: joints={len(t3.JOINT_NAMES)}, bodies={len(t3.BODY_NAMES)}, "
          f"action_scale_patterns={len(t3.TIANGONG3_ACTION_SCALE)}")

    try:
        import supermimic_t3.tasks.env_cfg  # noqa: F401
        print("[PASS] env_cfg import")
    except Exception as e:  # noqa: BLE001
        print(f"[SKIP] env_cfg import（需要 mjlab）: {e}")


if __name__ == "__main__":
    main()
