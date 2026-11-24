#!/usr/bin/env python3
"""60–90° 角度参考的几何工具 + 24_nozzle_nullspace 的接入点.

现状：24_nozzle_nullspace 的目标轴来自源计划（全 90°），没有 `--spray-angle-deg`。
要生成 60/70/80° 参考，需要：

1. 在 24 的目标构造处（`p_target, a_target`）把 `a_target` 换成
   `tilt_axis(a_target, wall_normal, angle_deg, sign)`；
2. 重新跑 IK，确认 `nozzle_pos_err_mm` / `nozzle_axis_err_deg` 仍达标；
3. 用 `convert_plan.py` 转成 motion。

本文件只提供几何函数和 CLI，不修改现有规划器；避免把已验收的 90° 基线改坏。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _rot_axis(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, float)
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    x, y, z = axis
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def tilt_axis(
    axis: np.ndarray,
    wall_normal: np.ndarray = (1.0, 0.0, 0.0),
    angle_deg: float = 90.0,
    sign: float = 1.0,
) -> np.ndarray:
    """把喷雾轴从“垂直墙面”倾斜到与墙面夹角 angle_deg.

    axis: 当前喷雾轴（通常 = wall_normal，90°）
    wall_normal: 墙面法线
    返回单位向量；angle_deg=90 原样返回。
    """
    n = np.asarray(wall_normal, float)
    n = n / max(np.linalg.norm(n), 1e-9)
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-9)
    delta = np.deg2rad(90.0 - float(angle_deg))
    if abs(delta) < 1e-12:
        return a
    # 绕“墙面内、水平横向”的轴倾斜：l = n × up
    up = np.array([0.0, 0.0, 1.0])
    lateral = np.cross(n, up)
    if np.linalg.norm(lateral) < 1e-6:
        lateral = np.array([0.0, 1.0, 0.0])
    R = _rot_axis(lateral, sign * delta)
    out = R @ a
    return out / max(np.linalg.norm(out), 1e-9)


def angle_to_wall(axis: np.ndarray, wall_normal: np.ndarray = (1.0, 0.0, 0.0)) -> float:
    n = np.asarray(wall_normal, float)
    n = n / max(np.linalg.norm(n), 1e-9)
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-9)
    return float(90.0 - np.degrees(np.arccos(np.clip(a @ n, -1.0, 1.0))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", type=float, nargs=3, default=[1.0, 0.0, 0.0])
    ap.add_argument("--angles", type=float, nargs="+", default=[90, 80, 70, 60])
    ap.add_argument("--sign", type=float, default=1.0)
    args = ap.parse_args()
    n = np.array(args.normal, float)
    a0 = n / np.linalg.norm(n)
    for ang in args.angles:
        a = tilt_axis(a0, n, ang, args.sign)
        print(f"target α={ang:5.1f}° -> axis={np.round(a, 4)}  "
              f"实测 α={angle_to_wall(a, n):5.1f}°")


if __name__ == "__main__":
    main()
