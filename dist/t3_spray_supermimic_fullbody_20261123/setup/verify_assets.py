#!/usr/bin/env python3
"""资产/计划/动作库自检（不需要 mjlab，只需要 numpy；MJCF 检查需要 mujoco）.

用法：
    python setup/verify_assets.py
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supermimic_t3.paths import (  # noqa: E402
    BASELINE_PLAN,
    MJCF_TRAINING,
    MOTION_LIB_DIR,
    URDF_CONVEX,
    URDF_FILE,
)

FAIL = []


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def bad(msg: str) -> None:
    FAIL.append(msg)
    print(f"[FAIL] {msg}")


def check_urdf() -> None:
    if not URDF_FILE.exists():
        bad(f"URDF 不存在: {URDF_FILE}")
        return
    root = ET.parse(URDF_FILE).getroot()
    movable = [j for j in root.iter("joint") if j.get("type") == "revolute"]
    collisions = list(root.iter("collision"))
    if len(movable) == 31:
        ok(f"URDF 可动关节 = {len(movable)}")
    else:
        bad(f"URDF 可动关节 = {len(movable)}，期望 31")
    if len(collisions) == 39:
        ok(f"URDF collision 标签 = {len(collisions)}")
    else:
        bad(f"URDF collision 标签 = {len(collisions)}，期望 39")
    convex = list(URDF_CONVEX.glob("*.STL")) + list(URDF_CONVEX.glob("*.stl"))
    if len(convex) >= 39:
        ok(f"凸包 mesh = {len(convex)}")
    else:
        bad(f"凸包 mesh = {len(convex)}，期望 >=39")
    nozzle = [j for j in root.iter("joint") if j.get("name") == "right_nozzle_joint"]
    if nozzle:
        ok("URDF 含 right_nozzle_joint")
    else:
        bad("URDF 缺 right_nozzle_joint")


def check_mjcf() -> None:
    if not MJCF_TRAINING.exists():
        bad(f"训练 MJCF 不存在: {MJCF_TRAINING}（先跑 build_training_xml.py）")
        return
    try:
        import mujoco
    except Exception as e:  # noqa: BLE001
        print(f"[SKIP] mujoco 不可用（{e}），跳过 MJCF 加载检查")
        return
    try:
        m = mujoco.MjModel.from_xml_path(str(MJCF_TRAINING))
    except Exception as e:  # noqa: BLE001
        bad(f"MJCF 加载失败: {e}")
        return
    hinges = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    if len(hinges) == 31:
        ok(f"MJCF 铰链 = {len(hinges)}")
    else:
        bad(f"MJCF 铰链 = {len(hinges)}，期望 31")
    free = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    ]
    if free:
        ok(f"MJCF 浮动基座 = {free}")
    else:
        bad("MJCF 缺 free joint")
    sites = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(m.nsite)
    ]
    if "nozzle_tip" in sites:
        ok(f"MJCF sites = {sites}")
    else:
        bad(f"MJCF 缺 nozzle_tip site（现有 {sites}）")
    print(f"[INFO] nbody={m.nbody} nq={m.nq} ngeom={m.ngeom} nsite={m.nsite}")


def check_plan() -> None:
    npz = BASELINE_PLAN / "trajectory.npz"
    if not npz.exists():
        bad(f"基线 plan 不存在: {npz}")
        return
    import numpy as np

    d = np.load(npz, allow_pickle=True)
    need = {"q", "pelvis", "t_wp", "nozzle_xyz", "nozzle_axis"}
    missing = need - set(d.files)
    if missing:
        bad(f"基线 plan 缺键: {missing}")
    else:
        ok(f"基线 plan 键齐全，q={d['q'].shape}，{len(d['t_wp'])} 点")
    if d["q"].ndim == 2 and d["q"].shape[1] == 10:
        ok("基线 plan q 为 10 列（腰3+右臂7），符合 converter 预期")
    else:
        bad(f"基线 plan q 形状 {d['q'].shape}，期望 (N,10)")


def check_motion() -> None:
    p = MOTION_LIB_DIR / "pilot" / "plan_baseline.npz"
    if not p.exists():
        print(f"[SKIP] 动作库未生成: {p}")
        return
    import numpy as np

    d = np.load(p)
    ok(f"动作库 {p.name}: joint_pos={d['joint_pos'].shape}, body_pos_w={d['body_pos_w'].shape}")
    if d["joint_pos"].shape[1] == 31:
        ok("joint_pos 31 列")
    else:
        bad(f"joint_pos {d['joint_pos'].shape[1]} 列，期望 31")
    meta = p.with_suffix(".json")
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        ok(f"motion meta: {m['frames']} 帧, angle={m['angle_ref_deg_range']}")
    else:
        bad(f"缺 motion meta: {meta}")


def main() -> None:
    print(f"包根目录: {ROOT}\n")
    check_urdf()
    check_mjcf()
    check_plan()
    check_motion()
    print()
    if FAIL:
        print(f"结果: {len(FAIL)} 项失败")
        for f in FAIL:
            print("  -", f)
        raise SystemExit(1)
    print("结果: 全部通过")


if __name__ == "__main__":
    main()
