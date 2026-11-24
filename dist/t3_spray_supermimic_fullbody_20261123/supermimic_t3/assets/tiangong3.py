"""天工3 的 mjlab EntityCfg.

设计原则：
- 训练用 `tiangong3_training.xml`（带 *_collision 凸包 geom）；没有就退回 gun90 视觉 XML。
- 执行器参数先给工程初值（10 Hz 自然频率 + 阻尼比 2），**必须**用实机跟踪数据标定；
  标定前把所有执行器参数放进 sim context 做域随机化。
- 关节顺序与 `07_export_tiangong_real.py` / `trajectory.npz:q` 一致。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from supermimic_t3.paths import (
    MJCF_DIR,
    MJCF_GUN90,
    MJCF_MESHES,
    MJCF_TRAINING,
    STAND_POSE_JSON,
)

# 与 07_export_tiangong_real.py 的 JOINTS 完全一致（qpos[7:38] 顺序）。
JOINT_NAMES: tuple[str, ...] = (
    "hip_pitch_l_joint", "hip_roll_l_joint", "hip_yaw_l_joint",
    "knee_pitch_l_joint", "ankle_pitch_l_joint", "ankle_roll_l_joint",
    "hip_pitch_r_joint", "hip_roll_r_joint", "hip_yaw_r_joint",
    "knee_pitch_r_joint", "ankle_pitch_r_joint", "ankle_roll_r_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "head_yaw_joint", "head_pitch_joint",
    "shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint", "elbow_yaw_l_joint",
    "wrist_pitch_l_joint", "wrist_roll_l_joint",
    "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint", "elbow_yaw_r_joint",
    "wrist_pitch_r_joint", "wrist_roll_r_joint",
)

# tracking 奖励跟踪的 body（必须存在于 MJCF；gun90 才有 right_nozzle_link）。
BODY_NAMES: tuple[str, ...] = (
    "robot_root",
    "hip_roll_l_link", "knee_pitch_l_link", "ankle_roll_l_link",
    "hip_roll_r_link", "knee_pitch_r_link", "ankle_roll_r_link",
    "waist_pitch_link",
    "shoulder_roll_l_link", "elbow_pitch_l_link", "wrist_roll_l_link",
    "shoulder_roll_r_link", "elbow_pitch_r_link", "wrist_roll_r_link",
    "right_nozzle_link",
)

# 脚底碰撞 geom 名（training XML 里按这个命名）。
FOOT_GEOM_PATTERN = r"^(left|right)_foot.*_collision$"


def _load_stand_pose() -> tuple[float, float, float, float, dict[str, float]]:
    """读 configs/stand_pose.json；缺失时用零位 + 0.99 m + 原点。

    返回 (pelvis_z, base_x, base_y, base_yaw_deg, joint_pos)。
    base_x/base_y 必须与 motion 的 root 对齐，否则喷涂奖励的绝对墙面目标会偏。
    """
    if STAND_POSE_JSON.exists():
        data = json.loads(STAND_POSE_JSON.read_text(encoding="utf-8"))
        pelvis = float(data.get("pelvis_z", 0.99))
        bx = float(data.get("base_x", 0.0))
        by = float(data.get("base_y", 0.0))
        yaw = float(data.get("base_yaw_deg", 0.0))
        q = data.get("joint_pos", {})
        return pelvis, bx, by, yaw, {
            k: float(v) for k, v in q.items() if k in JOINT_NAMES
        }
    return 0.99, 0.0, 0.0, 0.0, {}


def _get_spec():
    """延迟 import mujoco/mjlab，方便不装 mjlab 时也能读本文件。"""
    import mujoco
    from mjlab.utils.os import update_assets

    xml = MJCF_TRAINING if MJCF_TRAINING.exists() else MJCF_GUN90
    spec = mujoco.MjSpec.from_file(str(xml))
    assets: dict[str, bytes] = {}
    # meshdir="meshes/"；把 meshes/ 和 meshes_convex/ 都注册进去。
    update_assets(assets, MJCF_MESHES, spec.meshdir)
    convex = MJCF_DIR / "meshes_convex"
    if convex.exists():
        update_assets(assets, convex, spec.meshdir)
    spec.assets = assets
    return spec


def _get_assets(meshdir: str) -> dict[str, bytes]:
    from mjlab.utils.os import update_assets

    assets: dict[str, bytes] = {}
    update_assets(assets, MJCF_MESHES, meshdir)
    convex = MJCF_DIR / "meshes_convex"
    if convex.exists():
        update_assets(assets, convex, meshdir)
    return assets


def _pos_actuator(
    names: tuple[str, ...],
    effort: float,
    armature: float,
    natural_freq_hz: float = 10.0,
    damping_ratio: float = 2.0,
):
    from mjlab.actuator import BuiltinPositionActuatorCfg

    omega = 2.0 * math.pi * natural_freq_hz
    return BuiltinPositionActuatorCfg(
        target_names_expr=names,
        stiffness=armature * omega**2,
        damping=2.0 * damping_ratio * armature * omega,
        effort_limit=effort,
        armature=armature,
    )


def _actuators():
    """按 URDF effort 分组。armature 是工程初值，需实机标定。"""
    # 天工3 命名是 hip_pitch_l_joint / shoulder_roll_r_joint，不是 G1 的
    # left_hip_pitch_joint；正则必须按 T3 写。
    return (
        _pos_actuator(("hip_pitch_[lr]_joint", "hip_roll_[lr]_joint"), 235.0, 0.10),
        _pos_actuator(("hip_yaw_[lr]_joint",), 150.0, 0.10),
        _pos_actuator(("knee_pitch_[lr]_joint",), 400.0, 0.12),
        _pos_actuator(("ankle_pitch_[lr]_joint", "ankle_roll_[lr]_joint"), 55.0, 0.03),
        _pos_actuator(("waist_yaw_joint",), 200.0, 0.10),
        _pos_actuator(("waist_roll_joint", "waist_pitch_joint"), 150.0, 0.08),
        _pos_actuator(
            ("shoulder_pitch_[lr]_joint", "shoulder_roll_[lr]_joint",
             "shoulder_yaw_[lr]_joint"), 90.0, 0.02),
        _pos_actuator(("elbow_pitch_[lr]_joint", "elbow_yaw_[lr]_joint"), 50.0, 0.02),
        _pos_actuator(("wrist_pitch_[lr]_joint", "wrist_roll_[lr]_joint"), 40.0, 0.02),
        _pos_actuator(("head_yaw_joint", "head_pitch_joint"), 6.3, 0.005),
    )


def _articulation():
    from mjlab.entity import EntityArticulationInfoCfg

    return EntityArticulationInfoCfg(
        actuators=_actuators(),
        soft_joint_pos_limit_factor=0.9,
    )


def _collisions():
    from mjlab.utils.spec_config import CollisionCfg

    # 与地面/墙碰撞，但关闭自碰撞（自碰撞用接触 sensor 单独惩罚）。
    return CollisionCfg(
        geom_names_expr=(r".*_collision",),
        contype=0,
        conaffinity=1,
        condim={FOOT_GEOM_PATTERN: 3, ".*_collision": 1},
        priority={FOOT_GEOM_PATTERN: 1},
        friction={FOOT_GEOM_PATTERN: (0.6,)},
    )


def get_tiangong3_robot_cfg():
    """返回新的 EntityCfg；每次调用都新建，避免配置被就地修改。"""
    from mjlab.entity import EntityCfg

    pelvis, base_x, base_y, base_yaw_deg, joint_pos = _load_stand_pose()
    yaw = math.radians(base_yaw_deg)
    init_state = EntityCfg.InitialStateCfg(
        pos=(base_x, base_y, pelvis),
        rot=(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)),
        joint_pos=joint_pos or {".*": 0.0},
        joint_vel={".*": 0.0},
    )
    return EntityCfg(
        init_state=init_state,
        collisions=(_collisions(),),
        spec_fn=_get_spec,
        articulation=_articulation(),
    )


def action_scale() -> dict[str, float]:
    """与 G1 相同口径：0.25 * effort / stiffness。"""
    from mjlab.actuator import BuiltinPositionActuatorCfg

    out: dict[str, float] = {}
    for a in _articulation().actuators:
        assert isinstance(a, BuiltinPositionActuatorCfg)
        assert a.effort_limit is not None and a.stiffness is not None
        for pattern in a.target_names_expr:
            out[pattern] = 0.25 * a.effort_limit / a.stiffness
    return out


TIANGONG3_ACTION_SCALE: dict[str, float] = {}
try:
    # 只在装了 mjlab 的环境里求值；纯资产检查时忽略。
    TIANGONG3_ACTION_SCALE = action_scale()
except Exception:  # pragma: no cover - 无 mjlab 的轻量环境
    TIANGONG3_ACTION_SCALE = {}
