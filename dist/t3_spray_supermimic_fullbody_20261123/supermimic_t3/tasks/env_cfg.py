"""天工3 全身 tracking + 喷涂奖励的 mjlab 环境配置.

两个入口：
- `make_tiangong3_tracking_env_cfg()`：基础 tracking（actor/critic 观测），可直接
  用于 mjlab 的 PPO/调试；
- `tiangong3_gencoord_env_cfg()`：SuperMimic 的 gencoord 观测组（actor=proprio,
  full_state, goal），训练入口用这个。

注意：`make_tracking_env_cfg()` 是 mjlab 的 BeyondMimic 基类；本文件只改机器人、
动作 scale、body 列表、事件/终止和奖励，不复制跟踪奖励本身。
"""

from __future__ import annotations

import json

import mjlab.envs.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from supermimic.representations import PROPRIO_NOISE_HALF_WIDTHS
from supermimic.tasks.env_cfgs import (
    motion_anchor_ori_b,
    motion_anchor_pos_b,
    motion_command_window,
)

from supermimic_t3.assets.tiangong3 import (
    BODY_NAMES,
    FOOT_GEOM_PATTERN,
    TIANGONG3_ACTION_SCALE,
    get_tiangong3_robot_cfg,
)
from supermimic_t3.paths import REWARD_JSON
from supermimic_t3.tasks import rewards

_DEFAULT_CFG = SceneEntityCfg("robot")


def _asset_obs(attr: str, *, subtract_origins: bool = False):
    def fn(env, asset_cfg: SceneEntityCfg = _DEFAULT_CFG):
        asset = env.scene[asset_cfg.name]
        val = getattr(asset.data, attr)
        return val - env.scene.env_origins if subtract_origins else val

    return fn


root_pos = _asset_obs("root_link_pos_w", subtract_origins=True)
root_ori = _asset_obs("root_link_quat_w")
root_lin_vel = _asset_obs("root_link_lin_vel_w")
root_ang_vel = _asset_obs("root_link_ang_vel_w")
joint_pos = _asset_obs("joint_pos")
joint_vel = _asset_obs("joint_vel")


def _add_term(terms: dict[str, ObservationTermCfg], name: str, func, **params) -> None:
    half = PROPRIO_NOISE_HALF_WIDTHS[name]
    kwargs: dict = {"func": func}
    if params:
        kwargs["params"] = params
    if half > 0:
        kwargs["noise"] = Unoise(n_min=-half, n_max=half)
    terms[name] = ObservationTermCfg(**kwargs)


def _sensor_actor_group() -> ObservationGroupCfg:
    """SuperMimic 的 actor 观测：只有真机可得的 proprio。"""
    terms: dict[str, ObservationTermCfg] = {}
    _add_term(terms, "projected_gravity", mdp.projected_gravity)
    _add_term(terms, "base_ang_vel", mdp.builtin_sensor, sensor_name="robot/imu_ang_vel")
    _add_term(terms, "joint_pos", mdp.joint_pos_rel, biased=True)
    _add_term(terms, "joint_vel", mdp.joint_vel_rel)
    _add_term(terms, "actions", mdp.last_action)
    return ObservationGroupCfg(
        terms=terms, concatenate_terms=True, enable_corruption=False
    )


def _goal_obs_group() -> ObservationGroupCfg:
    return ObservationGroupCfg(
        terms={
            "command": ObservationTermCfg(func=motion_command_window),
            "motion_anchor_pos_b": ObservationTermCfg(func=motion_anchor_pos_b),
            "motion_anchor_ori_b": ObservationTermCfg(func=motion_anchor_ori_b),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


def _full_state_group() -> ObservationGroupCfg:
    return ObservationGroupCfg(
        terms={
            "root_pos": ObservationTermCfg(func=root_pos),
            "root_ori": ObservationTermCfg(func=root_ori),
            "joint_pos": ObservationTermCfg(func=joint_pos),
            "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
            "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
            "joint_vel": ObservationTermCfg(func=joint_vel),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


def _reward_weights() -> dict:
    if REWARD_JSON.exists():
        return json.loads(REWARD_JSON.read_text(encoding="utf-8")).get("weights", {})
    return {}


def _add_spray_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    w = _reward_weights()
    # 只放 env 与 world-model 双写一致的项。path/torque/joint_margin/alive 先留作
    # 评估或二期（世界模型没有对应的 state，硬加会让奖励头错位）。
    cfg.rewards.update({
        "spray_nozzle": RewardTermCfg(
            func=rewards.spray_nozzle_error_exp, weight=float(w.get("nozzle", 2.0)),
            params={"std": float(w.get("sigma_nozzle_m", 0.03))},
        ),
        "spray_angle": RewardTermCfg(
            func=rewards.spray_angle_reward, weight=float(w.get("angle", 1.5)),
        ),
        "spray_standoff": RewardTermCfg(
            func=rewards.spray_standoff_reward, weight=float(w.get("standoff", 0.5)),
        ),
        "spray_base": RewardTermCfg(
            func=rewards.spray_base_stability, weight=float(w.get("base", 0.1)),
        ),
        "spray_vel_limit": RewardTermCfg(
            func=rewards.spray_joint_velocity_limit, weight=float(w.get("vel_limit", 0.5)),
        ),
        "spray_action_rate": RewardTermCfg(
            func=rewards.spray_action_rate_l2, weight=float(w.get("action_rate", -0.05)),
        ),
    })


def make_tiangong3_tracking_env_cfg(
    motion_file: str | list[str] | None = None,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_tracking_env_cfg()

    cfg.scene.entities = {"robot": get_tiangong3_robot_cfg()}

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    if TIANGONG3_ACTION_SCALE:
        joint_pos_action.scale = TIANGONG3_ACTION_SCALE

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.anchor_body_name = "robot_root"
    motion_cmd.body_names = BODY_NAMES
    if motion_file is not None:
        motion_cmd.motion_file = motion_file

    # 喷涂是固定站位：底座 xy 不随机化，否则喷涂奖励的绝对墙面目标会与
    # 参考 motion 的 root 偏开。只保留很小的 z/姿态扰动。
    motion_cmd.pose_range = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (-0.005, 0.005),
        "roll": (-0.02, 0.02),
        "pitch": (-0.02, 0.02),
        "yaw": (-0.02, 0.02),
    }
    # 固定站位不注入 root 速度扰动（确定性世界模型也不适合随机冲量）。
    motion_cmd.velocity_range = {
        k: (0.0, 0.0) for k in motion_cmd.velocity_range
    }

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_PATTERN
    cfg.events["base_com"].params["asset_cfg"].body_names = ("waist_pitch_link",)

    cfg.terminations["ee_body_pos"].params["body_names"] = (
        "ankle_roll_l_link",
        "ankle_roll_r_link",
        "wrist_roll_l_link",
        "wrist_roll_r_link",
    )

    cfg.viewer.body_name = "waist_pitch_link"
    cfg.episode_length_s = 30.0

    # T3 有 33 个 body / 34 个碰撞 geom，基类 G1 的 nconmax=35 不够
    # （实测 1 env 就 65 contacts）。留 2× 裕量。
    cfg.sim.nconmax = 128
    cfg.sim.njmax = 600

    # SuperMimic 论文口径：去掉自碰撞惩罚、关节限位降到 -2。
    cfg.rewards.pop("self_collisions", None)
    cfg.rewards["joint_limit"].weight = -2.0

    # 确定性世界模型吃不下随机冲量；push_robot 必须去掉。
    cfg.events.pop("push_robot", None)

    _add_spray_rewards(cfg)

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        motion_cmd.pose_range = {}
        motion_cmd.velocity_range = {}
        motion_cmd.sampling_mode = "start"

    return cfg


def tiangong3_gencoord_env_cfg(
    motion_file: str | list[str] | None = None,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """SuperMimic 训练入口用的 gencoord 观测组。"""
    cfg = make_tiangong3_tracking_env_cfg(motion_file=motion_file, play=play)

    cfg.commands["motion"].anchor_body_name = "robot_root"

    cfg.observations["actor"] = _sensor_actor_group()
    cfg.observations["full_state"] = _full_state_group()
    cfg.observations["goal"] = _goal_obs_group()

    # 只保留 SuperMimic 能进 sim context 的三个 DR。
    cfg.events = {
        name: term
        for name, term in cfg.events.items()
        if name in {"foot_friction", "base_com", "encoder_bias"}
    }

    cfg.rewards.pop("self_collisions", None)
    cfg.rewards["joint_limit"].weight = -2.0
    cfg.terminations.pop("ee_body_pos", None)
    return cfg
