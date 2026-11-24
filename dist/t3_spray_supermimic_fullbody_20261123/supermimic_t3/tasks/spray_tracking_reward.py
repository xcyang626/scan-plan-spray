"""world-model 侧的喷涂奖励：包装官方 tracking_reward，加同样的喷涂项.

为什么必须双写：
- 仿真 env 的 reward manager 算一份；
- SuperMimic 的 `representation.compute_wm_reward_from_reference` 调
  `supermimic.utils.tracking_reward.tracking_reward` 算另一份（给世界模型拟合奖励头）。
两边不一致，世界模型会学到一个错位的奖励，BPTT 的策略梯度也会错。

用法（在训练脚本/注册模块里，env 建好之前）：
    from supermimic_t3.tasks.spray_tracking_reward import install_spray_reward
    install_spray_reward(
        body_names=("robot_root", ..., "wrist_roll_r_link", ...),
        wrist_body_name="wrist_roll_r_link",
        wall_normal=(1, 0, 0), wall_x=0.70, standoff=0.40,
    )
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import torch

from supermimic_t3.paths import REWARD_JSON


@dataclass
class SprayRewardCfg:
    wrist_idx: int
    nozzle_offset: tuple[float, float, float] = (0.0, 0.1, 0.0)
    wall_normal: tuple[float, float, float] = (1.0, 0.0, 0.0)
    wall_x: float = 0.70
    standoff_target: float = 0.40
    sigma_nozzle: float = 0.03
    sigma_standoff: float = 0.025
    angle_min_deg: float = 60.0
    angle_zero_deg: float = 45.0
    sigma_angle_deg: float = 8.0
    w_nozzle: float = 2.0
    w_angle: float = 1.5
    w_standoff: float = 0.5
    w_base_lin: float = 0.05
    w_base_ang: float = 0.02
    w_base_tilt: float = 0.05
    w_vel_limit: float = 0.5
    w_action_rate: float = -0.05
    max_joint_vel: float = 2.5


_CFG: SprayRewardCfg | None = None


def _load_cfg_from_json(wrist_idx: int) -> SprayRewardCfg:
    data = json.loads(REWARD_JSON.read_text(encoding="utf-8")) if REWARD_JSON.exists() else {}
    w = data.get("weights", {})
    base = float(w.get("base", 0.1))
    return SprayRewardCfg(
        wrist_idx=wrist_idx,
        nozzle_offset=tuple(data.get("nozzle_offset_wrist", (0.0, 0.1, 0.0))),
        wall_normal=tuple(data.get("wall_normal", (1.0, 0.0, 0.0))),
        wall_x=float(data.get("wall_x", 0.70)),
        standoff_target=float(data.get("standoff_target_m", 0.40)),
        sigma_nozzle=float(data.get("sigma_nozzle_m", 0.03)),
        sigma_standoff=float(data.get("sigma_standoff_m", 0.025)),
        angle_min_deg=float(data.get("angle_min_deg", 60.0)),
        angle_zero_deg=float(data.get("angle_zero_deg", 45.0)),
        sigma_angle_deg=float(data.get("sigma_angle_deg", 8.0)),
        w_nozzle=float(w.get("nozzle", 2.0)),
        w_angle=float(w.get("angle", 1.5)),
        w_standoff=float(w.get("standoff", 0.5)),
        # env 的 spray_base_stability 内部系数是 0.5/0.2/0.5，再乘 reward weight。
        w_base_lin=0.5 * base,
        w_base_ang=0.2 * base,
        w_base_tilt=0.5 * base,
        w_vel_limit=float(w.get("vel_limit", 0.5)),
        w_action_rate=float(w.get("action_rate", -0.05)),
    )


def tracking_reward_with_spray(original, *args, **kwargs):
    """先算官方 tracking_reward，再加喷涂项（全部是 state/goal 的函数）。"""
    base = original(*args, **kwargs)
    if _CFG is None:
        return base

    # 官方签名（位置参数）：
    # aux_state, pred_pos, pred_rot_mat, pred_lin_vel, pred_ang_vel,
    # joint_state, action, last_action, target_pos, target_quat,
    # target_lin_vel, target_ang_vel, soft_joint_pos_limits, dt
    (aux_state, pred_pos, pred_rot_mat, pred_lin_vel, pred_ang_vel,
     joint_state, action, last_action, target_pos, target_quat,
     target_lin_vel, target_ang_vel, soft_joint_pos_limits, dt) = args

    from mjlab.utils.lab_api.math import matrix_from_quat

    cfg = _CFG
    idx = cfg.wrist_idx
    device = pred_pos.device
    dtype = pred_pos.dtype
    n = torch.tensor(cfg.wall_normal, device=device, dtype=dtype)
    n = n / n.norm().clamp_min(1e-9)
    off = torch.tensor(cfg.nozzle_offset, device=device, dtype=dtype)

    pred_R = pred_rot_mat[:, idx]
    ref_R = matrix_from_quat(target_quat[:, idx])
    pred = pred_pos[:, idx] + (pred_R @ off)
    ref = target_pos[:, idx] + (ref_R @ off)
    r_nozzle = torch.exp(-((pred - ref) ** 2).sum(-1) / (cfg.sigma_nozzle ** 2))

    axis = -pred_R[:, :, 2]
    cos_beta = (axis * n).sum(-1).clamp(-1.0, 1.0)
    alpha = 90.0 - torch.rad2deg(torch.arccos(cos_beta))
    mid = torch.exp(-((cfg.angle_min_deg - alpha) / cfg.sigma_angle_deg) ** 2)
    r_angle = torch.where(alpha >= cfg.angle_min_deg, torch.ones_like(alpha), mid)
    r_angle = torch.where(alpha < cfg.angle_zero_deg, torch.zeros_like(r_angle), r_angle)
    r_angle = r_angle + 0.1 * cos_beta ** 2

    standoff = cfg.wall_x - pred[:, 0]
    r_standoff = torch.exp(-((standoff - cfg.standoff_target) / cfg.sigma_standoff) ** 2)

    r_stab = (
        -cfg.w_base_lin * (pred_lin_vel[:, 0] ** 2).sum(-1)
        - cfg.w_base_ang * (pred_ang_vel[:, 0] ** 2).sum(-1)
        - cfg.w_base_tilt * (1.0 - pred_rot_mat[:, 0, 2, 2]).clamp(min=0.0)
    )

    _, qd = joint_state.chunk(2, dim=-1)
    r_vel = -cfg.w_vel_limit * ((qd.abs() - cfg.max_joint_vel).clamp(min=0.0) ** 2).sum(-1)
    r_action = cfg.w_action_rate * ((action - last_action) ** 2).sum(-1)

    extra = (
        cfg.w_nozzle * r_nozzle
        + cfg.w_angle * r_angle
        + cfg.w_standoff * r_standoff
        + r_vel
        + r_action
    )
    return base + dt * (extra + r_stab)


def install_spray_reward(
    body_names: tuple[str, ...],
    wrist_body_name: str = "wrist_roll_r_link",
    **overrides,
) -> SprayRewardCfg:
    """monkey-patch 官方 tracking_reward；返回生效的配置。"""
    global _CFG
    idx = tuple(body_names).index(wrist_body_name)
    cfg = _load_cfg_from_json(idx)
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise AttributeError(f"未知 SprayRewardCfg 字段: {k}")
        setattr(cfg, k, v)
    _CFG = cfg

    import supermimic.representations as rep_mod
    import supermimic.utils.tracking_reward as tr_mod

    original = tr_mod.tracking_reward

    def patched(*args, **kwargs):
        return tracking_reward_with_spray(original, *args, **kwargs)

    tr_mod.tracking_reward = patched
    rep_mod.tracking_reward = patched
    return cfg


def current_cfg() -> SprayRewardCfg | None:
    return _CFG
