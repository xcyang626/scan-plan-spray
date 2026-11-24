"""喷涂奖励（env 侧）.

所有函数签名都是 mjlab RewardTermCfg 兼容的 `func(env, **params)`，返回 (num_envs,)。
world-model 侧的对应实现在 `spray_tracking_reward.py`；两边必须同口径。

约定：
- 角度 α = 喷雾轴与墙面的夹角，90°=垂直墙面；允许 α∈[60,90]。
- 喷雾轴 = wrist_roll_r_link 的局部 `nozzle_axis_wrist`（默认 -z）。
- 喷嘴点 = wrist_pos + R_wrist @ nozzle_offset_wrist（默认 [0,0.1,0]）。
"""

from __future__ import annotations

import json

import torch

from supermimic_t3.paths import REWARD_JSON


def _cfg() -> dict:
    if REWARD_JSON.exists():
        return json.loads(REWARD_JSON.read_text(encoding="utf-8"))
    return {}


def _cmd(env, name: str):
    return env.command_manager.get_term(name)


def _robot(env):
    return env.scene["robot"]


def _body_index(cmd, body_name: str) -> int:
    names = tuple(cmd.cfg.body_names)
    return names.index(body_name)


def _ref_body(cmd, attr: str, body_name: str) -> torch.Tensor:
    """参考 motion 的 body 量，shape (E, ...)。"""
    idx = _body_index(cmd, body_name)
    arr = getattr(cmd.motion, attr)          # (T, N_body, ...)
    return arr[cmd.time_steps][:, idx]


def _robot_body(env, cmd, attr: str, body_name: str) -> torch.Tensor:
    idx = _body_index(cmd, body_name)
    arr = getattr(_robot(env).data, attr)     # (E, N_all, ...)
    return arr[:, cmd.body_indexes][:, idx]


def _rotmat(quat: torch.Tensor) -> torch.Tensor:
    from mjlab.utils.lab_api.math import matrix_from_quat

    return matrix_from_quat(quat)


def _nozzle_offset(device, dtype) -> torch.Tensor:
    cfg = _cfg()
    return torch.tensor(cfg.get("nozzle_offset_wrist", [0.0, 0.1, 0.0]),
                        device=device, dtype=dtype)


def nozzle_pos(env, command_name: str = "motion", body_name: str = "wrist_roll_r_link") -> torch.Tensor:
    """机器人喷嘴点（世界系）。"""
    cmd = _cmd(env, command_name)
    p = _robot_body(env, cmd, "body_pos_w", body_name)
    R = _rotmat(_robot_body(env, cmd, "body_quat_w", body_name))
    return p + (R @ _nozzle_offset(p.device, p.dtype))


def _ref_nozzle_pos(cmd, body_name: str = "wrist_roll_r_link") -> torch.Tensor:
    """参考 motion 的喷嘴点（世界系）。"""
    p = _ref_body(cmd, "body_pos_w", body_name)
    q = _ref_body(cmd, "body_quat_w", body_name)
    return p + (_rotmat(q) @ _nozzle_offset(p.device, p.dtype))


def nozzle_axis(env, command_name: str = "motion", body_name: str = "wrist_roll_r_link") -> torch.Tensor:
    cfg = _cfg()
    axis = torch.tensor(cfg.get("nozzle_axis_wrist", [0.0, 0.0, -1.0]),
                        device=env.device, dtype=torch.float32)
    axis = axis / axis.norm().clamp_min(1e-9)
    cmd = _cmd(env, command_name)
    R = _rotmat(_robot_body(env, cmd, "body_quat_w", body_name))
    return R @ axis


def spray_nozzle_error_exp(
    env,
    command_name: str = "motion",
    body_name: str = "wrist_roll_r_link",
    std: float = 0.03,
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = _ref_nozzle_pos(cmd, body_name)
    rob = nozzle_pos(env, command_name, body_name)
    err = ((rob - ref) ** 2).sum(-1)
    return torch.exp(-err / (std ** 2))


def spray_nozzle_path_exp(
    env,
    command_name: str = "motion",
    body_name: str = "wrist_roll_r_link",
    std: float = 0.04,
) -> torch.Tensor:
    """到参考喷嘴轨迹的最近距离（允许时间上的滞后/超前）。

    用当前参考帧 ± 窗口内的最近点近似；窗口大小由 `path_window` 控制。
    """
    cmd = _cmd(env, command_name)
    idx = _body_index(cmd, body_name)
    ref_p = cmd.motion.body_pos_w[:, idx]            # (T, 3)
    ref_q = cmd.motion.body_quat_w[:, idx]           # (T, 4)
    off = _nozzle_offset(ref_p.device, ref_p.dtype)
    ref_all = ref_p + (_rotmat(ref_q) @ off)         # (T, 3) 参考喷嘴点
    rob = nozzle_pos(env, command_name, body_name)   # (E, 3)
    t = cmd.time_steps
    win = int(_cfg().get("path_window", 25))
    best = torch.full((env.num_envs,), float("inf"), device=env.device)
    T = ref_all.shape[0]
    for k in range(-win, win + 1):
        j = (t + k).clamp(0, T - 1)
        d = ((rob - ref_all[j]) ** 2).sum(-1)
        best = torch.minimum(best, d)
    return torch.exp(-best / (std ** 2))


def spray_angle_reward(
    env,
    command_name: str = "motion",
    body_name: str = "wrist_roll_r_link",
    angle_min_deg: float = 60.0,
    angle_zero_deg: float = 45.0,
    sigma_deg: float = 8.0,
) -> torch.Tensor:
    """α = 90° − angle(axis, wall normal)；α≥60 满，45–60 平滑，<45 零。"""
    cfg = _cfg()
    n = torch.tensor(cfg.get("wall_normal", [1.0, 0.0, 0.0]),
                     device=env.device, dtype=torch.float32)
    n = n / n.norm().clamp_min(1e-9)
    axis = nozzle_axis(env, command_name, body_name)
    cos_beta = (axis * n).sum(-1).clamp(-1.0, 1.0)
    alpha = 90.0 - torch.rad2deg(torch.arccos(cos_beta))
    # 60 以上 = 1；45–60 之间 exp 衰减；45 以下 = 0
    mid = torch.exp(-((angle_min_deg - alpha) / sigma_deg) ** 2)
    r = torch.where(alpha >= angle_min_deg, torch.ones_like(alpha), mid)
    r = torch.where(alpha < angle_zero_deg, torch.zeros_like(r), r)
    # 90° 小偏好，不强制
    r = r + 0.1 * cos_beta ** 2
    return r


def spray_standoff_reward(
    env,
    command_name: str = "motion",
    body_name: str = "wrist_roll_r_link",
    sigma: float = 0.025,
) -> torch.Tensor:
    cfg = _cfg()
    wall_x = float(cfg.get("wall_x", 0.70))
    target = float(cfg.get("standoff_target_m", 0.40))
    p = nozzle_pos(env, command_name, body_name)
    d = wall_x - p[:, 0]
    return torch.exp(-((d - target) / sigma) ** 2)


def spray_action_rate_l2(env) -> torch.Tensor:
    am = env.action_manager
    a = getattr(am, "action", None)
    prev = getattr(am, "prev_action", None)
    if a is None or prev is None:
        return torch.zeros(env.num_envs, device=env.device)
    return ((a - prev) ** 2).sum(-1)


def spray_base_stability(env, lin: float = 0.5, ang: float = 0.2, tilt: float = 0.5) -> torch.Tensor:
    r = _robot(env)
    data = r.data
    lin_v = getattr(data, "root_link_lin_vel_w", None)
    ang_v = getattr(data, "root_link_ang_vel_w", None)
    quat = getattr(data, "root_link_quat_w", None)
    out = torch.zeros(env.num_envs, device=env.device)
    if lin_v is not None:
        out = out - lin * (lin_v ** 2).sum(-1)
    if ang_v is not None:
        out = out - ang * (ang_v ** 2).sum(-1)
    if quat is not None:
        # 1 - z 轴竖直度；直立=0
        R = _rotmat(quat)
        out = out - tilt * (1.0 - R[:, 2, 2]).clamp(min=0.0)
    return out


def spray_joint_torque(env, scale: float = 1.0) -> torch.Tensor:
    data = _robot(env).data
    tau = getattr(data, "actuator_force", None)
    if tau is None:
        tau = getattr(data, "applied_torque", None)
    if tau is None:
        return torch.zeros(env.num_envs, device=env.device)
    return -scale * (tau ** 2).sum(-1)


def spray_joint_velocity_limit(env, max_vel: float = 2.5) -> torch.Tensor:
    qd = _robot(env).data.joint_vel
    return -((qd.abs() - max_vel).clamp(min=0.0) ** 2).sum(-1)


def spray_joint_limit(env, margin: float = 0.10) -> torch.Tensor:
    data = _robot(env).data
    q = data.joint_pos
    lim = getattr(data, "soft_joint_pos_limits", None)
    if lim is None:
        return torch.zeros(env.num_envs, device=env.device)
    lo, hi = lim.unbind(-1)
    return -(((lo + margin) - q).clamp(min=0.0) + (q - (hi - margin)).clamp(min=0.0)).sum(-1)


def spray_alive(env) -> torch.Tensor:
    """小 alive bonus；不做纯时间奖励，避免抢跑。"""
    return torch.ones(env.num_envs, device=env.device)
