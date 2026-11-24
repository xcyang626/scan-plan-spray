#!/usr/bin/env python3
"""新策略包 t3_spray_final_policy_20261124 的公共加载逻辑。

不修改原包：只通过 PYTHONPATH 使用 supermimic_t3，用 vendored supermimic 的
build_world_model/build_actor 按 checkpoint 实际结构重建（2048×3 / 2048-1024-512-256）。

注意：包内 supermimic_t3/tasks/rewards.py 引用了 MotionLoader.body_pos_w，但
vendored mjlab 的 MotionLoader 只有 body_state()，没有这个属性（训练机上的版本
可能与包内不一致）。本脚本在构建 env 时移除 spray_* 奖励项，评估指标全部由
本脚本用 MotionCommand 的公开属性重算，避免踩这个包内 bug。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PKG = Path("/home/yang/桌面/scan-plan-spray/dist/t3_spray_supermimic_fullbody_20261123")
NEW = Path("/home/yang/桌面/scan-plan-spray/dist/_inspect_t3final/t3_spray_final_policy_20261124")

if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

from supermimic.representations import extract_actor_goal  # noqa: E402
from supermimic.runners.supermimic_runner import (  # noqa: E402
    SuperMimicRunnerCfg,
    build_actor,
    build_world_model,
)
from supermimic.tasks.task_spec import build_actor_obs_td  # noqa: E402
from supermimic_t3.tasks.env_cfg import tiangong3_gencoord_env_cfg  # noqa: E402

MOTION_NPZ = NEW / "trajectory/motion/plan_0p7x1p0_35cm.npz"
MOTION_META = NEW / "trajectory/motion/plan_0p7x1p0_35cm.json"
POLICY_DIR = NEW / "policy"
WALL_X = 0.70
NOZZLE_OFFSET = (0.0, 0.1, 0.0)
NOZZLE_AXIS = (0.0, 0.0, -1.0)
WRIST_BODY = "wrist_roll_r_link"
HISTORY = 10


def runner_cfg() -> SuperMimicRunnerCfg:
    """按 checkpoint 实际结构重建；train.json 里写的是缩放版，与权重不符。"""
    return SuperMimicRunnerCfg(
        representation="gencoord",
        actor_obs="proprio",
        history_length=HISTORY,
        dynamics_hidden_dims=(2048, 2048, 2048),
        actor_hidden_dims=(2048, 1024, 512, 256),
        latent_dim=32,
        slot_mix={"motion": 1.0, "velocity": 0.0},
        sampling_mode="start",
    )


def make_env_cfg(*, play: bool, clean_start: bool = False):
    cfg = tiangong3_gencoord_env_cfg(motion_file=str(MOTION_NPZ), play=play)
    # 包内 spray 奖励引用了不存在的 MotionLoader.body_pos_w；评估/回放不需要它们。
    for k in [k for k in cfg.rewards if k.startswith("spray_")]:
        cfg.rewards.pop(k)
    if clean_start:
        cmd = cfg.commands["motion"]
        cmd.joint_position_range = (0.0, 0.0)
        cmd.sampling_mode = "start"
        cmd.pose_range = {}
        cmd.velocity_range = {}
    return cfg


def build(env_cfg, device: str | None = None):
    configure_torch_backends()
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
    cfg = runner_cfg()
    wm = build_world_model(cfg, env, device)
    wm.load_bundle(torch.load(POLICY_DIR / "world_model.pt", map_location=device))
    wm.dynamics.eval()
    actor = build_actor(cfg, wm, device)
    actor.load_state_dict(torch.load(POLICY_DIR / "actor.pt", map_location=device))
    actor.eval()
    return env, wm, actor, device


def advance_history(history, sensor, fresh):
    """history: (E,H,D) or None; fresh: (E,) bool rows to re-seed."""
    E = sensor.shape[0]
    if history is None:
        return sensor.unsqueeze(1).repeat(1, HISTORY, 1)
    history = history.clone()
    if fresh.any():
        history[fresh] = sensor[fresh].unsqueeze(1).repeat(1, HISTORY, 1)
    history[~fresh] = torch.cat([history[~fresh, 1:], sensor[~fresh].unsqueeze(1)], dim=1)
    return history


def nozzle_from(wrist_pos, wrist_quat, *, devices_match=True):
    """世界系喷嘴点 + 喷雾轴（+x 为墙法线）。"""
    from mjlab.utils.lab_api.math import matrix_from_quat

    R = matrix_from_quat(wrist_quat)
    off = torch.tensor(NOZZLE_OFFSET, device=wrist_pos.device, dtype=wrist_pos.dtype)
    ax = torch.tensor(NOZZLE_AXIS, device=wrist_pos.device, dtype=wrist_pos.dtype)
    ax = ax / ax.norm().clamp_min(1e-9)
    return wrist_pos + R @ off, R @ ax


def load_motion_meta():
    return json.loads(MOTION_META.read_text(encoding="utf-8"))
