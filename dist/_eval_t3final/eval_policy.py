#!/usr/bin/env python3
"""策略 rollout 评估（沿用 t3 喷涂原评价体系）。

指标：
- 喷嘴跟踪误差 vs 参考 motion（世界系，mean / p95 / max）
- α（枪轴-墙面夹角）min / ≥60° 比例
- 站距 mean / 偏差 p95 / max
- 平滑：动作一阶差分、关节速度、喷嘴速度
- 稳定：摔倒/终止次数、root 高度范围、最大倾角
- 覆盖：u/v 范围

用法：
  ~/.../uv run python eval_policy.py --mode clean --steps 1500 --num-envs 4 --out clean.json
  ~/.../uv run python eval_policy.py --mode rsi   --steps 1500 --num-envs 4 --out rsi.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from supermimic.representations import extract_actor_goal
from supermimic.tasks.task_spec import build_actor_obs_td

from t3final_common import (
    WALL_X,
    WRIST_BODY,
    advance_history,
    build,
    make_env_cfg,
    nozzle_from,
)

from supermimic_t3.assets.tiangong3 import BODY_NAMES


def pct(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["clean", "rsi"], default="clean")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("eval_policy.json"))
    ap.add_argument("--episode-s", type=float, default=30.0)
    ap.add_argument("--noise", action="store_true", help="actor obs 加训练同款噪声")
    args = ap.parse_args()

    clean = args.mode == "clean"
    cfg = make_env_cfg(play=clean, clean_start=clean)
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = args.episode_s
    if args.noise:
        cfg.observations["actor"].enable_corruption = True

    env, wm, actor, device = build(cfg)
    rep = wm.representation
    unwrapped = env.unwrapped
    cmd = unwrapped.command_manager.get_term("motion")
    actor.set_slot_mix({"motion": 1.0})
    sim_ctx = wm.sim_context.read(unwrapped)
    E = args.num_envs
    wrist_idx = BODY_NAMES.index(WRIST_BODY)

    idx = torch.arange(E, device=device)
    origins = unwrapped.scene.env_origins

    def sim_ref():
        sim_p, sim_ax = nozzle_from(
            cmd.robot_body_pos_w[:, wrist_idx], cmd.robot_body_quat_w[:, wrist_idx]
        )
        ref_p, ref_ax = nozzle_from(
            cmd.body_pos_w[:, wrist_idx], cmd.body_quat_w[:, wrist_idx]
        )
        return sim_p, sim_ax, ref_p, ref_ax

    obs = env.get_observations()
    history = None
    fresh = torch.ones(E, dtype=torch.bool, device=device)
    prev_action = torch.zeros(E, actor.decoder[-1].out_features, device=device)

    errors, alphas, alphas_ref, stands, rwds = [], [], [], [], []
    rows_hist = []
    err_by_row, alpha_by_row, stand_by_row = {}, {}, {}
    action_rates, nozzle_speeds, joint_vels = [], [], []
    root_z, tilts, tsteps = [], [], []
    done_steps = []          # 终止（不含最后一步截断）
    reset_count = torch.zeros(E, dtype=torch.long, device=device)
    last_step = -1
    prev_noz = None
    t0 = time.time()

    with torch.no_grad():
        for t in range(args.steps):
            full_state = obs["full_state"]
            goal = obs["goal"]
            actor_obs = obs["actor"]
            aux = rep.extract_aux_state(full_state)
            rep_state = rep.represent(full_state)
            sensor = rep.compute_actor_sensor(
                rep_state, sim_ctx, sim_actor_obs=actor_obs
            )
            history = advance_history(history, sensor, fresh)
            fresh[:] = False
            actions = actor(
                build_actor_obs_td({"motion": extract_actor_goal(goal)}, history)
            )
            obs, rew, dones, _ = env.step(actions)
            last_step = t

            sim_p, sim_ax, ref_p, ref_ax = sim_ref()
            err = torch.linalg.norm(sim_p - ref_p, dim=-1)
            alpha = 90.0 - torch.rad2deg(
                torch.arccos((sim_ax * torch.tensor([1.0, 0, 0], device=device)).sum(-1).clamp(-1, 1))
            )
            alpha_ref = 90.0 - torch.rad2deg(
                torch.arccos((ref_ax * torch.tensor([1.0, 0, 0], device=device)).sum(-1).clamp(-1, 1))
            )
            stand = (WALL_X + origins[:, 0]) - sim_p[:, 0]

            errors.append(err.cpu().numpy())
            tsteps.append(cmd.time_steps.cpu().numpy())
            # 参考行号：v 从 0.5586 起每 0.1 m 一行（11 行）
            rows_now = torch.clamp(((ref_p[:, 2] - 0.5586) / 0.1).floor().long(), 0, 10)
            alphas.append(alpha.cpu().numpy())
            rows_hist.append(rows_now.cpu().numpy())
            for r_i in range(11):
                m = (rows_now == r_i).cpu().numpy()
                if m.any():
                    err_by_row.setdefault(r_i, []).append(err.cpu().numpy()[m])
                    alpha_by_row.setdefault(r_i, []).append(alpha.cpu().numpy()[m])
                    stand_by_row.setdefault(r_i, []).append(stand.cpu().numpy()[m])
            alphas_ref.append(alpha_ref.cpu().numpy())
            stands.append(stand.cpu().numpy())
            rwds.append(rew.cpu().numpy())
            action_rates.append((actions - prev_action).abs().mean(-1).cpu().numpy())
            prev_action = actions.clone()
            if prev_noz is not None:
                nozzle_speeds.append(
                    (torch.linalg.norm(sim_p - prev_noz, dim=-1) * 50.0).cpu().numpy()
                )
            prev_noz = sim_p.clone()
            joint_vels.append(unwrapped.scene["robot"].data.joint_vel.abs().cpu().numpy())

            root_z.append(
                (unwrapped.scene["robot"].data.root_link_pos_w[:, 2]).cpu().numpy()
            )
            from mjlab.utils.lab_api.math import matrix_from_quat

            R = matrix_from_quat(unwrapped.scene["robot"].data.root_link_quat_w)
            tilts.append(
                torch.rad2deg(torch.arccos(R[:, 2, 2].clamp(-1, 1))).cpu().numpy()
            )

            d = dones.bool()
            if d.any():
                reset_count += d.long()
                if t < args.steps - 1:
                    done_steps.append(int(d.sum()))
            fresh |= d
            if t % 500 == 0:
                dt = time.time() - t0
                print(
                    f"[{t:4d}/{args.steps}] err {err.mean()*1000:.1f}mm "
                    f"alpha_min {alpha.min():.1f} "
                    f"stand {stand.mean():.3f} "
                    f"dones {int(reset_count.sum())} ({dt:.0f}s)",
                    flush=True,
                )

    errors = np.concatenate(errors)
    alphas = np.concatenate(alphas)
    alphas_ref = np.concatenate(alphas_ref)
    stands = np.concatenate(stands)
    rwds = np.concatenate(rwds)
    action_rates = np.concatenate(action_rates)
    nozzle_speeds = np.concatenate(nozzle_speeds) if nozzle_speeds else np.array([0.0])
    joint_vels = np.concatenate(joint_vels)
    root_z = np.concatenate(root_z)
    tilts = np.concatenate(tilts)

    out = {
        "mode": args.mode,
        "steps": args.steps,
        "episode_s": args.episode_s,
        "num_envs": args.num_envs,
        "wall_time_s": round(time.time() - t0, 1),
        "nozzle_error_mm": {
            "mean": float(errors.mean() * 1000),
            "p95": pct(errors, 95) * 1000,
            "max": float(errors.max() * 1000),
        },
        "alpha_deg": {
            "min": float(alphas.min()),
            "mean": float(alphas.mean()),
            "p05": pct(alphas, 5),
            "ge60_ratio": float((alphas >= 60).mean()),
        },
        "alpha_ref_deg": {"min": float(alphas_ref.min())},
        "standoff_m": {
            "mean": float(stands.mean()),
            "min": float(stands.min()),
            "max": float(stands.max()),
        },
        "reward_per_step": {"mean": float(rwds.mean())},
        "smoothness": {
            "action_rate_mean": float(action_rates.mean()),
            "action_rate_p95": pct(action_rates, 95),
            "nozzle_speed_mps_mean": float(nozzle_speeds.mean()),
            "nozzle_speed_mps_p95": pct(nozzle_speeds, 95),
            "joint_vel_rad_s_max": float(joint_vels.max()),
            "joint_vel_rad_s_p99": pct(joint_vels, 99),
        },
        "coverage": {
            "time_steps_s": [float(np.concatenate(tsteps).min()) / 50.0,
                             float(np.concatenate(tsteps).max()) / 50.0],
            "rows_visited": sorted(int(x) for x in np.unique(np.concatenate(rows_hist))),
        },
        "per_row": {
            str(r): {
                "frames": int(sum(len(a) for a in err_by_row[r])),
                "err_mean_mm": float(np.concatenate(err_by_row[r]).mean() * 1000),
                "err_p95_mm": pct(np.concatenate(err_by_row[r]), 95) * 1000,
                "alpha_min_deg": float(np.concatenate(alpha_by_row[r]).min()),
                "standoff_mean_m": float(np.concatenate(stand_by_row[r]).mean()),
            }
            for r in sorted(err_by_row)
        },
        "stability": {
            "root_z_min": float(root_z.min()),
            "root_z_max": float(root_z.max()),
            "tilt_deg_max": float(tilts.max()),
            "termination_events": int(sum(done_steps)),
            "termination_steps": done_steps,
            "resets_per_env": reset_count.cpu().tolist(),
            "falls": int(sum(done_steps)),
        },
        "actions": {
            "abs_max": float(prev_action.abs().max()),
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    env.close()


if __name__ == "__main__":
    main()
