#!/usr/bin/env python3
"""在 MuJoCo 原生窗口里回放新策略（SuperMimic-Spray-T3）。

复用 vendored supermimic 的 SuperMimicNativeViewer：它会同时画真值机器人
和世界模型预测的 ghost。Ctrl-C 或关窗口退出。

用法：
  cd .../vendor/supermimic
  PYTHONPATH=... uv run python ../../_eval_t3final/view_policy.py
"""

from __future__ import annotations

import argparse

from supermimic.scripts.viewers import SuperMimicNativeViewer, create_wm_vis_model

from t3final_common import build, make_env_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-steps", type=int, default=1_000_000)
    ap.add_argument("--task", default="motion", choices=["motion", "velocity"])
    args = ap.parse_args()

    cfg = make_env_cfg(play=True, clean_start=True)
    cfg.scene.num_envs = 1
    env, wm, actor, device = build(cfg)
    print(f"[INFO] device={device}, obs actor/full/goal = "
          f"{env.observation_space}", flush=True)

    viewer = SuperMimicNativeViewer(
        env=env,
        actor=actor,
        dynamics=wm.dynamics,
        representation=wm.representation,
        wm_vis_model=create_wm_vis_model(env.unwrapped.sim.mj_model),
        num_steps_rollout=args.num_steps,
        sim_context=wm.sim_context,
        task_specs=actor.task_specs,
        initial_task=args.task,
    )
    viewer.run()
    env.close()


if __name__ == "__main__":
    main()
