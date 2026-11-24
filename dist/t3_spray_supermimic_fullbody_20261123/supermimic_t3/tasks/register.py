"""把 SuperMimic-Spray-T3 注册进 mjlab 任务表.

被 `vendor/supermimic/src/supermimic/tasks/__init__.py` 末尾的一行 import 触发：
    import supermimic_t3.tasks.register  # noqa: F401

训练时用：
    uv run python src/supermimic/scripts/train.py SuperMimic-Spray-T3 ...
"""

from __future__ import annotations

import os

import mjlab.tasks  # noqa: F401  确保 G1 tracking 任务已注册（rl_cfg 来源）
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from supermimic_t3.assets.tiangong3 import BODY_NAMES
from supermimic_t3.paths import MOTION_LIB_DIR
from supermimic_t3.tasks.env_cfg import tiangong3_gencoord_env_cfg
from supermimic_t3.tasks.spray_tracking_reward import install_spray_reward

BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"
TASK_ID = "SuperMimic-Spray-T3"


def default_motion_file() -> str:
    env = os.environ.get("T3_MOTION_FILE")
    if env:
        return env
    # 优先用 pilot 基线；没有就让 MotionLoader 报清晰的路径错误。
    candidate = MOTION_LIB_DIR / "pilot" / "plan_baseline.npz"
    return str(candidate)


def register_tiangong3_tasks(motion_file: str | list[str] | None = None) -> None:
    motion_file = motion_file or default_motion_file()
    rl_cfg = load_rl_cfg(BASE_TASK_ID)
    try:
        register_mjlab_task(
            task_id=TASK_ID,
            env_cfg=tiangong3_gencoord_env_cfg(motion_file=motion_file),
            play_env_cfg=tiangong3_gencoord_env_cfg(motion_file=motion_file, play=True),
            rl_cfg=rl_cfg,
        )
    except ValueError:
        # 已经注册过（重复 import）就忽略。
        pass


# world-model 奖励双写：env 里加了 spray_* 项，这里把同一组项加进
# supermimic.utils.tracking_reward，否则世界模型拟合的奖励会与 env 错位。
install_spray_reward(BODY_NAMES, wrist_body_name="wrist_roll_r_link")

# import 即注册；motion_file 可用 T3_MOTION_FILE 覆盖。
register_tiangong3_tasks()
