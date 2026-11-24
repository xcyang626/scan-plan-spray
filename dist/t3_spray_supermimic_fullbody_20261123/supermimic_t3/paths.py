"""包内路径常量。所有脚本都用这里，避免硬编码 /home/yang。"""

from __future__ import annotations

from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]

# 天工3 MJCF（含喷枪 gun90 V2）
MJCF_DIR = PKG_ROOT / "g1-wall-spray" / "models" / "tiangong3_mjcf"
MJCF_GUN90 = MJCF_DIR / "tiangong3_airbrush_scene_gun90.xml"
MJCF_PLAIN = MJCF_DIR / "tiangong3_scene.xml"
MJCF_TRAINING = MJCF_DIR / "tiangong3_training.xml"
MJCF_MESHES = MJCF_DIR / "meshes"
MJCF_CONVEX = MJCF_DIR / "meshes_convex"

# URDF 包（碰撞凸包、关键参数）
URDF_DIR = PKG_ROOT / "tiangong3_urdf"
URDF_FILE = URDF_DIR / "urdf" / "tiangong3.urdf"
URDF_CONVEX = URDF_DIR / "meshes_convex"

# 规划器与计划
PLANNER_DIR = PKG_ROOT / "g1-wall-spray"
PLANS_DIR = PLANNER_DIR / "station" / "t3_plans"
BASELINE_PLAN = PLANS_DIR / "plan_20261029_nozzle_ns_pz099_v12_u4"
SHORT_PLAN = PLANS_DIR / "plan_CD_2row_fast_arc05_ikfix"
SOURCE_PLAN = PLANS_DIR / "plan_20261028_w5_opt"

# 默认配置
CONFIG_DIR = PKG_ROOT / "supermimic_t3" / "configs"
STAND_POSE_JSON = CONFIG_DIR / "stand_pose.json"
REWARD_JSON = CONFIG_DIR / "reward.json"
TRAIN_JSON = CONFIG_DIR / "train.json"

# 输出
MOTION_LIB_DIR = PKG_ROOT / "motion_lib"
LOGS_DIR = PKG_ROOT / "logs"
