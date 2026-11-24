# 天工3 全身喷涂 · SuperMimic 迁移包

> 目标：把天工3（31 DoF）墙面喷涂做成**全身强化学习**任务：喷涂轨迹/角度/覆盖作为奖励，
> 动作平滑与全身稳定作为约束；训练方法用 **SuperMimic**（可微世界模型 + BPTT）。
>
> **先读 [`PLAN.md`](PLAN.md)**：完整任务定义、奖励、资产、训练、实机路线、风险与工期。
> 本 README 只讲“包里有什么、怎么跑、哪些已经验证过”。

---

## 1. 包里有什么

| 目录/文件 | 内容 |
|---|---|
| `PLAN.md` | **全身版计划与可行性分析**（核心文档） |
| `supermimic_t3/` | 天工3 的 mjlab 资产、tracking env、喷涂奖励、动作库转换、评估、部署适配 |
| `g1-wall-spray/` | 现有规划器（`scripts/`）、天工3 MJCF/喷枪、代表性 `t3_plans`、喷嘴多任务控制文档 |
| `tiangong3_urdf/` | 天工3 URDF + 凸包/手部 mesh + 关键参数（视觉 mesh 软链到 MJCF 目录，避免 137M 重复） |
| `vendor/supermimic/` | 官方 SuperMimic 快照（commit `5fb92297`，Apache-2.0） |
| `vendor/mjlab_research/` | 官方 SuperMimic 的 mjlab 扩展（73M，**已随包**；缺失时用 `setup/clone_official.sh` 补） |
| `setup/` | 环境、补丁、资产检查、烟测、训练入口 |
| `motion_lib/pilot/plan_baseline.npz` | 已生成的基线动作（8343 帧 / 166.9 s / 全 31 关节） |

---

## 2. 已经在本机验证过的

| 项 | 结果 |
|---|---|
| 训练 MJCF 生成 | `tiangong3_training.xml`：34 body / 32 joint（31 铰链 + free）/ 74 geom / 9 site（含 IMU） |
| 基线 plan -> 全 31 关节 motion | 8343 帧 / 166.9 s / 50 Hz；喷嘴 FK vs plan **mean 0.01 mm，max 0.22 mm** |
| 腿 IK 闭环 | 用 `tiangong3_kinematics.leg_ik`，骨盆 0.99 m，误差 < 5 mm |
| env cfg | 可构建：31 维动作、喷涂奖励 10 项、actor/full_state/goal 观测组 |
| 资产检查 | `setup/verify_assets.py` 全过（URDF 31 关节、39 collision、凸包、MJCF、plan、motion） |

**未在本机验证**：SuperMimic 训练本身。`mjlab_research` 已随包，但本机现有的
`unitree_rl_mjlab` conda 环境里 Warp 1.12.1 与它不兼容（`wp.LOG_INFO` 缺失）；
必须用 `setup/setup_env.sh` 的 `uv sync` 建官方环境，不要复用旧 conda 环境。
另外，系统自带的 `mjlab` **不够**——官方 SuperMimic 的 `MotionLoader` 扩展
（`motion_ends` / `body_state`）只在 `mjlab_research` 里；用系统 mjlab 会在
`ObservationManager` 处报 `'MotionLoader' object has no attribute 'motion_ends'`。
目标机上第一件事是 `setup/setup_env.sh`，然后跑 pilot。

---

## 3. 目标机快速开始

```bash
# 0) 解包
tar -xzf t3_spray_supermimic_fullbody_20261123.tar.gz
cd t3_spray_supermimic_fullbody_20261123

# 1) 资产/动作库自检（只需 numpy/mujoco）
python setup/verify_assets.py

# 2) 拉官方依赖（有网；国内先 export https_proxy=...）
bash setup/clone_official.sh
bash setup/setup_env.sh          # uv sync + 资产检查

# 3) 把 T3 任务挂进 vendored SuperMimic
bash setup/apply_t3_patch.sh

# 4) 训练 pilot（512 envs；先 30k iterations）
bash setup/run_train.sh SuperMimic-Spray-T3 \
  --num-envs 512 \
  --motion-file motion_lib/pilot/plan_baseline.npz \
  --runner.max-iterations 30000
```

> 官方 `train.py` 用 `tyro` 解析；`--runner.max-iterations` 这类参数以官方版本为准。
> 如果 `mjlab_research` 的 `MotionLoader` 不支持单个文件之外的列表，先把多个 npz
> 用逗号拼成一个 `--motion-file`（官方 `train.py` 支持逗号分隔）。

---

## 4. 从零生成动作库

```bash
cd g1-wall-spray

# 4.1 现有 24 号规划器：喷嘴零空间基线（166.9 s / 8 行 / 0.70 m）
python scripts/24_nozzle_nullspace.py \
  --src station/t3_plans/plan_20261028_w5_opt \
  --out station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4 \
  --pelvis-z 0.99 --upsample 4 --v-h 0.035 --v-v 0.12 --tau-trans 0.08 --t-min 0.02

cd ..
# 4.2 转全 31 关节 motion
python supermimic_t3/motion/convert_plan.py \
  --plan g1-wall-spray/station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4 \
  --out motion_lib/pilot/plan_baseline.npz
```

角度变体（60/70/80°）需要给 24 号脚本加 `--spray-angle-deg`，用
`supermimic_t3/motion/angle_variants.py` 的 `tilt_axis()` 倾斜目标轴后重跑 IK；
包内没有直接改 24，避免破坏已验收的 90° 基线。

---

## 5. 关键约束：全身训练 vs 真机接口

- **仿真全身**：31 维动作、浮动基座、双脚接触，SuperMimic 直接训。
- **真机**：现有播放器只允许 `/hric/robot/stand_cmd`（高度/roll/pitch/yaw）和
  `/arm/cmd`（右臂 7 关节），**禁止** `/waist/cmd`、`/leg/cmd`。
- 两条落地路线：
  - **B（推荐先走）**：全身教师 → 上半身 + 骨盆高学生蒸馏；`supermimic_t3/deploy/upper_body_adapter.py`
    已能把 31 关节 motion 裁成 vendor 播放器的 v3 JSON。
  - **A（高风险）**：新开 `/waist/cmd` + `/leg/cmd` 全身通道；见
    `supermimic_t3/deploy/full_body_topics.md`，必须先做独立安全验证。

---

## 6. 目录速查

```text
supermimic_t3/
├── assets/tiangong3.py              # EntityCfg + 执行器/碰撞/站姿
├── assets/build_training_xml.py     # gun90 视觉 MJCF -> 训练 MJCF（凸包+sites）
├── tasks/env_cfg.py                 # tracking + 喷涂奖励
├── tasks/rewards.py                 # env 侧奖励
├── tasks/spray_tracking_reward.py   # world-model 侧奖励（双写）
├── tasks/register.py                # SuperMimic-Spray-T3 注册
├── motion/convert_plan.py           # q10 + 骨盆 -> 全 31 关节 motion
├── motion/make_library.py           # 批量转换
├── motion/angle_variants.py         # 60–90° 轴倾斜工具
├── eval/metrics.py                  # 动作库/策略指标
├── deploy/upper_body_adapter.py     # 31 关节 -> 19 上半身 + 骨盆高（vendor JSON）
├── deploy/full_body_topics.md       # 路线 A 说明
└── configs/                         # stand_pose / reward / train
```

---

## 7. 迁移

见 [`TRANSFER.md`](TRANSFER.md)。简版：

```bash
tar -czf t3_spray_supermimic_fullbody_20261123.tar.gz t3_spray_supermimic_fullbody_20261123
sha256sum t3_spray_supermimic_fullbody_20261123.tar.gz
scp ... user@target:/path/
```

---

## 8. 许可

- SuperMimic：Apache-2.0（`vendor/supermimic/LICENSE`）。
- mjlab / mjlab_research：Apache-2.0。
- 天工3 资产/规划器：项目内部使用；对外发布前确认厂商许可。
- 本项目代码：沿用 `scan-plan-spray` 的 MIT。
