# 天工3 全身喷涂强化学习（SuperMimic）计划与可行性分析

> 版本：2026-11-23  
> 目标机器人：天工3（Tiangong 3.0 V3，31 个驱动关节，浮动基座）  
> 方法：SuperMimic（可微世界模型 + 想象 rollout BPTT + actor-critic）  
> 任务：墙面之字形喷涂，喷嘴轨迹/角度/覆盖作为奖励，动作平滑与全身稳定作为约束  
> 本文件是**可执行计划**，不是论文综述；配套代码见 `supermimic_t3/`，资产见 `assets/`、`tiangong3_urdf/`、`g1-wall-spray/`。

---

## 0. 三句话结论

1. **全身 31 维在仿真里可行，而且值得做**：现有几何规划器已经能给出 1–2 mm 的喷嘴参考，SuperMimic 可以用单卡把“动作族跟踪 + 抗扰 + 平滑”学出来；本机 16 GB 5080 需要缩规模，但不是不能跑。
2. **SuperMimic 不是轨迹规划器**：它学的是“跟踪参考动作”的策略。喷涂的全局覆盖仍由几何规划器/覆盖规划器负责；RL 负责在动力学约束下把参考执行得更稳、更平滑、更能抗扰，并在 60–90° 角度带内自由调整。
3. **真机全身控制目前没有安全通道**：现有播放器只允许 `/hric/robot/stand_cmd` 和 `/arm/cmd`，明确禁止 `/waist/cmd`、`/leg/cmd`。所以全身训练是**仿真主线**；上实机必须二选一：  
   - A. 新开低层关节通道（需要独立安全验证）；  
   - B. 把全身教师策略蒸馏成“19 个上半身关节 + 骨盆高”的可执行学生策略（推荐先走 B）。

---

## 1. 任务定义

### 1.1 几何与角度口径

沿用 `g1-wall-spray/docs/喷嘴多任务控制/README.md` 的定稿几何：

- 墙面：`x = 0.70 m`，法线 `n = +x`；
- 喷嘴：`wrist_roll_r_link` 上固定 10 cm 喷嘴，喷嘴点 `p_n = p_w + R_w·(0, 0.10, 0)`；
- 喷雾轴：喷嘴 link 的 `-z`（90° 行 = 世界 `+x`）；
- 基线计划：8 行 / 0.70 m 带宽 / 0.95–1.65 m / 166.9 s，喷嘴误差 max 1.95 mm、墙面落点 max 3.72 mm；
- 当前基线全 90°；本计划允许 **60–90°**。

**角度定义（本计划采用）**：

```text
α = 喷雾轴与墙面的夹角（90° = 垂直墙面）
β = 喷雾轴与墙面法线的夹角 = 90° − α
允许：α ∈ [60°, 90°]  ⇔  β ∈ [0°, 30°]
```

- `α ≥ 60°` 满奖励；`45° ≤ α < 60°` 平滑衰减；`α < 45°` 零奖励并触发软惩罚；
- 90° 不强制，只给 `0.1·cos²β` 的小偏好，避免策略为了平滑而长期大角度斜喷；
- 若你实际要的是 `β ∈ [60°, 90°]`（大角度斜喷），只需把奖励里的 `α` 换成 `β`；但喷涂质量上不推荐，需先确认。

### 1.2 全身 MDP

| 项 | 设计 | 说明 |
|---|---|---|
| 机器人 | 天工3，31 个铰链 + 浮动基座 | 39 个 link；喷嘴固定在右腕 |
| 控制频率 | 50 Hz（物理 200 Hz，decimation=4） | 与 SuperMimic/BeyondMimic 对齐 |
| 动作 | 31 维关节位置目标（归一化） | `q_cmd = q_default + scale·a`；scale 按执行器力矩/刚度定 |
| 观测 | 关节位置/速度、基座 IMU、投影重力、上一动作、参考窗口 K=10、锚点相对位姿 | 全部真机可得，无 privileged |
| 参考 | 规划器 `trajectory.npz` 的关节/机体/喷嘴轨迹 | 动作库由现有 `24_nozzle_nullspace.py` 生成 |
| Episode | 20–60 s 窗口，从 60–170 s 长 clip 中采样 | 用 return-based reset sampling 聚焦难段 |
| 终止 | 摔倒/倾角、关节限位、喷嘴撞墙、偏离路径、角度持续过低 | 与奖励同向 |

### 1.3 全身动作空间

一期直接做 **31 维**，不做上半身裁剪：

- 腿 12：`hip_pitch/roll/yaw`、`knee_pitch`、`ankle_pitch/roll` ×2；
- 腰 3：`waist_yaw/roll/pitch`；
- 臂 14：`shoulder_pitch/roll/yaw`、`elbow_pitch/yaw`、`wrist_pitch/roll` ×2；
- 头 2：`head_yaw/pitch`（可锁，但保留在动作里，用惩罚抑制乱动）。

动作缩放按执行器组给：

```text
scale_j = 0.25 * effort_limit_j / stiffness_j
```

`stiffness/damping/armature` 从天工电机参数标定；没有完整参数时，先用“10 Hz 自然频率 + 阻尼比 2”的工程值，再通过实机跟踪误差做域随机化（见 §4.3）。

---

## 2. 奖励函数

奖励分三层：**轨迹层**（必须）、**质量层**（角度/距离/覆盖）、**约束层**（平滑/稳定/限位）。所有项都写成 `(state, action, goal)` 的函数，保证世界模型能预测。

### 2.1 轨迹层（主任务）

| 项 | 公式 | 初始权重 | 说明 |
|---|---|---|---|
| 喷嘴位置跟踪 | `exp(−‖p_n − p_n*‖² / 2σ_p²)` | 2.0 | σ_p 从 50 mm 课程退火到 15 mm |
| 路径距离 | `exp(−d_path² / 2σ_path²)` | 1.0 | `d_path` = 到参考折线的最近距离，允许滞后/超前 |
| 进度 | `clip(Δs / (v_ref·Δt), 0, 1.5)` | 0.5 | 防原地磨蹭；不要给纯时间奖励 |
| 机体跟踪 | BeyondMimic 的 body pos/ori/lin vel/ang vel（pelvis、torso、肩、肘、腕、踝、喷嘴） | 各 1.0 | 保持自然全身姿态，防止只动右臂 |

### 2.2 质量层

| 项 | 公式 | 初始权重 | 说明 |
|---|---|---|---|
| 角度 | `α≥60°` 满；`45–60°` 平滑；`<45°` 0；加 `0.1·cos²β` | 1.5 | 60–90° 都接受 |
| 工作距离 | `exp(−(d − d*)² / 2σ_d²)` | 0.5 | `d*` 取规划器的工作距离（0.30–0.40 m） |
| 覆盖（二期） | 墙面网格新覆盖面积 − 重叠惩罚 | 0.5–1.0 | 需要把 coverage grid 放进 state；见 §2.4 |
| 完成 | clip 末段 `exp(−‖p_n−p_n*‖²/2σ²)` | 2.0 | 收尾稳定 |

### 2.3 约束层

| 项 | 公式 | 初始权重 | 说明 |
|---|---|---|---|
| 动作变化率 | `−w_ar‖a_t−a_{t−1}‖²` | 0.10–0.30 | 第一平滑旋钮 |
| 动作二阶差分 | `−w_as‖a_t−2a_{t−1}+a_{t−2}‖²` | 0.10–0.20 | 抑制换向抖动；不要用关节 jerk |
| 关节速度 | `−w_v Σ relu(|q̇|−q̇_max)²` | 0.5 | `q̇_max` 取实机 watchdog 的 50–70% |
| 关节限位 | `−w_l Σ relu(margin−dist_to_limit)²` | 0.5 | 留 0.1 rad 裕量 |
| 力矩 | `−w_τ Σ(τ/τ_max)²` | 0.0015–0.005 | 远离饱和 |
| 基座稳定 | `−w_b(‖v_base‖²+‖ω_base‖²) − w_tilt·tilt²` | 0.05–0.3 | 全身重点；防止手臂把底座带晃 |
| 脚滑/脚离地 | 接触力/脚速惩罚（若脚在地面） | 0.1–0.5 | 只在全身训练启用 |
| 自碰撞 | 接触力阈值惩罚 | 0.5–2.0 | 肩/肘/躯干/喷嘴 |

### 2.4 覆盖奖励（二期）

“喷涂轨迹作为奖励”如果指**覆盖**，需要：

- 墙面网格：建议 2.0 m × 1.2 m，5 cm 一格（40×24），或低分辨率 20×12；
- 喷幅沉积：高斯/抛物线核，参数从现有喷幅实测标定（行距 0.10 m，喷幅约 0.15–0.20 m）；
- 每步更新网格，奖励 `新覆盖面积 − λ·重叠面积`；
- 网格必须进 world model 的 state（或作为低维覆盖率特征），否则世界模型无法预测奖励；
- 一期先用“路径距离 + 进度 + 角度 + 距离”代替，覆盖只做评估；二期再加网格。

> **一期双写范围**：env 与 world-model 奖励只放两边都能从 `(state, action, goal)` 算的项：
> `nozzle / angle / standoff / base(lin,ang,tilt) / vel_limit / action_rate`。
> `path`（最近路径距离）需要路径窗口、`coverage` 需要网格进 state、`torque` 不在
> state 里——这三项先做**评估指标或二期**，不要直接塞进训练奖励，否则世界模型的
> 奖励头会学到一个 env 有、它预测不出来的量。

### 2.5 终止条件

| 条件 | 阈值 | 说明 |
|---|---|---|
| 基座高度偏差 | `|Δz| > 0.25 m` | 与 BeyondMimic 一致 |
| 基座倾角 | `tilt > 0.8`（约 78°） | 摔倒 |
| 喷嘴撞墙 | `d < 0.05 m` | 安全 |
| 偏离路径 | `d_path > 0.15 m` 持续 0.2 s | 任务失败 |
| 角度 | `α < 40°` 持续 0.2 s | 质量失败 |
| 关节限位/速度 | 超过软限位 | 安全 |

---

## 3. 参考动作库

### 3.1 现有可复用资产

- `g1-wall-spray/scripts/24_nozzle_nullspace.py`：喷嘴零空间 QP 基线，输入源计划，输出 `trajectory.npz`；
- `g1-wall-spray/station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4/`：166.9 s / 8 行 / 0.70 m 基线；
- `plan_20261028_w5_opt/`：源计划；
- `plan_CD_2row_fast_arc05_ikfix/`：短 2 行计划（54.5 s），适合快速 pilot；
- `g1-wall-spray/scripts/05_export_tiangong.py`、`07_export_tiangong_real.py`：qpos / 真机 CSV 导出。

### 3.2 动作库规模

| 阶段 | clip 数 | 总时长 | 用途 |
|---|---:|---:|---|
| Pilot | 50 | 约 2 h | 跑通训练/奖励/评估 |
| Full | 200–500 | 10–40 h | 覆盖不同墙高/带宽/角度/速度 |
| 消融 | 50–100 | 2–8 h | tracking / +angle / +coverage / +smooth 对比 |

### 3.3 变体维度

- 墙高：0.8–1.8 m；
- 带宽：0.4–0.8 m；
- 行数：2/3/6/8；
- 行序：上→下、下→上；
- 速度：0.02–0.05 m/s；
- 角度组合：全 90°、80/70/60°、混合；
- 站姿 yaw：±10°；
- 骨盆高：0.95–1.05 m；
- 喷嘴偏置：±5 mm（模拟安装误差）。

### 3.4 角度变体怎么生成

现有 `24_nozzle_nullspace.py` 的源计划轴是 90°。要生成 60–80° 参考，有两个办法：

1. **推荐**：给 24 脚本加 `--spray-angle-deg` 参数，在构造目标轴时绕墙面横向轴倾斜 `(90−α)`，然后重新跑 IK；这样参考本身就在角度带内，RL 学起来更容易。
2. **临时**：先全用 90° 参考，让 RL 在奖励里自由偏离到 60–90°；这能跑通，但参考多样性不足，策略可能学不到大角度下的可行姿态。

本包 `supermimic_t3/motion/angle_variants.py` 提供了第 1 条的接口和 TODO；`24_nozzle_nullspace.py` 的修改点已标注。

### 3.5 转成 mjlab motion 格式

`MotionLoader` 需要以下键（见 `mjlab/tasks/tracking/mdp/commands.py`）：

```text
joint_pos        (N, 31)
joint_vel        (N, 31)
body_pos_w       (N, 39, 3)
body_quat_w      (N, 39, 4)
body_lin_vel_w   (N, 39, 3)
body_ang_vel_w   (N, 39, 3)
```

转换脚本 `supermimic_t3/motion/convert_plan.py`：

1. 读 `trajectory.npz` 的 `q`、`pelvis`、`t_wp`；
2. 构造 qpos：root pos `(0, 0.535, pelvis_z)`，root quat 单位四元数（或计划基座 yaw）；
3. 用 MuJoCo 对每一帧 `mj_forward`，取 39 个 body 的世界位姿；
4. 有限差分求 `joint_vel`、body 线/角速度；
5. 额外写 `nozzle_pos_w`、`nozzle_axis_w`、`wall_origin`、`wall_normal`、`path_s`、`angle_ref_deg`，供喷涂奖励使用；
6. 写 `motion_meta.json`（body/joint 名、墙 frame、源计划、帧率）。

> 注意：`MotionLoader` 会按 `body_indexes` 索引 motion 的 body 数组，所以数组必须是**全 39 body**，不能只存被跟踪的 10 个。

---

## 4. 仿真资产

### 4.1 现有资产

- `g1-wall-spray/models/tiangong3_mjcf/tiangong3_airbrush_scene_gun90.xml`：当前喷枪 V2（轴线绕手心 z 轴公转 90°，位置到手外侧 -y）；
- `tiangong3_raw.xml` / `tiangong3_scene.xml`：无喷枪/旧喷枪；
- `tiangong3_urdf/urdf/tiangong3.urdf`：31 关节、39 link，含 `right_nozzle_joint`；
- `tiangong3_urdf/meshes_convex/`、`meshes_hand_convex/`：凸包碰撞网格；
- `关键参数/URDF关键参数表 - 天工3.0(V3).csv`：关节限位/力矩。

### 4.2 训练 XML 必须补的东西

现有 MJCF 是**视觉/运动学级**，不能直接拿来训练：

| 缺项 | 做法 |
|---|---|
| 碰撞几何 | 用 `meshes_convex` 生成 `*_collision` geom；脚用 box/cylinder 原语；躯干/肩/肘/喷嘴保留凸包 |
| 执行器 | mjlab 用 `BuiltinPositionActuatorCfg` 按关节名加，不需要 XML `<actuator>`；但需要 kp/kd/effort/armature |
| 传感器 | 加 `imu_ang_vel`、`imu_lin_vel`、`framequat`；脚加接触 sensor |
| sites | `nozzle_tip`、左右脚底、左右手、pelvis、torso；奖励和终止用 |
| 地面/墙 | 训练场景加无限平面 + 墙面（`x=0.70`）；墙面碰撞只用于撞墙终止，不参与喷涂沉积 |
| 质量/惯量 | 用 URDF/MJCF 现有 inertial；与实机称重对比，误差大就做 DR |

`supermimic_t3/assets/build_training_xml.py` 提供生成 `tiangong3_training.xml` 的骨架：复制 gun90 XML，替换/追加碰撞 geom，加 sites，保留 visual geom 为 `contype=0`。

### 4.3 仿真保真度与域随机化

SuperMimic 的世界模型条件于 per-episode sim context ξ。建议 ξ 包含：

| 参数 | 范围 | 说明 |
|---|---|---|
| 脚底摩擦 | 0.3–1.2 | 与论文一致 |
| 编码器偏置 | ±0.01 rad | 与论文一致 |
| 躯干质心偏移 | ±0.025/±0.05/±0.05 m | 与论文一致 |
| 关节 kp/kd 缩放 | 0.8–1.2 | 天工电机参数不确定 |
| 力矩上限缩放 | 0.9–1.1 | 饱和裕量 |
| 动作延迟 | 0–2 步 | 通信/伺服延迟 |
| 喷嘴安装偏置 | ±5 mm | 3D 打印/装夹误差 |
| 基座扰动 | 平滑正弦力，0–30 N，0.2–2 Hz | **不要用随机冲量**；论文明确说确定性世界模型吃不下状态不连续 |

---

## 5. SuperMimic 适配

### 5.1 官方代码结构

```text
vendor/supermimic/
├── src/supermimic/
│   ├── tasks/env_cfgs.py        # G1 tracking env + SuperMimic 观测组
│   ├── tasks/task_spec.py       # 多任务接口（motion/velocity）
│   ├── representations.py       # gencoord/maxcoord 状态表示 + 奖励
│   ├── envs/world_model_env.py  # 想象 rollout 环境
│   ├── learners/                # 世界模型/策略学习
│   ├── runners/supermimic_runner.py
│   └── scripts/train.py         # 入口
└── vendor/mjlab_research/       # SuperMimic 用的 mjlab 扩展（需在目标机拉取）
```

> **重要**：系统自带的 `mjlab` 不够。官方 SuperMimic 的 `MotionLoader` 扩展
> （`motion_ends` / `body_state`）只在 `mjlab_research` 分支里；用系统 mjlab
> 会在 `ObservationManager` 处报 `'MotionLoader' object has no attribute 'motion_ends'`。
> 本包已带 `vendor/mjlab_research`；若目标机上缺失，用 `setup/clone_official.sh` 补。
> 另外必须用 `setup/setup_env.sh` 的 `uv sync` 建官方环境（旧 conda 的 Warp 1.12.1
> 与 mjlab_research 不兼容）。

### 5.2 需要改的地方

| 改动 | 文件 | 说明 |
|---|---|---|
| T3 资产 | `supermimic_t3/assets/tiangong3.py` | `EntityCfg` + `spec_fn` + 执行器组 + 碰撞 |
| T3 tracking env | `supermimic_t3/tasks/env_cfg.py` | 复制 `make_tracking_env_cfg()`，换机器人/动作 scale/body_names/终止 |
| 喷涂奖励（env） | `supermimic_t3/tasks/rewards.py` | 喷嘴路径/角度/距离/平滑/稳定 |
| 喷涂奖励（world model） | `supermimic_t3/tasks/spray_tracking_reward.py` | 包装官方 `tracking_reward`，加同样项；否则世界模型奖励与 env 不一致 |
| 任务注册 | `supermimic_t3/tasks/register.py` | `register_mjlab_task("SuperMimic-Spray-T3", ...)` |
| 动作库 | `supermimic_t3/motion/` | 规划 npz → motion npz |
| 训练配置 | `supermimic_t3/configs/train.json` | envs/batch/hidden/H/k/噪声 |
| 评估 | `supermimic_t3/eval/metrics.py` | 喷嘴/角度/覆盖/平滑/稳定 |
| 部署 | `supermimic_t3/deploy/` | 全身低层通道 + 上半身蒸馏两条路 |

### 5.3 训练超参（16 GB 5080 缩放版）

| 参数 | 论文（H100 80 GB） | 本机建议 | 说明 |
|---|---:|---:|---|
| envs | 4096 | 512–1024 | 先 512 跑通 |
| world model hidden | 2048×3 | 1024×3 | 显存/吞吐 |
| actor hidden | 2048/1024/512/256 | 1024/512/256/128 | |
| critic hidden | 256/128 | 256/128 | |
| batch (imagined) | 4096 | 1024 | |
| H | 32 | 32 | 0.64 s @50 Hz |
| k | 8 | 8 | |
| action noise | 0.12 | 0.05–0.08 | 喷涂精细，别太大 |
| buffer | 1000/env | 500–1000 | |
| replay ratio | 16 | 8–16 | |
| iterations | 320k | 50k–150k | pilot 先 20k–50k |

**算力估算**（保守）：

- pilot（50 clip / 512 envs / hidden 1024）：6–12 h；
- full（200 clip / 1024 envs）：1–3 天；
- 显存不够：256 envs / hidden 512 / batch 512 / 梯度累积；先跑 `nvidia-smi` 清理残留 Isaac 进程。

### 5.4 关键坑

1. **世界模型是确定性的**：不要加随机 push/冲量；要扰动就用平滑正弦或把扰动参数放进 ξ。
2. **奖励必须双写**：env 的 reward 和 `tracking_reward` 的解析奖励要一致，否则世界模型学到的奖励和真实环境错位。
3. **覆盖网格不要一上来进 state**：先把路径/角度/距离跑通，再加网格。
4. **动作噪声别用 0.12**：喷涂需要细动作，0.05–0.08 起步。
5. **`motion_file` 列表**：官方 `train.py` 支持逗号分隔/列表；用 vendored `mjlab_research` 的 `MotionLoader` 版本，不要用旧版 mjlab 覆盖。
6. **GPU 管线**：`replicate_physics=True`；逐 env 写 DOF 属性在 GPU 管线不支持，执行器 DR 放 Python 侧。

---

## 6. 实机落地

### 6.1 当前真机接口（硬约束）

`g1-wall-spray/scripts/vendor/tiangong_stand_waist3axis_hardware_deploy_v2.0/play_stand_arm_json.py`：

- 只发布 `/hric/robot/stand_cmd`（height/roll/pitch/yaw）和 `/arm/cmd`（右臂 7 关节）；
- 明确 `forbidden_outputs = ["/waist/cmd", "/leg/cmd"]`；
- 腰三轴通过 `stand_cmd` 的 roll/pitch/yaw 间接控制；
- 腿由机载站立控制器保持，不逐关节下发。

### 6.2 两条落地路线

**路线 A：全身低层关节通道（研究/风险高）**

- 需要新写 ROS 2 节点，发布 `/waist/cmd`、`/leg/cmd`（或厂商提供的全身 joint 话题）；
- 必须新增安全包络：关节限位、速度/加速度、接触/脚滑、摔倒检测、力矩饱和、看门狗；
- 先在 MuJoCo 里做“全关节跟踪 + 急停”验证，再上台架，最后整机；
- 不建议作为第一条实机路线。

**路线 B：全身教师 → 上半身学生蒸馏（推荐）**

1. 仿真里训练 31 维全身教师（SuperMimic）；
2. 采集教师 rollout（状态 → 动作）；
3. 训练学生：输入同样的观测，输出 19 个上半身关节 + 骨盆高；
4. 学生部署到现有 `stand_cmd + arm/cmd` 通道；
5. 用 QP/限幅层保证喷嘴不撞墙、角度不低于 60°、关节不超限。

学生蒸馏的损失：

```text
L = ‖a_student − a_teacher[上半身]‖²
  + λ1·‖p_n − p_n*‖²
  + λ2·relu(60° − α)²
  + λ3·‖Δa‖²
```

### 6.3 部署链路

```text
策略（50 Hz） → 动作限幅/低通 → 关节限位/速度检查
             → 上半身 19 关节 + 骨盆高
             → 30 Hz CSV / ROS 2 话题
             → play_stand_arm_json.py（--check-only 先预检）
             → --execute（现场监护 + 实体急停）
```

安全层必须包含：

- 关节限位/速度/加速度钳位；
- 喷嘴-墙面距离 < 0.05 m 立即停；
- 角度 < 45° 持续 0.2 s 停；
- 反馈超时/NaN/Inf 停；
- 独立看门狗 + 实体急停。

### 6.4 验收指标

| 指标 | 仿真目标 | 实机目标 |
|---|---|---|
| 喷嘴位置误差 | mean < 10–15 mm，p95 < 25 mm | mean < 15 mm，p95 < 30 mm |
| 角度合规 | α ≥ 60° 100% | α ≥ 60° 100% |
| 覆盖 | ≥ 95%（二期） | ≥ 90%（二期） |
| 动作平滑 | 不劣于 QP 基线 | 无可见抖动 |
| 稳定性 | 基座扰动 < 阈值、无脚滑 | 无急停、无摔倒 |
| 完成时间 | 与参考同量级 | 0.3× → 0.5× → 1.0× |

---

## 7. 分阶段计划

| 阶段 | 时间 | 交付物 | Go/No-Go |
|---|---|---|---|
| P0 定义 | 3–5 天 | 角度口径、动作空间、验收指标、部署路线冻结 | 拍板 §11 |
| P1 仿真底座 | 1–2 周 | `tiangong3_training.xml`、T3 asset cfg、tracking env、站姿/回放 | MJCF 能站、FK 对、166.9 s 回放喷嘴 < 5 mm |
| P2 动作库 | 1 周 | 50 条 pilot motion + 转换脚本 + 元数据 | 形状/帧率/角度/路径检查全过 |
| P3 奖励与评估 | 1 周 | env + world model 双写奖励、指标脚本 | QP 基线指标可复现 |
| P4 SuperMimic pilot | 2–3 周 | 50 clip / 512 envs 训练；与 QP 对比 | 喷嘴 mean < 10–15 mm、角度 ≥60° 100% |
| P5 扩展/消融 | 2–3 周 | 200–500 clip、held-out 墙面、4 组消融 | 覆盖 ≥95%、扰动鲁棒 |
| P6 实机（路线 B） | 2–4 周 | 学生蒸馏、30 Hz 节点、0.3× 首跑 | 实机指标达标、无急停 |
| P7 收尾 | 1–2 周 | 报告、部署包、复现实验 | 可复现 |

**总工期**：仿真 pilot 4–6 周；到实机 10–14 周（一个人全职）。如果资产/动作库并行，可压到 8–10 周。

---

## 8. 可行性评估

| 维度 | 判断 | 依据 | 风险 |
|---|---|---|---|
| 方法适配 | **有条件可行** | SuperMimic 是 tracker；参考库可由现有规划器生成 | 若要求 RL 从零生成全局覆盖轨迹，不匹配 |
| 参考数据 | **可行（强项）** | 已有 1–2 mm 喷嘴计划；无需 mocap retargeting | 角度变体要补 |
| 仿真资产 | **中等** | 视觉级 MJCF，缺碰撞/执行器/传感器 | 资产保真度是最大工程项 |
| 全身训练 | **可行** | 31 DoF、50 Hz、512–1024 envs；SuperMimic 单卡效率高 | 16 GB 显存需缩规模 |
| 实机全身 | **暂不可行** | 播放器禁止 `/waist/cmd`、`/leg/cmd` | 必须走路线 A 或 B |
| 精度 | **纯 RL 偏低** | QP 1–2 mm；RL 通常 5–15 mm | 保留 QP/限幅安全层 |
| 工期 | **可控** | pilot 4–6 周；实机 10–14 周 | 资产/实机网络是变量 |
| 总体 | **有条件可行** | 全身仿真 + 上半身蒸馏落地 | 不建议纯 RL 直接上全身实机 |

---

## 9. 风险与回退

1. **T3 资产不保真** → 用 11-05 实机日志对比关节跟踪；碰撞用凸包；执行器 DR；先站姿/慢速。
2. **接触/脚滑学不好** → 先固定脚/降低速度；脚底用原语碰撞；增加接触奖励/惩罚。
3. **世界模型奖励错位** → env 与 `tracking_reward` 双写；单元测试对比两项奖励。
4. **16 GB 显存不够** → 512→256 envs、hidden 1024→512、batch 1024→512；清理残留进程。
5. **角度口径歧义** → 先拍板 α vs β；参考库生成前必须定。
6. **实机全身通道不可用** → 走路线 B 蒸馏；或先只做仿真论文/报告。
7. **参考库过拟合** → held-out 墙面/行数/速度；每次训练留 10–20% 不参与。
8. **训练不收敛** → 回退 PPO（IsaacLab 现有底座）或 QP + RL 残差；先保 QP 基线可交付。

---

## 10. 包内怎么跑

### 10.1 环境

```bash
cd t3_spray_supermimic_fullbody_20261123
bash setup/setup_env.sh          # 安装 uv、同步 supermimic、提示拉取 mjlab_research
bash setup/apply_t3_patch.sh     # 把 T3 任务注册进 vendored supermimic
python setup/verify_assets.py    # 只依赖 mujoco/numpy，检查 MJCF/URDF/喷嘴
```

### 10.2 生成动作库

```bash
# 1) 用现有规划器生成/复用计划（示例：166.9 s 基线）
cd g1-wall-spray
python scripts/24_nozzle_nullspace.py \
  --src station/t3_plans/plan_20261028_w5_opt \
  --out station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4 \
  --pelvis-z 0.99 --upsample 4 --v-h 0.035 --v-v 0.12 --tau-trans 0.08 --t-min 0.02

# 2) 转成 mjlab motion
cd ..
python supermimic_t3/motion/convert_plan.py \
  --plan g1-wall-spray/station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4 \
  --out motion_lib/pilot/plan_baseline.npz
```

### 10.3 训练

```bash
bash setup/run_train.sh \
  --task SuperMimic-Spray-T3 \
  --motion-file motion_lib/pilot/*.npz \
  --num-envs 512 \
  --runner.max-iterations 30000
```

### 10.4 评估

```bash
python supermimic_t3/eval/metrics.py \
  --motion motion_lib/pilot/plan_baseline.npz \
  --checkpoint logs/.../model_*.pt
```

---

## 11. 需要拍板的事

1. **角度口径**：α（枪轴-墙面）∈[60,90]（推荐），还是 β（枪轴-法线）∈[60,90]？
2. **实机路线**：A 低层全身通道，还是 B 上半身蒸馏（推荐先 B）？
3. **训练范围**：先 50 clip pilot（推荐），还是直接 200+ clip？
4. **覆盖奖励**：一期只做路径/角度（推荐），还是同时上覆盖网格？
5. **交付目标**：仿真论文/报告，还是必须上实机？

---

## 12. 参考

- SuperMimic: Liao et al., “SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model”, CoRL 2026, arXiv:2610.28480. 代码：https://github.com/HybridRobotics/supermimic （Apache-2.0）。
- mjlab: https://github.com/mujocolab/mjlab ；SuperMimic 扩展：https://github.com/HybridRobotics/mjlab_research 。
- BeyondMimic: Liao et al., Science Robotics 2026；跟踪奖励与终止口径。
- 本项目：`g1-wall-spray/docs/喷嘴多任务控制/README.md`、`六篇学习式多任务控制论文解析.md`。
