# 天工3 喷嘴多任务控制（资料与方法）

## 0. 任务定义（2026-10-28 老师提出，2026-10-29 几何定稿）

把墙面之字形走线看成**多任务控制**：喷嘴是受控点，手/腕不是受控点。

几何约定（用户定稿）：

- 右手原来的摆设手 `right_tcp_link` 已从 URDF 删除；
- 在 `wrist_roll_r_link` 上通过固定关节 `right_nozzle_joint` 加装 **10 cm 喷嘴**
  （`origin="0 0.10 0"`，无自由度）；
- 喷嘴点 = 喷嘴 link 原点 = 腕系下的 `o_n = (0, 0.10, 0)`；
- 喷雾轴 = 喷嘴 link 的 `-z`，与腕部工具轴一致（90° 时 +x 世界）；
- **仿真外观**：喷嘴体（蓝色圆柱）沿喷雾轴**横置**；10 cm 安装杆是腕系 `+y`
  方向的细灰柱（默认站姿竖直向下）。看到的“竖直柱”是挂杆，不是喷嘴轴；
  喷嘴轴始终是喷雾轴（90° 行 = 世界 +x，水平）；
- 默认站姿（底行）腕系 `+y` 正好是世界正下方，所以喷嘴在腕心**正下方 10 cm**，
  离墙距离与腕心一致（`D_WRIST = 0.40 m`）；
- 手 roll 转动时喷嘴随手腕刚性转动：`p_n = p_w + R_w o_n`，
  这正是“手不能乱转”的原因，也是多任务控制要处理的对象；
- 墙面喷涂点 = 喷嘴沿喷雾轴打到墙上的点，`x = 0.70 m`。

## 1. 被控点与雅可比

```text
p_n = p_w + R_w o_n                     # 喷嘴点, o_n=(0,0.10,0)
a_n = -R_w[:,2]                         # 喷雾轴 (腕 -z)
J_n = J_w - skew(R_w o_n) J_ω           # 喷嘴位置雅可比
J_a = [a_i × a_n]                       # 喷雾轴雅可比
```

- `J_w`：腕心位置雅可比；`J_ω`：关节轴角速度雅可比（`axv`）；
- 喷嘴位置雅可比等价于 `J_n_i = J_w_i + a_i × (R_w o_n)`；
- 喷嘴任务有 6 行（位置 3 + 轴 3），轴任务秩 5；腕/臂 10 维，
  零空间约 5 维（骨盆固定时），可放 roll/姿态/平滑软任务。

## 2. 多任务分层

| 优先级 | 任务 | 类型 |
|---|---|---|
| 硬 | 喷嘴位置 `p_n`（3） | 任务 1 |
| 硬 | 喷雾轴 `a_n`（3，90° 时 +x） | 任务 1 |
| 硬 | 关节限位、速度/加速度、骨盆固定 | 约束 |
| 软 | 手/腕 roll（喷嘴挂载方向尽量朝下） | 任务 2 |
| 软 | 肘弯曲、肩 yaw、腕中位（人味） | 任务 3 |
| 软 | 可操作度/奇异回避、jerk 平滑 | 任务 4 |

传统基线：**主任务 DLS + 零空间投影 refinement**

```text
J1 = [J_n; J_a]                 # 喷嘴位姿，硬
dq1 = J1⁺ e1
N1 = I - J1⁺ J1
dq2 = N1 (w_roll J_h⁺ e_h + w_post (q_src-q) + w_smooth (q_prev-q))
dq  = dq1 + dq2                 # 次级步有主任务误差门, 越门就回溯
```

学习部分不直接输出关节，而是输出**零空间姿态参考/权重**，由 QP 投影，
保证喷嘴位置/轴误差不被网络破坏（残差零空间策略）。

## 3. 传统基线（已出结果，2026-10-29）

- 脚本：`scripts/24_nozzle_nullspace.py`
- 源计划：`station/t3_plans/plan_20261028_w5_opt`（全 90°，8 行 1.05~1.75 m，
  0.70 m 宽，腰 ±5°，0 换支）
- 喷嘴目标：行高下移 0.10 m → **0.95~1.65 m**；喷嘴 `x=0.30, y=墙面 y`；
  喷雾轴 +x；墙面 `x=0.70`
- 输出：
  - `station/t3_plans/plan_20261029_nozzle_ns/`：330 点参考版（均匀 0.36s/点）
  - `station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4/`：**推荐可执行版**
    （固定 0.99 m 骨盆/脚部固定 + 0.005 m 加密 + 非均匀时间轴，见 3.1）
  - `station/t3_plans/plan_20261029_nozzle_ns_timed_u4/`：骨盆随源计划
    0.96~0.988 m 的参考版

参考版实测（2026-10-29）：

| 指标 | 结果 |
|---|---|
| 轨迹点 / 行 | 330 点 / 8 行（0.95~1.65 m） |
| IK 路点喷嘴位置误差 | max **1.50 mm**，mean **0.99 mm** |
| 喷雾轴误差 | max **0.17°** |
| MuJoCo 全帧实际落点误差（30 Hz，含样条插值） | max **3.42 mm**，mean **1.36 mm**，p95 2.47 mm |
| 相邻关节最大跳变 | **0.307 rad**（p95 0.164） |
| qpos 导出 | 3554 帧 / 118.5 s / 0 限位钳制 / 峰值 1.06 rad/s |
| 源计划带宽 | 0.70 m |
| 手滚次级误差 | mean 0.96，max 1.99（0=喷嘴正下方，2=正上方） |

**手滚残差的说明**：喷嘴是 10 cm 横向偏置，喷嘴位置和手 roll 强耦合；
硬锁“手 roll 朝下”的 6D 腕姿态在部分行不可行（实测 120/329 等点会失败），
所以基线把喷嘴精度放第一、手滚作为带误差门的零空间软任务。当前
手滚的自然度留给下一版 QP（严格优先级 + 不等式约束）或学习残差策略。

### 3.1 可执行时间轴版（固定 0.99 m 基座，推荐）

- 计划：`station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4/`
- **骨盆高固定 0.99 m，脚部固定**：`--pelvis-z 0.99`；05 腿 IK 在
  0.99 m 的闭环误差 0.000 mm，踝 x +0.003 m 全程不变，qpos 腿部 4 个关节
  恒定，脚掌平贴地面；freejoint 骨盆高 [0.990, 0.990] m
- 1317 个路点（0.005 m 间距）/ 8 行 / 0.95~1.65 m / 带宽 0.70 m
- 时间轴：横线 **0.035 m/s**（慢，保覆盖），竖线/换行 **0.12 m/s**（快，
  防堆积），切换时间常数 **0.08 s**（加减速快），角点最小 0.02 s；
  总 **166.9 s**（横线约 160.6 s，竖线约 6.3 s）
- IK 路点：喷嘴位置 max 1.50 mm / mean 0.98 mm，喷雾轴 max 0.17°
- MuJoCo 全帧（5006 帧 / 166.9 s）：喷嘴点 vs 目标 max **1.95 mm**、
  mean 0.97 mm；墙面实际落点 max **3.72 mm**、mean 1.09 mm、p95 1.74 mm
- 相邻关节最大跳变 **0.138 rad**（p95 0.043）
- 真机导出：5005 帧 / 166.8 s / 0 限位钳制 / 峰值 **2.19 rad/s**（限 2.5）
- 部署包 CSV：1317 点 / 166.9 s / 0 钳制 / 最小关节裕量 0.10 rad /
  0 次 >0.6 rad 跳变；骨盆 [0.99, 0.99] m
- 手滚仍是次级软任务（mean 0.927）；喷嘴随腕刚性转动，规划器只保证
  喷嘴点/轴。0.15 m/s 竖线变体 `plan_20261029_nozzle_ns_pz099_u4` 的峰值
  2.41 rad/s，余量偏紧；推荐 0.12 m/s 这一版。

**固定 q9 试验（用户提出的“忽略最后一个旋转关节”）**：把 `wrist_roll_r`
固定在 -60/-45/-30/-15/0°，全 330 点分别只收敛 329/301/263/243/233 点，
-60° 还出现 3.59 rad 换支跳变；0.70 m 带宽下固定 q9 不可行。因此可执行版
保留 q9 自由度，只把 roll 作为零空间软任务，而不是硬锁。

复现（固定 0.99 m 基座版）：

```bash
# 1) 生成: 固定骨盆 0.99 + 0.005m 加密 + 横慢/竖快/过渡快
/home/yang/miniconda3/envs/isaaclab/bin/python scripts/24_nozzle_nullspace.py \
  --src station/t3_plans/plan_20261028_w5_opt \
  --pelvis-z 0.99 --upsample 4 --v-h 0.035 --v-v 0.12 --tau-trans 0.08 --t-min 0.02 \
  --out station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4

# 2) 导出 qpos（05 自动读取 t_wp，PCHIP 保形插值；腿部恒定）
G1W_OUT=station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4 MOTION_VER=view \
  /home/yang/miniconda3/envs/isaaclab/bin/python scripts/05_export_tiangong.py

# 3) MuJoCo 全帧数值验证
/home/yang/miniconda3/envs/mujoco/bin/python scripts/25_validate_nozzle_mujoco.py \
  --plan station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4

# 4) MuJoCo 交互式看喷嘴/脚部
DISPLAY=:0 /home/yang/miniconda3/envs/mujoco/bin/python \
  scripts/22_view_tiangong_spray.py \
  --plan station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4 --speed 2
```

## 4. 学习方法

六篇 2024+ 论文的逐篇解析（问题、流程、关键公式、实验、优缺点、对喷嘴任务的用法）见
[`六篇学习式多任务控制论文解析.md`](六篇学习式多任务控制论文解析.md)。选中的六篇原文和 Bing 中英双语译本在 Zotero 的 `07 学习式多任务控制（2024+）`（见第 7 节）。

推荐顺序：

1. **残差零空间策略（首选）**：QP 保喷嘴精度；网络只学零空间姿态/平滑；
   训练数据由多任务 QP 离线生成 + 人示教。
2. **可微 QP 层**：网络输出任务权重/参考姿态，QP 层端到端；
3. **扩散/流策略**：学自然姿态分布，采样后投影到喷嘴任务流形；
4. **RL**：奖励=喷嘴误差+轴误差+jerk+限位/奇异+姿态偏差，MuJoCo PPO/SAC。

评价：喷嘴位置误差（mm）、喷雾轴误差（deg）、jerk、关节裕量、换支次数、
人工自然度评分；训练/测试覆盖不同墙高、带宽、喷嘴偏移。

## 5. 目录

- `papers/`：原始开放获取 PDF（47 篇；其中 6 篇学习论文 + 1 篇偏置 IK 基线选入 Zotero）
- `六篇学习式多任务控制论文解析.md`：六篇论文逐篇解析（流程、公式、实验、优弊、对喷嘴任务的用法）
- `斜站对比.md`：基座偏航斜站方案与直站/斜站/传统 vs 零空间对比
- `notes/20261029-baseline-nullspace.md`：本轮传统基线实验记录
- `README.md`：本文件（几何、分层、基线、学习路线、Zotero 分类）

## 6. 相关文献入口

见 [`六篇学习式多任务控制论文解析.md`](六篇学习式多任务控制论文解析.md) 和 Zotero 的 `07 学习式多任务控制（2024+）`。核心方向：零空间投影、分层 QP/stack of tasks、
whole-body control、IKFlow/Deep IK、diffusion policy、OptNet/cvxpylayers、
minimum jerk/DMP、human-like redundancy resolution。

## 7. Zotero 分类与译本

Zotero 父集合 `07 学习式多任务控制（2024+）`（key `C3MZY75B`）下按方法分 7 个子集合，每篇只留一篇最接近的 2024+ 论文，挂原始 PDF、中文选择理由和中英双语译文（Bing）：

| 子集合 | key | 论文 | Zotero item |
|---|---|---|---|
| 00 偏置 IK 基线（非学习，参考） | `UAK9DWZ4` | Vu 2026, Real-Time Conformal-Seeded Hybrid IK for Offset Redundant Manipulators | `542ZC4E3` |
| 01 混合零空间/直线路径 | `G2W3RP77` | Yuan 2026, Extreme Motion Generation via Hybrid Null-Space Control for Straight-Line Path Following | `PU4F5XZ6` |
| 02 人味冗余分解（腕主/肘次） | `WK6NSX4R` | Tan 2026, Human-Like Redundancy Resolution for Real-Time Bimanual Humanoid Teleoperation | `ZUYRCL7U` |
| 03 学习 Stack-of-Tasks | `23GPRNAP` | Adami 2025, Learning Stack-of-Tasks Management for Redundant Robots | `UVM8C7WX` |
| 04 扩散覆盖轨迹 | `DAEYU9EA` | Chen 2025, 3D-CovDiffusion | `67ALJG5G` |
| 05 全身图扩散 IK | `4AH7684D` | Huang 2026, Whole-Body Inverse Kinematics with Graph Diffusion | `R6Z4DYHP` |
| 06 可微世界模型/全身策略 | `5XM6I6NL` | Liao 2026, SuperMimic | `7VSY7JFP` |

父集合里另有一条索引笔记（`TL757BNJ`）记录选择标准。原始 PDF 在
`~/Zotero/喷嘴多任务控制PDF/`，中英双语译本在 `译本/`；7 篇均已用 Bing
生成 dual PDF 并作为第二个附件挂回对应条目。
