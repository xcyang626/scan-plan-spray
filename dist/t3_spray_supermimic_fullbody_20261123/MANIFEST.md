# 包清单

- 根目录：`/home/yang/桌面/scan-plan-spray/dist/t3_spray_supermimic_fullbody_20261123`
- 文件数：1140
- 总大小：381.0M
- 校验：`sha256sum -c SHA256SUMS`（在包根目录执行）

## 顶层

| 路径 | 大小 | 文件数 | 用途 |
|---|---:|---:|---|
| `LICENSE-NOTICE.md` | 1.1K | 1 | 第三方许可 |
| `PLAN.md` | 24.1K | 1 | 全身版计划与可行性（核心） |
| `README.md` | 6.5K | 1 | 包说明/快速开始 |
| `TRANSFER.md` | 3.1K | 1 | 迁移步骤 |
| `g1-wall-spray/` | 273.7M | 293 | 规划器 + MJCF/喷枪 + 代表性 t3_plans + 文档 |
| `motion_lib/` | 16.2M | 2 | 已生成的基线动作（8343 帧 / 166.9 s） |
| `setup/` | 13.6K | 7 | 环境/补丁/自检/训练入口 |
| `supermimic_t3/` | 154.5K | 33 | T3 资产/环境/奖励/动作库/评估/部署 |
| `tiangong3_urdf/` | 19.4M | 100 | URDF + 凸包/手部 mesh + 关键参数 |
| `vendor/` | 71.5M | 701 | 官方 SuperMimic + mjlab_research 快照 |

## 关键文件

- `PLAN.md`：全身 31 DoF 计划、奖励、资产、训练、实机路线、风险、工期。
- `supermimic_t3/tasks/env_cfg.py`：T3 tracking + 喷涂奖励。
- `supermimic_t3/tasks/spray_tracking_reward.py`：world-model 奖励双写。
- `supermimic_t3/motion/convert_plan.py`：q10 + 骨盆 -> 全 31 关节 motion。
- `supermimic_t3/deploy/upper_body_adapter.py`：31 关节 -> vendor v3 JSON。
- `setup/verify_assets.py` / `setup/smoke_test.py`：开箱自检。
- `vendor/supermimic/`：官方代码快照（Apache-2.0）。

## 缺项/目标机补

- `vendor/mjlab_research/`：官方 SuperMimic 的 mjlab 扩展，已随包；若缺失用
  `setup/clone_official.sh` 拉取。系统自带 mjlab 不够（`MotionLoader` 缺
  `motion_ends`/`body_state`），且旧 conda 的 Warp 1.12.1 与它不兼容。
- 训练日志/checkpoint 不随包；目标机重新训练。
