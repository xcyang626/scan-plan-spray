# 单直线工艺参数测试 · line145c · 2026-11-11

计划 `station/t3_plans/plan_20261111_line145c`（脚本 `scripts/43_single_line_test.py` 生成，
严格精度口径 2 mm / 0.8°，并做恒速裁切）。

## 计划指标

| 项 | 值 |
|---|---|
| 直线 | 行高 **1.45 m**，u **-0.2485 → 0.7648 m**（**1.0132 m**，URDF 可达最长恒速线） |
| 喷涂速度 | **0.08 m/s**，直线实测 **0.0800~0.0800**（严格恒速，无速度门拉伸） |
| 走线 | 204 点 @5 mm，12.67 s；全程 399 点 / 19.35 s（起步 2.683 + 走线 12.67 + 回位 4.0） |
| 精度 | IK 路点 pos ≤**2.00 mm** / axis ≤**0.71°**；MuJoCo 落点 mean 2.06 / p95 4.50 / max 6.08 mm（墙距 0.594 m 口径；实机 0.40 m 约 4 mm） |
| 连续性 | 零换支（最大步 0.062 rad）、`ik_fail=0`、自接触 0；首帧=末帧=实测位 M |
| 启停 | 开 **2.746 s**（u=-0.243）→ 关 **15.199 s**（u=0.753），实喷 **0.9963 m**；off-lead 0.15 s |
| 关节 | 峰值 1.20 rad/s（门限）；50 Hz 动作 969 步 / 19.36 s，max \|Δq\| 0.0253 rad/步（1.27 rad/s） |
| 贴限位 | 92 点距文档限位 <0.01 rad（腰 roll/pitch 两端 ±25°，与 cont64 同口径，实机放宽政策只报告） |

起始位 M（10 关节，rad）：

```
-0.003483  0.008002  0.003652  0.142569 -0.154812 -0.007008 -0.380784  0.001731 -0.013805  0.006065
```

## 搜索口径修正

旧版 `plan_20261111_line08` 的 0.88 m 是 **u 扫描窗 0~1.0 截断**的结果，不是 URDF 极限。
把 u 放宽到 -0.6~0.9 后，h=1.45 的连续可达段到 u 0.80；细解在 0.765 处换支断开，
起点 3 段又被关节速度门拉慢，裁掉后得到 **1.0132 m 严格恒速线**。
旧 0.88 m 保留为**保守版**（u 0..0.88，适合 1.1 m 宽试验墙，精度 0.39°/5.68 mm），
本包是 URDF 极限版。

**墙/板必须覆盖 u -0.249..0.765（跨度 1.013 m）**；比基座中心线 u=0.535 向左多 0.25 m。
若试验墙只有 1.1 m 宽，用 `station/t3_runs/line08_deploy_20261111/`。

## 本目录文件

- `tiangong3_joint_trajectory_10.csv` — 399 点源轨迹（21 导出，零钳位/零 IK 失败/零跳变）
- `spray_timeline.json` — 启停时间轴（与动作时间轴同基准 t_wp）
- `play_stand_arm_json.py` — **d7b7bb2f**，含 SprayGate（Modbus）与 SprayGateSDK（ROS 2 SDK 后端）
- `sprayer_sdk_ctl.py` — 40c3c88c，喷涂机 SDK 控制封装（生命周期/token/命令/遥测）
- `48_sprayer_sdk_test.py` — be068a3c，喷涂机单独控制测试（--status/--prepare/--group）
- `action_math.py` — e4a51177（与主机已验证版一致）
- `30_check_deploy_action.py` — 068325f5
- `spray_modbus.py` — dfb3ee32，旧 Modbus 后端依赖（SDK 后端不需要）
- `verify_converter_math.py` — 转换核对
- `speed_variants/s060/`、`speed_variants/s120/` — 同一条线的 0.06 / 0.12 m/s 版本

**缺 `make_live_100_action.py`（故意不放）**：工作站 vendor 目录里的是原版
（25 s approach + 重定时），不能用。上机后从主机已改目录拷 pass-through 版：

```bash
# 主机上，二选一（哈希核对）:
cp ~/tour_dome/tiangong_external_friend_20261105/make_live_100_action.py .   # 541f4170
# 或 ~/tour_dome/tiangong_hand_natural_refined_20261105/make_live_100_action.py  # d4bb517c
sha256sum make_live_100_action.py   # 前8位必须是 541f4170 或 d4bb517c
```

## 上机流程（主机 nvidia@192.168.41.2）

0. **前提**：机器人站立 0.99、右臂在实测位 M（2026-11-05 采集）。
   若上次执行后手臂动过（如跑过外部轨迹 run_1619），先重新采集 M，
   工作站用 `43 --home-q <新M>` 重生成再部署。首帧≠当前位会拽臂。
1. 工作站 scp 本目录到主机 `~/tour_dome/tiangong_line145c_20261111/`，补 make（上条）。
2. 生成（机器人不动，只采集）：
   ```bash
   python3 make_live_100_action.py --trajectory-csv tiangong3_joint_trajectory_10.csv \
     --output-dir run_line145c --stand-height 0.99 --stand-height-tolerance 1.0
   ```
3. 自检：`python3 30_check_deploy_action.py run_line145c/<action>.json` → 必须 GO
   （首帧=M、站高 0.99、max arm diff≈0）。离线同口径：969 步 / 19.36 s / 50 Hz。
4. 预检：`python3 play_stand_arm_json.py run_line145c/<action>.json --check-only`
5. 话题冲突检查：`timeout 5 ros2 topic hz /arm/cmd` 无输出=patrol_agent 空闲；
   执行期间别碰遥控器、别触发巡逻/交互任务。
6. 喷涂机 SDK（机器人上的 ROS 2 服务；终端里环境与部署域一致）：
   ```bash
   source /opt/ros/jazzy/setup.bash
   source /opt/sprayer_sdk/current/bin/env.sh
   export ROS_DOMAIN_ID=0
   python3 48_sprayer_sdk_test.py --status          # 生命周期 + 遥测（只读）
   python3 48_sprayer_sdk_test.py --prepare         # 未激活则配置+激活（不动设备）
   python3 48_sprayer_sdk_test.py --group fan --run-s 2   # 单项启停验证
   ```
   确认机器处于停止状态、风机/泵参数已设好。
7. 干跑（机器人动、喷涂只打印；SDK 会激活并取控制权，不动设备）：
   ```bash
   python3 play_stand_arm_json.py run_line145c/<action>.json --execute \
     --spray-timeline spray_timeline.json --spray-backend sdk \
     --spray-on-cmds a_pump_start,b_pump_start \
     --spray-off-cmds a_pump_stop,b_pump_stop --spray-dry-run
   ```
   期望事件：`t=2.75s -> ON`、`t=15.20s -> OFF`。
8. 实喷：去掉 `--spray-dry-run`，其余不变。命令组按现场工艺改（单组份可能
   只用 `a_pump_*`；若同事提供喷涂模式组合命令，直接
   `--spray-on-cmds spray_start --spray-off-cmds spray_stop`）。
   异常中断播放器会补发停喷命令并释放控制权。
   旧 Modbus 后端仍可用：`--spray-backend modbus --spray-cmd normal`（参数同前）。

9. 收尾（pentu_sdk 第 9 节）：
   - 播放器正常结束/异常中断都会自动执行 **9.1 `stop_all`**（全停并撤销控制权，
     日志 `[spray-sdk] stop_all: OK`）；stop_all 已撤销 token，**不要再手动 release**；
   - 要交还原任务平台：播放器加 `--spray-deactivate-on-exit`（或手动
     `python3 48_sprayer_sdk_test.py --deactivate`），核对 inactive /
     active=false / connected=false / commanded_outputs 为空；
   - 只交下一位 SDK 成员：默认 stop_all 即可（SDK 保持 active），或 48 用
     `--handover` 走 9.4（只 release，不发 stop_all）。


## 改速度

`speed_variants/` 里已放同路径的 0.06 / 0.12 m/s 版：

| 版本 | 走线 | 全程 | 恒速 |
|---|---|---|---|
| s060 | 16.89 s | 23.57 s | 是（0.0600） |
| s120 | 8.44 s | 15.13 s | 是（0.1200，需 `--v-max 1.55`） |

换用时把对应目录的 CSV 和 `spray_timeline.json` 当主文件走第 2~8 步。
现场再改其它速度（工作站）：

```bash
cd <repo>/g1-wall-spray
python3 scripts/44_respeed_single_line.py \
  --plan station/t3_plans/plan_20261111_line145c \
  --speed 0.10 --out station/t3_plans/plan_20261111_line145c_s100
python3 scripts/21_plan_to_vendor_csv.py \
  --traj station/t3_plans/plan_20261111_line145c_s100/trajectory.npz \
  --meta station/t3_plans/plan_20261111_line145c_s100/trajectory_meta.json \
  --out station/t3_plans/plan_20261111_line145c_s100/tiangong3_joint_trajectory_10.csv
```

本线相邻最大 0.062 rad/5mm，`v_max=1.2` 时最高约 0.096 m/s；再快会有点段被拉慢，
需要同时加 `--v-max`（0.12 用 1.55）。

## 启停边距

```bash
python3 scripts/44_respeed_single_line.py \
  --plan station/t3_plans/plan_20261111_line145c \
  --speed 0.08 --out station/t3_plans/plan_20261111_line145c_off020 \
  --off-lead 0.20 --on-lag 0.0 --first-on-lead 0.0 --last-off-lag 0.0
```

`--off-lead` 默认 0.15 s（防末端拖尾）；`--on-lag` 默认 0；
`--first-on-lead` 预压；`--last-off-lag` 吹净。
