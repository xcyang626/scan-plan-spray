# 天工3 喷涂机 SDK 测试包（2026-11-12）

两步测试：
1. **喷涂机 SDK 单独控制**（机器人不动）
2. **喷涂一条直线**——直线开始自动开喷、结束自动关喷（机器人执行动作，喷涂速度 0.08 m/s）

## 0. 环境与前提

- 天工3 机器人 nvidia 系统，ROS 2 jazzy，`/opt/sprayer_sdk/current` 已安装
- **每个新终端先加载环境**（域改成现场部署的实际值）：
  ```bash
  source /opt/ros/jazzy/setup.bash
  source /opt/sprayer_sdk/current/bin/env.sh
  export ROS_DOMAIN_ID=0
  ```
- 机器人：站立 0.99、基座摆正、右臂在计划起始位 M（动作首帧 = M，可重复执行）
- 喷涂机：上电、当前处于停止状态、风机/泵参数已按工艺设好

## 目录

```
bundles/band_line145_deploy_20261111/   主用：0.535 m 直线 @h1.45，0.08 m/s
bundles/line145c_deploy_20261111/       参考：1.013 m 直线（需墙面足够宽）
bundles/line08_deploy_20261111/         参考：0.880 m 直线 @h1.70
```

每个包内：源轨迹 CSV、`spray_timeline.json`（开/关枪时间轴）、动作转换器
`make_stand_arm_100_action.py`（pass-through 默认开）、`initial_pose_M.json`
（起始位模板）、播放器 `play_stand_arm_json.py`（含 SDK 后端）、
自检 `30_check_deploy_action.py`、SDK 测试 `48_sprayer_sdk_test.py`、
控制封装 `sprayer_sdk_ctl.py`、`SHA256SUMS`（可 `sha256sum -c SHA256SUMS` 校验）。

## 测试一：喷涂机 SDK 单独控制

```bash
cd bundles/band_line145_deploy_20261111

python3 48_sprayer_sdk_test.py --status            # 只读: 生命周期/owner/遥测
python3 48_sprayer_sdk_test.py --prepare           # 未激活则 配置→激活（不动设备）
python3 48_sprayer_sdk_test.py --group fan --run-s 2      # 风机 启→2s→停
python3 48_sprayer_sdk_test.py --group a_pump --run-s 2   # A 泵+阀
python3 48_sprayer_sdk_test.py --group b_pump --run-s 2   # B 泵+阀
```

自定义命令对 / 只打印不执行：

```bash
python3 48_sprayer_sdk_test.py --on spray_start --off spray_stop --run-s 5
python3 48_sprayer_sdk_test.py --group a_pump --run-s 2 --dry-run
```

脚本自动处理文档的固定顺序（探测→激活→申请 token→命令→释放）；
启动后**中断/异常自动补发停止命令**并释放控制权；`--watch 10` 可连读遥测。

## 测试二：一条直线自动启停（主用 band_line145）

计划：0.535 m 直线（h=1.45、u 0.105–0.64），恒速 0.08 m/s，全程 13.31 s；
时间轴 **开 2.689 s / 关 9.164 s**，实喷约 0.518 m。

### 2.1 生成动作（机器人不动，仅转换 CSV）

```bash
python3 make_stand_arm_100_action.py \
  --trajectory-csv tiangong3_joint_trajectory_10.csv \
  --arm-pose-json initial_pose_M.json \
  --initial-stand-yaw 0 --initial-stand-roll 0 --initial-stand-pitch 0 \
  --work-stand-height 0.99 --output-dir run_line
```

pass-through 默认开：CSV 原样转动作，不加 approach/重定时。
**预期：667 步 / 13.32 s**（步数明显不是 667 就停下来检查）。
若现场起始位不是 M：动作仍从 M 开始，播放器执行前会平滑过渡（默认只告警）。

### 2.2 自检 + 预检

```bash
python3 30_check_deploy_action.py run_line/stand_waist3axis_right_arm_100_percent.json
# 必须输出 GO（结构/pass-through/首帧/站高）
python3 play_stand_arm_json.py run_line/stand_waist3axis_right_arm_100_percent.json --check-only
```

### 2.3 干跑（机器人动，喷涂命令只打印，不动设备）

```bash
python3 play_stand_arm_json.py run_line/stand_waist3axis_right_arm_100_percent.json --execute \
  --spray-timeline spray_timeline.json --spray-backend sdk \
  --spray-on-cmds a_pump_start,b_pump_start \
  --spray-off-cmds a_pump_stop,b_pump_stop --spray-dry-run
```

期望日志：`[spray-sdk-dry] t=2.69s -> ON [...]`、`t=9.16s -> OFF [...]`。

### 2.4 实喷

去掉 `--spray-dry-run`，其余不变。播放器结束/中断会自动执行全停（`stop_all`，撤销控制权）；要交还原任务平台再加 `--spray-deactivate-on-exit`。

## 命令组说明（按现场工艺选）

- 文档已列命令：`fan_start/stop`、`mixer_start/stop`、`a_pump_start/stop`
  （泵→阀 / 阀→泵）、`b_pump_start/stop`、`a_lower_start/stop`、
  `b_lower_start/stop`（仅电磁阀）
- **“喷涂模式”组合命令名文档未给出**；若 SDK 提供，直接：
  `--spray-on-cmds spray_start --spray-off-cmds spray_stop`
- 单组份只用 A 泵：`--spray-on-cmds a_pump_start --spray-off-cmds a_pump_stop`
- 首次实喷建议先用 `--group fan` / 单泵验证方向，再上完整组合
- 旧 Modbus 后端仍保留：`--spray-backend modbus`（本包默认不用）

## 收尾流程（pentu_sdk 第 9 节）

- **9.1 全停** `stop_all`：停止所有输出并撤销控制权；之后不要再发 `release`。
  播放器正常结束/异常中断自动执行，日志 `[spray-sdk] stop_all: OK`。
- **9.2 停用并释放 PLC**（交还原任务平台）：`--deactivate` 或播放器
  `--spray-deactivate-on-exit`；核对 inactive / active=false / connected=false /
  commanded_outputs 为空。
- **9.4 只交下一位 SDK 成员**：`--handover`（只 release，不发 stop_all，SDK 保持 active）。

## 安全

- 启动命令操作真实设备：确认现场安全、急停在手边、执行期间不碰遥控器/不触发巡逻任务
- 第一次先干跑（2.3），确认 ON/OFF 时刻与动作对得上再实喷
- 若中止后机器仍在喷：立即现场急停，把播放器日志（`[spray-sdk] ... FAIL` 行）回传

## 回传内容

1. 测试一：`--status` / `--prepare` / 各组 `--run-s 2` 的完整终端输出
2. 测试二：2.1 的步数/时长、2.2 的 GO/NO-GO、2.3 干跑日志里 ON/OFF 两行、实喷日志
3. 任何失败：完整报错 + `ros2 interface show sprayer_interfaces/srv/Command` 输出
