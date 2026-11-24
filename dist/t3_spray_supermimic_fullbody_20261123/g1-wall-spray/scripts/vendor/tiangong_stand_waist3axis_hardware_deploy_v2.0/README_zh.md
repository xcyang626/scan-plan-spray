# 天工站立腰三轴+右臂 100% 真机部署包 v2.0

本包使用随包附带的 `joint_trajectory.csv`。机器人保持站立高度，只执行一遍 100% 轨迹：

1. 自动读取当前右臂 21–27、腰部 31–33、站立控制参考与实际状态；
2. 保持站高不变，以五次时间律从实机当前姿态过渡到 CSV 首点；
3. 同步执行 CSV 中的腰 yaw、roll、pitch 和右臂七关节；
4. 结束后以五次时间律回到采集到的初始姿态。

不会生成 10%/25%/50%/75% 探测动作，不会生成下蹲、低位第二遍或高度切换动作。生成器只读取反馈和写文件；只有播放器带 `--execute` 时才下发控制命令。

## 新轨迹摘要

- 8267 个源采样点，30 Hz，源时长 275.533 s。
- 腰 yaw：-0.3447 至 1.4668 rad。
- 腰 roll：-0.2972 至 0.4363 rad。
- 腰 pitch：-0.3149 至 0.1159 rad。
- 真机动作重采样为 50 Hz，并包含柔顺进入和返回段。

腰三轴映射公式为：

```text
stand_axis = 实机采集的当前stand_axis + CSV_axis - source_axis_zero
```

默认三个 `source_axis_zero` 均为 0。因此 CSV 首点并不会瞬间发送；播放器先保持实机采集姿态，再用默认 25 s 过渡到首点。

## 软件门限

按本次要求，数值门限相对旧包明显放宽：

| 项目 | 默认值 |
|---|---:|
| 反馈超时 | 3.0 s |
| 启动右臂误差 | 0.10 rad |
| 启动高度误差 | 0.08 m |
| 启动腰姿态误差 | 0.15 rad |
| 运行右臂跟踪误差 | 0.40 rad |
| 运行高度跟踪误差 | 0.10 m |
| 运行腰姿态跟踪误差 | 0.25 rad |
| 控制器已接受高度误差 | 0.03 m |
| 控制器已接受腰角误差 | 0.15 rad |
| 连续超限次数 | 25 次（50 Hz 下约 0.5 s） |
| 生成端腰速度/加速度 | 0.50 rad/s、2.50 rad/s² |
| 生成端右臂速度/加速度 | 0.90 rad/s、4.00 rad/s² |

仍保留以下硬保护：电机错误码非零立即中止、任一必需反馈过期立即中止、消息结构或 NaN/Inf 非法拒绝加载、站姿超出扩大后的绝对边界拒绝加载。终端中止不是物理急停。

## 1. 上传和解压

将压缩包传到算法板，例如 `~/tour_dome`，然后执行：

```bash
cd ~/tour_dome
unzip tiangong_stand_waist3axis_hardware_deploy_v2.0.zip
cd tiangong_stand_waist3axis_hardware_deploy_v2.0
```

## 2. 使用带 ROS 2 的系统 Python

不要在不含 `rclpy` 的 Conda 环境中生成或播放动作：

```bash
conda deactivate 2>/dev/null || true
ls /opt/ros
source /opt/ros/jazzy/setup.bash
source ~/tour_demo/install/setup.bash 2>/dev/null || true

python3 -c "import rclpy, numpy; print('ROS Python OK')"
```

如果 `/opt/ros` 下不是 `jazzy`，将命令中的 `jazzy` 替换为实际目录名。若自定义消息来自其他工作空间，再 source 对应的 `install/setup.bash`。

## 3. 离线自检

```bash
python3 verify_converter_math.py
```

必须看到三个 `PASS`。此步骤不连接也不控制机器人。

## 4. 站立状态下一次生成 100% 动作

机器人保持正常站立高度，遥控器回中，无其他节点持续改变站高或腰姿态，然后运行：

```bash
RUN_DIR="stand_waist3axis_100_$(date +%Y%m%d_%H%M%S)"

python3 make_live_100_action.py \
  --trajectory-csv joint_trajectory.csv \
  --output-dir "$RUN_DIR" \
  --stand-height 0.98 \
  --approach-s 25 \
  --return-s 25 \
  --task-ramp-s 3 \
  --max-total-duration-s 380
```

生成的唯一动作文件：

```text
$RUN_DIR/stand_waist3axis_right_arm_100_percent.json
```

`live_initial_state.json` 保存本次采集的右臂、腰部电机和站立状态；`manifest.json` 保存轨迹时长、速度/加速度及门限。

### 生成命令参数

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--trajectory-csv` | `joint_trajectory.csv` | 输入的腰三轴+右臂关节轨迹。 |
| `--output-dir` | 必填 | 本次动作输出目录；已存在时拒绝覆盖。 |
| `--stand-height` | 0.98 m | 全程固定站立高度。 |
| `--samples` | 30 | 初始状态平均采样帧数。 |
| `--capture-timeout` | 20 s | 等待完整反馈的最长时间。 |
| `--max-joint-speed` | 0.08 rad/s | 采集时允许的最大关节速度。 |
| `--max-joint-std` | 0.020 rad | 手臂/腰部采样标准差门限。 |
| `--max-stand-std` | 0.020 | 站立状态采样标准差门限。 |
| `--stand-height-tolerance` | 0.08 m | 已接受站高与目标站高允许偏差。 |
| `--stand-attitude-agreement` | 0.15 rad | 实际与已接受腰姿态的最大差值。 |
| `--approach-s` | 25 s | 当前姿态到 CSV 首点的五次曲线时间。 |
| `--return-s` | 25 s | CSV 末点回当前姿态的五次曲线时间。 |
| `--task-ramp-s` | 3 s | 任务轨迹首尾速度缓升缓降时间。 |
| `--max-total-duration-s` | 380 s | 完整动作最长允许时间。 |
| `--max-waist-speed` | 0.50 rad/s | 生成端腰三轴数值速度门限。 |
| `--max-waist-acceleration` | 2.50 rad/s² | 生成端腰三轴数值加速度门限。 |
| `--max-arm-speed` | 0.90 rad/s | 生成端右臂数值速度门限。 |
| `--max-arm-acceleration` | 4.00 rad/s² | 生成端右臂数值加速度门限。 |

## 5. 只预检，不发布

```bash
ACTION="$RUN_DIR/stand_waist3axis_right_arm_100_percent.json"

python3 play_stand_arm_json.py "$ACTION" \
  --check-only
```

必须显示 `Preflight passed` 和 `"ok": true`。`--check-only` 不发布任何动作。

## 6. 执行站立 100% 动作

确认机器人周围净空、实体急停有效、现场有人监护，并先关闭喷料：

```bash
python3 play_stand_arm_json.py "$ACTION" \
  --execute
```

播放器只发布 `/hric/robot/stand_cmd` 和 `/arm/cmd`。它不会直接发布 `/waist/cmd` 或 `/leg/cmd`。CSV 的 `spray_on` 仅作为源数据，本播放器不会控制喷枪。

### 播放器门限参数

所有门限均可在命令行继续调整，例如：

```bash
python3 play_stand_arm_json.py "$ACTION" --execute \
  --feedback-timeout 3.0 \
  --initial-arm-tolerance 0.10 \
  --initial-height-tolerance 0.08 \
  --initial-attitude-tolerance 0.15 \
  --tracking-arm-tolerance 0.40 \
  --tracking-height-tolerance 0.10 \
  --tracking-attitude-tolerance 0.25 \
  --accepted-height-tolerance 0.03 \
  --accepted-angle-tolerance 0.15 \
  --tracking-grace 3.0 \
  --max-consecutive-errors 25
```

其中 `attitude` 同时覆盖 roll、pitch、yaw 三轴最大误差。软件门限放宽不代表动作已证明稳定；实体急停、防倾倒和机器人自身保护仍应保持启用。
