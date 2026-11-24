# 喷涂机 SDK 控制 · 轨迹规划集成包（2026-11-18）

机器人上已安装喷涂机 SDK（ROS 2 服务，命名空间 `/sprayer_sdk/*`）。本包提供一套**实机跑过**
的控制封装，用来把「按轨迹时间开喷 / 关喷」接进任意轨迹执行程序。

- 控制器本体不依赖我们的规划代码，只需要 ROS 2 + `sprayer_interfaces`（由 SDK 环境提供）。
- `reference/play_stand_arm_json.py` 是我们机器人上真实用过的动作播放器，**只作集成参考**，
  依赖我们自己的 `/arm/cmd`、`stand_cmd` 话题，不要直接拿去跑。

## 1. 目录

```
sprayer_sdk_handoff_20261118/
├── README.md                          本文件
├── SHA256SUMS                         校验清单（sha256sum -c SHA256SUMS）
├── sdk/
│   ├── sprayer_sdk_ctl.py             控制封装（实跑版，443 行）
│   │                                  SprayerSDK：生命周期/控制权/命令/遥测
│   │                                  SprayGateSDK：按时间轴自动开/关喷
│   └── 48_sprayer_sdk_test.py         单机测试工具（不动机器人）
├── examples/
│   ├── integration_example.py         最小集成示例：轨迹循环里每周期喂 t 给喷涂门
│   ├── make_spray_timeline.py         从规划结果生成开关时间轴（numpy）
│   └── spray_timeline.example.json    一条真实直线的开关时间轴样例
├── reference/
│   └── play_stand_arm_json.py         实机播放器（SDK 后端接线参考）
└── vendor_docs/
    └── pentu_sdk_api.md               厂商接口文档（2026-11-12 版，含第 9 节收尾流程）
```

## 2. 环境（每个新终端）

```bash
source /opt/ros/jazzy/setup.bash
source /opt/sprayer_sdk/current/bin/env.sh
export ROS_DOMAIN_ID=0        # 换成现场部署的实际域
```

开机后 SDK 可能因 DDS 网卡就绪时序起不来：`systemctl status` 显示 active，
但 `ros2 service list | grep sprayer` 为空、journal 里有
`TRANSPORT_UDPV4 Error: All whitelist interfaces were filtered out`。
处理：`sudo systemctl restart sprayer-sdk.service`（重启后从 unconfigured 开始）。

## 3. 接口速查

| 服务 | 类型 | 用途 |
|---|---|---|
| `/sprayer_sdk/change_state` | `lifecycle_msgs/srv/ChangeState` | 1=configure 3=activate 4=deactivate |
| `/sprayer_sdk/get_state` | `lifecycle_msgs/srv/GetState` | 查真实生命周期状态 |
| `/sprayer_sdk/control` | `sprayer_interfaces/srv/Control` | acquire / renew / release（写操作必须持 token） |
| `/sprayer_sdk/command` | `sprayer_interfaces/srv/Command` | 设备启停 |
| `/sprayer_sdk/setpoint` | `sprayer_interfaces/srv/Setpoint` | 工艺参数 |
| `/sprayer_sdk/stop_all` | `std_srvs/srv/Trigger` | 全停并撤销控制权 |
| `/sprayer_sdk/get_status` | `std_srvs/srv/Trigger` | 状态快照 |

话题：`/sprayer_sdk/state`（遥测）、`/sprayer_sdk/status`
（内容是 `{data: "<json>"}`，且 **configure 之后才创建**）。

- 生命周期：`unconfigured --(1)--> inactive --(3)--> active --(4)--> inactive`。
  **只发合法转换**，非法转换会让 SDK 节点直接崩（`Transition is not registered`）。
  用 `get_state` 判断当前状态，不要凭猜。
- 控制权：`acquire` 的 `lease_seconds` 服务端只接受 **2~60 秒**；拿到的 token
  需要每 **15 s** 续约一次；`release` 主动交还（不发停止命令）。
- `stop_all` = 停止所有输出 **并撤销控制权**，之后不要再 `release`（token 已失效）。

命令（`Command.command`，实测可用）：

| 组 | 命令 |
|---|---|
| 风机 | `fan_start` / `fan_stop` |
| 搅拌 | `mixer_start` / `mixer_stop` |
| A 泵阀 | `a_pump_start` / `a_pump_stop`（启动=泵→阀，停止=阀→泵） |
| B 泵阀 | `b_pump_start` / `b_pump_stop` |
| 仅电磁阀 | `a_lower_start/stop`、`b_lower_start/stop` |
| 模式位 | `normal_spray_on/off`（**只是置模式位，不会自己启动风机/泵**） |
| 预喷 / 流体阀 / 吹扫 | `pre_spray_on/off`、`fluid_valve_on/off`、`purge_start/stop`、`purge_mode_on/off` |

工艺参数（`setpoint`）：`fan_manual_frequency`、`mixer_manual_frequency`、
`a_manual_opening`、`b_manual_opening`、`a_auto_flow`、`b_auto_flow` 等；
频率 0–100 Hz、开度 0–100%。设置参数**不会**启动设备。

## 4. 集成方式 A（推荐）：SprayGateSDK

`SprayGateSDK` 把「时间轴 → 开/关喷命令」封装好：`prepare()` 激活并取控制权，
每个控制周期调一次 `tick(当前轨迹时间)`，内部自动续约；`shutdown()` 关喷并 `stop_all`。

```python
import json
from sprayer_sdk_ctl import SprayGateSDK   # sdk/sprayer_sdk_ctl.py

node = rclpy.create_node("my_planner")
tl = json.load(open("spray_timeline.json"))
gate = SprayGateSDK(
    node, tl,
    on_cmds="fan_start,mixer_start,a_pump_start,b_pump_start",
    off_cmds="b_pump_stop,a_pump_stop,mixer_stop,fan_stop",
    log=node.get_logger(), lease_s=60.0, client_name="my_planner")

try:
    gate.prepare()                 # 未激活则 configure→activate，然后 acquire
    for step in trajectory:        # ← 换成你的执行循环
        execute(step)
        gate.tick(t_now)           # ← 到点自动开/关喷；每 15s 自动续约
finally:
    gate.shutdown()                # 关喷 + stop_all（全停并撤销控制权）
```

工作区里可以直接跑示例（不需要机器人动作，只验证开关时序）：

```bash
python3 examples/integration_example.py \
  --timeline examples/spray_timeline.example.json \
  --on  fan_start,mixer_start,a_pump_start,b_pump_start \
  --off b_pump_stop,a_pump_stop,mixer_stop,fan_stop --dry-run
```

要点：
- `tick(t)` 的 `t` 必须和执行动作**同一时间基准**（我们从 `trajectory.npz:t_wp` 取）。
- `tick` 在「开喷命令失败」时抛 `RuntimeError`，应中止动作并进 `finally`。
- 长轨迹（>60 s）靠 15 s 续约；续约失败请当成故障，立即停喷。
- `prepare()` 之前没 `source env.sh` 会抛 `No module named 'sprayer_interfaces'`（动作未开始，安全）。
- 传入 `log` 可以是 `print`/lambda，也可以是 rclpy Logger（封装内已兼容）。

## 5. 集成方式 B：自己调 SprayerSDK

```python
from sprayer_sdk_ctl import SprayerSDK

sdk = SprayerSDK(node, log=node.get_logger())
ok, info = sdk.ensure_active()            # 自动选择合法生命周期转换
token = sdk.acquire("my_planner", lease_s=60)

sdk.command(token, "fan_start")           # 每 15s 调一次 sdk.renew_async(token)
...
sdk.stop_all()                            # 收尾：全停 + 撤权
```

## 6. 时序策略（我们实机定稿，可按工艺改）

- **开喷**：风机、搅拌、A 泵、B 泵**四路同一时刻连发**
  `fan_start,mixer_start,a_pump_start,b_pump_start`
- **关喷**：逆序 `b_pump_stop,a_pump_stop,mixer_stop,fan_stop`
- **提前量**：走线起点前 **4 s** 开喷（起步段预压）；走线结束瞬间关喷（off-lead 0）
- 单组份只出 A 料：`a_pump_start` / `a_pump_stop`
- `normal_spray_on/off` 只置模式位，不启动设备，**不要用它做出料启停**

时间轴格式（与轨迹时间同基准）：

```json
{ "duration_s": 24.986,
  "events": [ {"t": 4.945, "state": 1}, {"t": 19.295, "state": 0} ] }
```

`examples/make_spray_timeline.py` 可从规划结果（`trajectory.npz` 的 `kind/t_wp`）
自动生成：水平段开、竖直换行段关；参数 `--off-lead`、`--on-lag`、
`--first-on-lead`（提前开喷秒数）、`--last-off-lag`。

## 7. 上机自检顺序

```bash
# 1) 只读：生命周期 + 遥测（active / connected=true / fault=false）
python3 sdk/48_sprayer_sdk_test.py --status

# 2) 未激活则配置+激活（不动设备）
python3 sdk/48_sprayer_sdk_test.py --prepare

# 3) 单项验证（人在设备旁，急停在手边）
python3 sdk/48_sprayer_sdk_test.py --group fan      --run-s 2
python3 sdk/48_sprayer_sdk_test.py --group a_pump   --run-s 2
python3 sdk/48_sprayer_sdk_test.py --group b_pump   --run-s 2
python3 sdk/48_sprayer_sdk_test.py --group spray_all --run-s 3

# 4) 播放器/规划器干跑：只打印命令，不动设备
python3 examples/integration_example.py --timeline ... --on ... --off ... --dry-run

# 5) 实喷：去掉 --dry-run
```

## 8. 收尾语义（厂商第 9 节）

| 场景 | 做法 |
|---|---|
| 结束本次任务 / 交还原任务平台 | `stop_all`（9.1，全停+撤权）→ 需要时 `deactivate`（9.2，停用并释放 PLC，核对 `inactive` / `active=false` / `connected=false` / `commanded_outputs=[]`） |
| 只交给下一位 SDK 成员 | 不发 `stop_all`，只 `release`（9.4，SDK 保持 active） |

`48_sprayer_sdk_test.py` 默认收尾就是 `stop_all`；`--deactivate` 走 9.2，`--handover` 走 9.4。
异常中断时脚本会自动补发停止命令。

## 9. 已知坑（都踩过）

1. 没 `source env.sh` → `No module named 'sprayer_interfaces'`，在动作开始前中止。
2. 日志参数传 rclpy Logger 时，若封装按函数调用会报 `'RcutilsLogger' object is not callable`；
   本包已用 `_LogAdapter` 兼容 callable / Logger 两种。
3. `lease_seconds` 传 600 会被拒（`控制权时限必须在2至60秒之间`）；本包已钳到 2~60。
4. 盲目发非法生命周期转换会让 SDK 节点崩溃；用 `get_state` 驱动。
5. `/sprayer_sdk/status` 话题在 configure 之后才存在，且内容要拆 `{data: json}`。
6. `normal_spray_on` 只置模式位，不会启动风机/泵；出料必须显式设备命令。
7. 开机 DDS 白名单 bug：`sudo systemctl restart sprayer-sdk.service` 可恢复。
8. PLC（192.168.2.1）由机器人上的 SDK 服务连接，规划机不直连 PLC。
9. 播放器/规划器异常退出，务必在 `finally` 里 `stop_all`。

## 10. 安全

- 所有 `*_start` 命令操作真实设备（风机、泵、阀、出料）；执行前确认急停在手边、喷枪朝向安全。
- 第一次务必先 `--dry-run` 对时刻，再实喷。
- 风机频率 / 流量 / 开度等工艺参数需先在喷涂机面板设好；本包只做启停（可选 setpoint）。
- 喷涂期间不要触发机器人巡逻/遥控任务，不要有其他进程占用喷涂机控制权。
