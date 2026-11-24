# 团队使用与逐项验证

第 1～10 节在机器人 SSH 终端执行。示例 ROS 域为 0，换成部署时的实际域。读取使用话题，写入使用服务；没有控制话题。
支持风机、搅拌机、A/B 泵阀、喷涂模式、吹扫、工艺参数和传感器。以下启停命令操作真实设备，按需逐项执行。

每次机器人重启后的固定顺序：**第 1 节 → 第 2.1 节 → 第 2.2 节 → 第 3 节确认有效数据 → 第 4 节获取控制权 → 按需操作 → 第 9 节结束。**
第 2.1、2.2 节必须按顺序执行，不是二选一。全过程使用同一个终端；某步失败就停止，不继续发送设备命令。

## 1. 加载环境

每个新终端执行：

```bash
source /opt/ros/jazzy/setup.bash
source /opt/sprayer_sdk/current/bin/env.sh
export ROS_DOMAIN_ID=0
```

## 2. 检查 SDK 通讯，必要时恢复服务

### 2.1 检查通讯，失败时恢复

开机后也按本节操作，不用自行估计等待时间。`systemctl active` 只表示进程在运行，不能证明 SDK 能响应。
**以下代码会在通讯失败时重启 SDK。执行前须确认其他成员没有使用 SDK、设备已停止，原任务平台已断开喷涂机；无法确认时请负责人处理。**

```bash
SDK_READY=0

sprayer_probe() {
  timeout 12s /usr/bin/python3 -c '
from sprayer_client import SprayerClient
import json
sdk = SprayerClient("startup_check", timeout=3.0)
try:
    print(json.dumps(sdk.status(), ensure_ascii=False))
finally:
    sdk.close()
'
}

sprayer_check_ready() {
  if sprayer_probe; then
    echo 'SDK可访问，无需重启'
    return 0
  fi
  echo 'SDK不可访问，尝试重启SDK服务'
  sudo systemctl restart sprayer-sdk.service || return 1
  for attempt in {1..5}; do
    sleep 2
    if sprayer_probe; then
      echo 'SDK通讯已恢复'
      return 0
    fi
  done
  echo 'SDK仍不可访问，停止后续测试，请保留以下日志交给负责人'
  sudo journalctl -b -u sprayer-sdk.service -n 50 --no-pager
  return 1
}

if sprayer_check_ready; then
  SDK_READY=1
fi
```

看到“SDK可访问，无需重启”或“SDK通讯已恢复”才继续。重启需要管理员权限，无权限请负责人执行。
若提示仍不可访问，不继续第 3～8 节，不额外启动第二份 SDK。此流程是开机通讯异常的恢复办法，尚未永久修复 DDS 网卡就绪时序问题。

### 2.2 配置并激活，成功后才能进入第 3 节

无论第 2.1 节是直接成功还是重启恢复成功，都执行下面整段。使用你已验证成功的 change_state 服务，自动判断是否需要配置或激活，不依赖旧版 sdk_on.sh。

```bash
sprayer_transition() {
  local reply
  reply="$(timeout 20s ros2 service call /sprayer_sdk/change_state \
    lifecycle_msgs/srv/ChangeState "{transition: {id: $1}}")" || return 1
  printf '%s\n' "$reply"
  case "$reply" in
    *"ChangeState_Response(success=True)"*) return 0 ;;
    *) echo '状态切换未确认成功'; return 1 ;;
  esac
}

sprayer_activate() {
  local snapshot phase
  snapshot="$(sprayer_probe)" || return 1
  phase="$(printf '%s\n' "$snapshot" | /usr/bin/python3 -c \
    'import json,sys; print(json.load(sys.stdin)["lifecycle_state"])')" || return 1
  case "$phase" in
    unconfigured)
      sprayer_transition 1 || return 1
      sprayer_transition 3 || return 1
      ;;
    inactive) sprayer_transition 3 || return 1 ;;
    active) echo 'SDK已经激活，不重复切换' ;;
    *) echo "当前状态不允许激活：$phase"; return 1 ;;
  esac
  snapshot="$(sprayer_probe)" || return 1
  printf '%s\n' "$snapshot" | /usr/bin/python3 -c '
import json,sys
s = json.load(sys.stdin)
print(json.dumps(s, ensure_ascii=False))
if s["lifecycle_state"] != "active" or not s["active"] or not s["connected"] or s["fault"]:
    sys.exit("激活或PLC连接检查失败，停止后续测试")
print("SDK已激活、PLC已连接，可以进入第3节")
'
}

if [ "${SDK_READY:-0}" = 1 ]; then
  SDK_READY=0
  if sprayer_activate; then
    SDK_READY=2
  else
    echo '激活未成功，停止后续测试'
  fi
else
  echo '先完成第2.1节通讯检查，不进入第3节'
fi
```

看到“SDK已激活、PLC已连接，可以进入第3节”才继续。此步骤不会启动风机或泵。
若 owner 非空，等当前控制者释放，不重启抢占。直接调用的状态编号：1=配置、3=激活、4=停用。

<!-- ## 3. 读取数据（无需控制权）

持续读取，Ctrl+C 结束订阅：

```bash
ros2 topic echo /sprayer_sdk/state
```

只读一帧或查询管理状态：

```bash
ros2 topic echo /sprayer_sdk/state --once
ros2 topic echo /sprayer_sdk/status --once
ros2 service call /sprayer_sdk/get_status std_srvs/srv/Trigger '{}'
```

单独读字段，先确认 valid 为 true： -->

```bash
ros2 topic echo /sprayer_sdk/state --field valid --once
ros2 topic echo /sprayer_sdk/state --field current_pressure --once
ros2 topic echo /sprayer_sdk/state --field current_frequency --once
ros2 topic echo /sprayer_sdk/state --field a_current_flow --once
ros2 topic echo /sprayer_sdk/state --field a_current_opening --once
ros2 topic echo /sprayer_sdk/state --field b_current_flow --once
ros2 topic echo /sprayer_sdk/state --field b_current_opening --once
ros2 topic echo /sprayer_sdk/state --field tension_pressure_n --once
ros2 topic echo /sprayer_sdk/state --field displacement_cm --once
```

| 字段 | 含义 |
| --- | --- |
| current_pressure / current_frequency | 风机当前压力 / 频率 Hz |
| a_current_flow / a_current_opening | A 当前流量 / 开度 % |
| b_current_flow / b_current_opening | B 当前流量 / 开度 % |
| tension_pressure_n / displacement_cm | 拉力 N / 位移 cm |
| enabled_modules / commanded_outputs | 启用模块 / SDK记录的开启或可能未停止输出 |

无效或过期值不能当作零；commanded_outputs 不是硬件运行反馈。当前支持读取实际遥测，不提供工艺设定值的通用读回服务。

## 4. 获取写控制权

第 4～9 节在同一个终端执行。整段复制执行：自动申请、提取 TOKEN 并后台续约，不需要手打 token，也不会启动设备。

```bash
sprayer_test_acquire() {
  local reply
  if [ -n "${RENEW_PID:-}" ] && kill -0 "$RENEW_PID" 2>/dev/null; then
    echo '本终端已有续约任务，请先按第9节释放，再重新申请'
    return 1
  fi
  reply="$(ros2 service call /sprayer_sdk/control sprayer_interfaces/srv/Control \
    "{operation: acquire, client_name: team_test, lease_seconds: 60.0}")" || return 1
  case "$reply" in
    *"Control_Response(success=True,"*) ;;
    *) printf '%s\n' "$reply"; echo '申请失败，先处理占用或连接问题'; return 1 ;;
  esac
  TOKEN="$(printf '%s\n' "$reply" | /usr/bin/python3 -c \
    'import re,sys; m=re.search(r"token=\x27([A-Za-z0-9_-]+)\x27",sys.stdin.read()); sys.exit("未取得token") if m is None else print(m.group(1))')" || return 1
  export TOKEN
  (
    while true; do
      reply="$(ros2 service call /sprayer_sdk/control sprayer_interfaces/srv/Control \
        "{operation: renew, token: '$TOKEN'}")" || exit 1
      case "$reply" in
        *"Control_Response(success=True,"*) printf '续约成功\n' ;;
        *) printf '%s\n' "$reply"; echo '续约失败，请停止测试'; exit 1 ;;
      esac
      sleep 15
    done
  ) > /tmp/sprayer_team_renew.log 2>&1 &
  RENEW_PID=$!
  echo 'TOKEN已自动设置，自动续约已启动，可以继续第5节'
}
sprayer_test_acquire
```

只启动一次，用完在第 9 节关闭。查看续约：`tail /tmp/sprayer_team_renew.log`，应显示“续约成功”。若申请失败，不继续第 5 节；若续约失败，停止测试、核对设备，再按第 9 节清理后重新申请。

## 5. 设置工艺参数

示例值按现场工艺调整；设置不会自动启动设备。预期每条响应 `success=True`。

| 参数名称 | 含义 |
| --- | --- |
| fan_manual_frequency | 风机手动频率 |
| mixer_manual_frequency / mixer_auto_frequency | 搅拌手动 / 自动频率 |
| a_manual_opening / b_manual_opening | A / B 手动开度 |
| fan_auto_pressure / fan_auto_error | 风机自动目标压力 / 允许误差 |
| mixer_auto_time | 搅拌自动延时 |
| a_auto_flow / a_auto_error | A 自动目标流量 / 允许误差 |
| b_auto_flow / b_auto_error | B 自动目标流量 / 允许误差 |

```bash
ros2 service call /sprayer_sdk/setpoint sprayer_interfaces/srv/Setpoint "{token: '$TOKEN', name: fan_manual_frequency, value: 30.0}"
ros2 service call /sprayer_sdk/setpoint sprayer_interfaces/srv/Setpoint "{token: '$TOKEN', name: mixer_manual_frequency, value: 20.0}"
ros2 service call /sprayer_sdk/setpoint sprayer_interfaces/srv/Setpoint "{token: '$TOKEN', name: a_manual_opening, value: 50.0}"
ros2 service call /sprayer_sdk/setpoint sprayer_interfaces/srv/Setpoint "{token: '$TOKEN', name: b_manual_opening, value: 50.0}"
```



频率 0～100 Hz、开度 0～100%；搅拌频率为整数，延时 INT 为 0～32767。压力、流量、误差及延时工程单位按 PLC 标定。搅拌自动/手动频率写同一寄存器，不是模式切换。

## 6. 设备启停

复制完整代码块，保留末尾双引号。若出现单独的 >，表示命令未闭合，按 Ctrl+C 取消后完整重贴。命令尚未发送，Ctrl+C 也不会替你关闭先前已启动的设备，请重新发送停止命令并确认 success=True。

每组按顺序执行，启动约 2 秒后停止。

### 风机

```bash
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: fan_start}"
sleep 2
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: fan_stop}"
```

### 搅拌机

```bash
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: mixer_start}"
sleep 2
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: mixer_stop}"
```

### A 泵与对应电磁阀

组合启动 `a_pump_start` = 开 A 隔膜泵 → 开 A 电磁阀；组合停止 `a_pump_stop` = 关 A 电磁阀 → 停 A 隔膜泵。

```bash
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: a_pump_start}"
sleep 2
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: a_pump_stop}"
```

### B 泵与对应电磁阀

组合启动 `b_pump_start` = 开 B 隔膜泵 → 开 B 电磁阀；组合停止 `b_pump_stop` = 关 B 电磁阀 → 停 B 隔膜泵。

```bash
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: b_pump_start}"
sleep 2
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: b_pump_stop}"
```

A/B 启动先泵后阀，停止先阀后泵，不自动切换喷涂模式。

### 单独开关电磁阀

以下仅操作对应电磁阀，不会启动隔膜泵。在已获取 TOKEN 的同一终端按需逐条执行。

开 A 电磁阀：

```bash
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: a_lower_start}"
```

关 A 电磁阀：

```bash
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: a_lower_stop}"
```

开 B 电磁阀：

```bash
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: b_lower_start}"
```

关 B 电磁阀：

```bash
ros2 service call /sprayer_sdk/command sprayer_interfaces/srv/Command \
  "{token: '$TOKEN', command: b_lower_stop}"
```



## 9. 用完关闭

本节统一结束流程：**全停确认 → 关闭续约、清除 TOKEN → 停用并释放 PLC → 如需重启再重启。**
用于结束本次独占测试、交接任务平台或重启机器人。执行前确认没有其他成员在使用设备。
如果只是交给下一位 SDK 成员继续使用，请只执行第 9.4 节，不执行本节的全停/停用流程。

### 9.1 确认全停

在前面测试使用的同一终端执行。SDK 已 active 时发送全停；已停用时不重新连接 PLC。

```bash
SDK_STOP_OK=0
SDK_FINISHED=0

sprayer_finish_stop() {
  local snapshot phase reply
  snapshot="$(sprayer_probe)" || return 1
  phase="$(printf '%s\n' "$snapshot" | /usr/bin/python3 -c \
    'import json,sys; print(json.load(sys.stdin)["lifecycle_state"])')" || return 1
  case "$phase" in
    active) ;;
    inactive|unconfigured)
      echo 'SDK已停用，不重连PLC；请现场确认设备已停止'
      return 0
      ;;
    *) echo "无法确认全停，当前状态：$phase"; return 1 ;;
  esac
  reply="$(timeout 20s ros2 service call /sprayer_sdk/stop_all std_srvs/srv/Trigger '{}')" || return 1
  printf '%s\n' "$reply"
  case "$reply" in
    *"Trigger_Response(success=True,"*) echo '全停指令已确认，请现场确认设备已停止'; return 0 ;;
    *) echo '全停未确认，不继续停用或重启，请检查设备和日志'; return 1 ;;
  esac
}

if sprayer_finish_stop; then
  SDK_STOP_OK=1
fi
```

确认全停成功并现场检查设备停止后，继续第 9.2 节。失败或超时时不继续重启测试。
**stop_all 已撤销当前控制权，所以后面只清除 TOKEN，不再发送 release，避免重复释放无效 token。**

### 9.2 关闭续约、停用 SDK

只在第 9.1 节成功且设备停止后执行。使用直接生命周期服务，不依赖旧版 sdk_off.sh。

```bash
sprayer_deactivate() {
  local snapshot phase
  snapshot="$(sprayer_probe)" || return 1
  phase="$(printf '%s\n' "$snapshot" | /usr/bin/python3 -c \
    'import json,sys; print(json.load(sys.stdin)["lifecycle_state"])')" || return 1
  case "$phase" in
    active) sprayer_transition 4 || return 1 ;;
    inactive|unconfigured) echo 'SDK已处于停用状态' ;;
    *) echo "无法确认停用，当前状态：$phase"; return 1 ;;
  esac
  snapshot="$(sprayer_probe)" || return 1
  printf '%s\n' "$snapshot" | /usr/bin/python3 -c '
import json,sys
s = json.load(sys.stdin)
print(json.dumps(s, ensure_ascii=False))
if s["lifecycle_state"] not in ("inactive", "unconfigured") or s["active"] or s["connected"] or s["commanded_outputs"]:
    sys.exit("停用或释放PLC未确认，禁止交接")
print("SDK已停用并释放PLC，可以交接任务平台")
'
}
if [ "${SDK_STOP_OK:-0}" = 1 ]; then
  if [ -n "${RENEW_PID:-}" ]; then
    kill "$RENEW_PID" 2>/dev/null || true
    wait "$RENEW_PID" 2>/dev/null || true
  fi
  unset RENEW_PID TOKEN
  if sprayer_deactivate; then
    SDK_READY=0
    SDK_FINISHED=1
    echo '结束流程已完成'
  else
    SDK_FINISHED=0
    echo '停用未成功，不交接、不重启，请检查设备和日志'
  fi
else
  echo '先完成第9.1节全停确认，不继续停用或重启'
fi
```

看到“结束流程已完成”，并确认 inactive（或原本 unconfigured）、active=false、connected=false、commanded_outputs=[]，才可让原平台连接。
节点仍常驻，正常结束不用 systemctl stop，也不会关闭其他机器人程序。

<!-- ### 9.3 需要重启机器人时才执行

在同一终端完成第 9.1、9.2 节并现场确认设备停止后：

```bash
if [ "${SDK_FINISHED:-0}" = 1 ]; then
  sudo reboot
else
  echo '结束流程未完成，不重启；先检查第9.1、9.2节结果'
fi
``` -->

重启后重新 SSH 登录，从第 1 节开始；旧终端的 TOKEN、续约和 SDK_READY 等变量不再使用。不需要重新编译安装。

### 9.4 仅交给下一位 SDK 成员（替代 9.1～9.3）

保留 SDK active，只停止本会话输出并释放控制权；不执行全停、不停用节点，不重启机器人：

```bash
if [ -n "${RENEW_PID:-}" ]; then
  kill "$RENEW_PID" 2>/dev/null || true
  wait "$RENEW_PID" 2>/dev/null || true
fi
unset RENEW_PID
ros2 service call /sprayer_sdk/control sprayer_interfaces/srv/Control \
  "{operation: release, token: '$TOKEN'}"
```

release 返回 success=True 并确认本会话设备停止后，执行 `unset TOKEN`，再让下一位申请控制权。
若已执行 stop_all，token 已失效，不再执行本节；若释放失败，请核对状态，不把它当作已交接成功。

