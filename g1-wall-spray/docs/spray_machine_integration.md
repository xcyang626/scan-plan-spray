# 喷涂机启停集成（Modbus TCP）

## 1. 接口（来自厂商 PenTu_test / Test0928）

- PLC：`192.168.2.1:502`，Modbus TCP，从站 `1`。
- 地址用**协议偏移地址**（与 C# 源码 `WriteSingleRegister/ReadHoldingRegisters` 的 addr 一致）。
- "自动界面 → 操作栏"的四个瞬时按钮（按下置位、松开复位）：

| 命令 | 保持寄存器 | 位 | 说明 |
|---|---|---|---|
| 预喷涂启停 | 13 | 0 | 可选 |
| **正常喷涂模式启停** | **13** | **1** | **默认** |
| 流体阀启停 | 9 | 2 | 若实际快阀是这一个，用 `--spray-cmd valve` |
| 吹扫启停 | 12 | 3 | 可选 |

- 模拟量（只读/只写）参考 `通讯参数列表.xlsx`：风机频率 232、A/B 备压阀 207/211、流量 10/20 等。

## 2. 时间轴规则（用户定稿 2026-11-11）

- 水平段（`kind == stroke`）：喷。
- 竖直换行段（`kind == connector`）：停，避免带边重复喷涂。
- 结束：停。
- 边距：`--off-lead 0.15s`（水平段结束前关，防拐角拖尾）、`--on-lag 0.15s`（水平段开始后开，防拐角重复）。可按现场阀门响应调。
- 需要预压：`--first-on-lead 1.0`（第一行提前开，会朝空气喷一点）；需要吹净：`--last-off-lag 0.3`。

## 3. 文件

| 文件 | 作用 |
|---|---|
| `scripts/make_spray_timeline.py` | 从计划 `trajectory.npz` 的 `kind/t_wp` 生成 `spray_timeline.json` |
| `scripts/spray_modbus.py` | 无依赖 Modbus TCP 客户端；`--pulse normal` / `--hold 1` 现场单点测试 |
| `scripts/spray_player.py` | 独立时间轴播放器（不依赖 ROS，台架联调用） |
| `scripts/vendor/.../play_stand_arm_json.py` | 已加 `--spray-timeline`，按动作步时间实时脉冲 |

## 4. 使用流程

1) 生成时间轴（工作站）：

```bash
python3 scripts/make_spray_timeline.py \
  --plan station/t3_plans/<plan> \
  --out station/t3_plans/<plan>/spray_timeline.json
```

2) 现场先确认单点命令（机器急停在手边；先 `--dry-run`）：

```bash
python3 scripts/spray_modbus.py --read 13          # 看寄存器
python3 scripts/spray_modbus.py --pulse normal --ms 200 --dry-run
python3 scripts/spray_modbus.py --pulse normal --ms 200
```

3) 只跑喷枪时间轴（机器人不动），验证开关时序：

```bash
python3 scripts/spray_player.py --timeline <plan>/spray_timeline.json --dry-run --mode pulse
```

4) 和机器人动作一起跑（机器人主机上；先把 `spray_modbus.py` 拷到播放器同目录）：

```bash
python3 play_stand_arm_json.py action.json --execute \
  --spray-timeline spray_timeline.json \
  --spray-cmd normal --spray-mode pulse --spray-pulse-ms 200 \
  --spray-dry-run          # 先干跑看事件
# 确认后去掉 --spray-dry-run
```

## 5. 安全

- **pulse vs level**：厂商按钮是瞬时按钮，默认 `pulse`（上升沿启停）。若实测发现"按 200ms 只喷 200ms"，说明 PLC 是电平语义，改 `--spray-mode level`。
- 开始前确认喷涂机处于**停止**状态；`--spray-force-off` 只在确认当前是开的时候用（脉冲会把它关掉）。
- 播放器异常/中断时会自动补一次 OFF（仅当本轮开过）。
- 网络：机器人主机（192.168.2.101）先 `ping 192.168.2.1`，再 `--read 13` 确认连通。
- 自动模式的风机/泵参数需要先在喷涂机上设好；本集成只做"启停"。

## 6. 单直线工艺参数测试（2026-11-11）

带喷枪 URDF 可达最长**恒速**水平线（同一路径只变速度）：

| 版本 | 线 | 速度 | 用途 |
|---|---|---|---|
| `station/t3_plans/plan_20261111_band_line145` | h=1.45 m，u 0.105..0.64，**0.535 m** | 0.08 m/s（严格 0.0800） | **工艺测试主用**：最大带宽策略带的一行，墙只需覆盖 0.535 m |
| `station/t3_plans/plan_20261111_line145c` | h=1.45 m，u -0.2485..0.7648，**1.0132 m** | 0.08 m/s（严格 0.0800） | URDF 伸展极限参考；墙需覆盖 1.013 m |
| `station/t3_plans/plan_20261111_line08b` | h=1.70 m，u 0..0.8797，**0.8797 m** | 0.08 m/s | 保守版；适合 1.1 m 宽墙 |

- 生成：`scripts/43_single_line_test.py`（默认搜索 u 0..1.0 会截断最长线，
  找 URDF 极限要放宽 `--u-scan-lo/hi`）；端点被关节速度门拉伸会自动裁掉，
  保证整条线恒速。
- 变速：`scripts/44_respeed_single_line.py --plan <plan> --speed 0.06 --out <new>`
  （复用几何，秒级）。0.12 m/s 需 `--v-max 1.55` 才保持恒速。
- 验证链：`05_export_tiangong.py` → `25_validate_nozzle_mujoco.py` →
  `21_plan_to_vendor_csv.py`；部署包与现场运行单在各 plan 的
  `deploy_line145c/` / `deploy_line08b/` 目录。
- 启停：`spray_timeline.json` 由 43/44 直接生成，`play_stand_arm_json.py`
  用 `--spray-timeline` 播放；控制台 8091 不触发喷枪，必须走终端。
