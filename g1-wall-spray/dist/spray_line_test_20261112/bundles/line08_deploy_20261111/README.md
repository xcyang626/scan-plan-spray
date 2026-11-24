# 单直线工艺参数测试 · line08 保守版 · 2026-11-11

计划 `station/t3_plans/plan_20261111_line08`（脚本 `scripts/43_single_line_test.py --v-max 1.3` 生成）。
一键部署：`bash scripts/46_deploy_line_test.sh line08 [--generate]`（只准备，不执行）。

> 这是**保守版**：0.8797 m、u 0..0.88，适合 1.1 m 宽试验墙。
> URDF 可达最长恒速线是 `station/t3_runs/line145c_deploy_20261111/`（1.0132 m，h=1.45，需墙覆盖 u -0.249..0.765）。

## 计划指标

| 项 | 值 |
|---|---|
| 直线 | 行高 **1.70 m**，u **0.000 → 0.8797 m**（保守版；URDF 极限见 line145c） |
| 喷涂速度 | **严格 0.08 m/s**（--v-max 1.3，直线段关节峰速 1.28 rad/s 不触发速度门） |
| 走线 | 177 点 @5mm，11.00 s；全程 372 点 / **18.02 s**（起步实际 3.0 + 走线 11.0 + 回位 4.0） |
| 精度 | IK 路点 pos ≤3.50 mm / axis ≤0.39°；MuJoCo 落点 mean 1.21 / p95 2.96 / max 5.67 mm（末端） |
| 连续性 | 零换支（最大步 0.080 rad）；首帧=末帧=实测位 M，可重复执行 |
| 自接触 | 全程非相邻链接最小间隙 +7.9 mm，无穿透 |
| 启停 | 开 **3.07 s**（u=0.005）→ 关 **13.85 s**（u=0.868），实喷 0.863 m；off-lead 0.15 s。时刻按实际 t_wp（起步段被速度门拉伸，不能用名义 pre_s） |
| 关节 | 全程峰值 1.49 rad/s（30Hz 插值含起步/回位）；喷涂窗口加速度峰 17.6 rad/s²（u=0.27 腕pitch / u=0.59 肘pitch，IK 关节重分配处，优于 cont64） |
| 贴限位 | 86 点距文档限位 <0.01 rad（带边跨身段，与 cont64 同口径，实机放宽政策只报告） |

速度/边距调整（工作站重生成，不覆盖本目录）：

```bash
/home/yang/miniconda3/envs/isaaclab/bin/python scripts/43_single_line_test.py \
  --out station/t3_plans/plan_20261111_line08_v2 --speed 0.06 \
  --off-lead 0.15 --on-lag 0.0
# 指定直线跳过搜索: --h 1.70 --u-lo 0.0 --u-hi 0.8797
# 换起始位: --home-q <实测10关节>
# 注意: 43 默认 --v-max 1.2 的"恒速裁切"会把本线裁到 0.31m
# (中段两处 IK 关节重分配触发速度门); 要全长 0.88m 必须 --v-max 1.3。
```

仿真看片：`<plan>/sim_spray_signal.mp4`（信号灯+时间轴+喷嘴特写，
`scripts/45_sim_spray_signal.py` 渲染）。

## 本目录文件

- `tiangong3_joint_trajectory_10.csv` — 372 点源轨迹（21 导出，零钳位/零 IK 失败/零跳变）
- `spray_timeline.json` — 启停时间轴（与动作时间轴同基准 t_wp）
- `play_stand_arm_json.py` — **d7b7bb2f**，含 SprayGate（Modbus）与 SprayGateSDK（ROS 2 SDK 后端）
- `sprayer_sdk_ctl.py` — 40c3c88c，喷涂机 SDK 控制封装（生命周期/token/命令/遥测）
- `48_sprayer_sdk_test.py` — be068a3c，喷涂机单独控制测试（--status/--prepare/--group）
- `action_math.py` — e4a51177（与主机已验证版一致）
- `30_check_deploy_action.py` — 068325f5
- `spray_modbus.py` — 旧 Modbus 后端依赖（SDK 后端不需要）
- `verify_converter_math.py` — 转换核对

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
1. 工作站 scp 本目录到主机 `~/tour_dome/tiangong_line08_20261111/`，补 make（上条）。
2. 生成（机器人不动，只采集）：
   ```bash
   python3 make_live_100_action.py --trajectory-csv tiangong3_joint_trajectory_10.csv \
     --output-dir run_line08 --stand-height 0.99 --stand-height-tolerance 1.0
   ```
3. 自检：`python3 30_check_deploy_action.py run_line08/<action>.json` → 必须 GO
   （首帧=M、站高 0.99、max arm diff≈0）。
4. 预检：`python3 play_stand_arm_json.py run_line08/<action>.json --check-only`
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
   python3 play_stand_arm_json.py run_line08/<action>.json --execute \
     --spray-timeline spray_timeline.json --spray-backend sdk \
     --spray-on-cmds a_pump_start,b_pump_start \
     --spray-off-cmds a_pump_stop,b_pump_stop --spray-dry-run
   ```
   期望事件：`t=3.07s -> ON`、`t=13.85s -> OFF`。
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


## 搜索结论（2026-11-11 修正）

旧版按 u 0~1.0 扫描得到的 0.88 m 是**扫描窗截断**，不是 URDF 极限。
把 u 放宽到 -0.6~0.9 后，h=1.45 的连续恒速段到 **1.0132 m**
（`station/t3_runs/line145c_deploy_20261111/`）。本包 0.88 m 只作为
1.1 m 宽试验墙的保守版保留。