# SONIC 部署到天工3 的可行性评估（2026-10-21）

> 结论先行：**SONIC 原样部署到天工3 不可行**。两个卡点性质不同：
> 执行层（Unitree DDS → ROS 2）是工程量，可以桥接/改 I/O 层；
> **策略层（SONIC 是 G1 专项 RL 策略）是硬约束**，天工3 比 G1 重 1.89×、腿长 1.48×，
> 零样本跑必然摔，只能重定向/重训。
> 喷涂交付本身**不需要 SONIC** —— 见第 4 节"天工3 执行通道"。

## 1. 事实对照

| 维度 | SONIC（本仓库 `gear_sonic_deploy`） | 天工3（本机 `xhumanoid_sdk`） |
|---|---|---|
| 自由度 | 硬编码 **29**（`std::array<double,29>`、动作/观测逐帧 29 维） | **31** revolute：腿12 + 腰3 + 头2 + 双腕各7 |
| 质量 | G1 34.8 kg | **65.8 kg** |
| 髋→踝 | 0.477 m（大腿 0.177 + 小腿 0.300） | **0.706 m**（0.306 + 0.400） |
| 站姿骨盆高 | 0.77~0.79 m | 0.96~0.99 m |
| 通信 | Unitree `unitree_hg` DDS：`LowState_` 收 / `LowCmd_` 发，500 Hz | ROS 2 Jazzy：`/robot_state`（`RobotState`）收，`/arm/cmd`（`ArmCtrl`+`MotorCtrl[]`）发 |
| 进低层控制 | `motion_switcher_client` 切模式 | SDK 示例直接发关节命令（是否需要切"开发者模式"待上机确认） |
| 策略 | `policy/sonic_v1_1`：encoder 1751 维 / decoder 994 维 / token 64，TensorRT(ONNX) | 无策略栈（SDK 只有单关节、传感器、语音等示例） |
| 命令语义 | LowCmd（q/dq/kp/kd/tau 29 路 @500Hz） | `MotorCtrl{name,pos,spd,cur}`（位置模式）或 `{kp,kd,pos,spd,tor}`（力位混合） |
| 参考输入 | 重定向运动（29 关节位置/速度 + anchor 朝向，10 帧历史） | 我们自己的规划：`wall_spray_motion.npz` 的 qpos38（free7+腿12+腰3+头2+双腕7） |

## 2. 两个卡点

### 2.1 策略（硬约束）

SONIC v1.1 是 **motion-tracking 策略**：观测含运动参考（29 关节位置/速度 + anchor 朝向）
+ 本体历史（关节位置/速度、上一步动作、重力方向、base 角速度）。它是在 G1 的
**运动学与动力学**上训出来的（足底几何、关节限位、PD 增益、质量分布都写进了策略）。
天工3 相对 G1：质量 ×1.89、腿长 ×1.48、站姿骨盆高 ×1.25 —— 同一个关节角给出的
骨盆高/关节力矩完全不同，零样本必然摔倒。这不是调参能解决的，只有两条路：
重定向重训，或换策略。

### 2.2 执行层（工程量，可解）

- SONIC 的 I/O 层直接说 Unitree DDS（`LowState_`/`LowCmd_`），天工3 是 ROS 2。
- 维度：29 ↔ 31（去掉头 2 个），**拓扑刚好一一对应**（腿12/腰3/双腕7），差在关节顺序、
  符号、零位、限位。
- 两条实现路径：
  - **桥**（不改 deploy）：起一个假 Unitree DDS 端点 + ROS 2 转换节点，把 LowCmd 映射成
    `MotorCtrl[]`、把 `RobotState` 拼成 `LowState_`。改动小但多一跳延迟（DDS↔ROS2 双栈）。
  - **改 I/O 层**（推荐）：在 deploy 里把 `lowcmd_publisher_` / `low_state_buffer_` 换成
    ROS 2 的 `ArmCtrl` / `RobotState` 收发，关节数改成可配置（29/31）。工作量集中在
    `src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp` 的接口段。

## 3. 迁移层已经写好（吊带硬试用）

用户口径：**只要迁移，吊着硬试**。所以不做重训，直接把 SONIC 当"G1"喂，全部现成件：

| 件 | 位置 | 状态 |
|---|---|---|
| 关节映射 | `docs/tiangong3_sonic_joint_map.json` | **已生成**（29 对，腿/腰/肩/肘 23 对轴向完全一致，dot=+1.00 不用反号；手臂末端 4 对是不同结构，dot=0，符号上机校） |
| 迁移桥 | `scripts/exec/tiangong3_sonic_bridge.py` | **已写好**：天工3 `/robot_state` → 伪造 G1 `LowState_` → DDS `rt/lowstate`；DDS `rt/lowcmd` → 天工3 `/arm/cmd`（按映射、带限位/限速/断流软掉） |
| 站立参考 | `docs/sonic_t3_stand_ref/stand/` | **已生成**：90 帧静止参考（joint_pos 全 0 = G1 默认站姿），SONIC 的 motion 输入直接指这里 |
| 部署端 | `gear_sonic_deploy` 不改 | 用 `--disable-crc-check` 免 CRC；DDS 话题 `rt/lowstate`/`rt/lowcmd`/`rt/secondary_imu`、29 电机、500Hz 都是现成的 |

**上机步骤（天工3 算力主机，Ubuntu 24.04 + ROS 2 Jazzy）**

```bash
ssh nvidia@192.168.41.2
source ~/xos/setup.bash
pip install unitree_sdk2py          # 桥的 DDS 侧

# ① 先只读，摸清 /robot_state 的真实结构 + 电机 name 表（不进控制）
python3 tiangong3_sonic_bridge.py --probe
#   → 按输出填 id_map.json: {"hip_pitch_l_joint": <电机id>, ...}
#   示例 SDK 里 21=右肩俯仰，注意和 URDF 序号不一样

# ② 确认腿/腰有没有独立命令话题、是否需要切"关节控制/开发者模式"
ros2 topic list | grep -Ei "cmd|state"
ros2 interface show ros2_bridge_msgs/msg/ArmCtrl
ros2 interface show ros2_bridge_msgs/msg/MotorCtrl

# ③ 桥 + SONIC 同时起（桥先起；SONIC 用 lo 走本机 DDS，桥也 lo）
python3 tiangong3_sonic_bridge.py --iface lo --id-map id_map.json --hybrid
cd <gear_sonic_deploy>            # 已编译: target/release/g1_deploy_onnx_ref
export LD_LIBRARY_PATH=<TensorRT/onnxruntime/unitree_sdk2 libs>:$LD_LIBRARY_PATH
./target/release/g1_deploy_onnx_ref lo \
    policy/low_latency/model_decoder.onnx \
    <本仓库>/docs/sonic_t3_stand_ref \
    --obs-config policy/low_latency/observation_config.yaml \
    --encoder-file policy/low_latency/model_encoder.onnx \
    --planner-file planner/target_vel/V2/planner_sonic.onnx \
    --input-type keyboard --output-type all --disable-crc-check
```
（第 2 个位置参数是运动目录，把 `reference/example` 换成静止站立参考
`docs/sonic_t3_stand_ref`；`--disable-crc-check` 让桥不必算 G1 的 CRC。）

**安全（吊着也别省）**：吊带调到脚离地 3~5cm、软垫、独立硬件急停；先看
`ros2 topic echo /arm/cmd` 的指令是否在限位内（桥已按 URDF `t3_lim` 夹取、
`--dq-max` 2.0 rad/s、`--tau-max` 20 Nm），再让 SONIC 进 CONTROL。
桥的看门狗在 LowCmd 断流 0.15s 后把 kp 逐步降到 0（软掉），不会硬顶。

**已知要现场对的**：①电机 `name` id 表（`--probe` 输出）；②天工 IMU 四元数顺序
（`--imu-xyzw` 切换）；③手臂末端 4 对关节的符号（吊带下目视）；④腿/腰能否被外部
关节命令接管（本体的平衡控制器要不要先退出）。这四条对上之前，策略一动就会摔/乱动，
所以**必须吊着**。

## 3b. 为什么成功率低（预期）

SONIC 的 29 维动作是 G1 的关节角：天工3 腿长 1.48×、质量 1.89×，同一组关节角
对应的重心高度/塌陷刚度完全不同；再加上手臂末端 4 对关节结构不对称，策略的
"上肢配重"假设也对不上。预期表现：能动、能维持几秒、然后失稳 —— 这就是
"能不能迁移"的答案。要真能用只有重定向重训（`gear_sonic/` 训练栈 + 天工3 URDF +
运动重定向，周级）。

## 4. 喷涂交付不需要 SONIC：天工3 执行通道

天工3 喷涂是**原地站立作业**（站间走位是另一件事）：腿由本体控制器保持站姿，上肢
（腰3 + 右腕7）按规划轨迹流命令即可。我们已经有 `wall_spray_motion.npz`（qpos38，30Hz）
和 `tiangong3_motion_real.csv` 一类的真机指令流，缺的只是一个 ROS 2 发送节点：

- 订阅 `/robot_state` 取关节实测（做限幅与渐变起点）；
- 50Hz 把 qpos38 的腰/右腕 10 个关节按 `ArmCtrl`（位置模式或力位混合 PD）发到 `/arm/cmd`，
  `name` 用上机查到的真实 id；腿保持不动；
- 到位保护：速度前馈限幅、关节限位夹取、断流停发（本体控制器接管）、急停走原 SDK 停止。

这条路径不依赖 SONIC，也不需要 G1 策略，是"天工3 上机"的最短路径；做完之后若仍想上
SONIC（行走/更强扰动鲁棒），再按第 3 节重训。
