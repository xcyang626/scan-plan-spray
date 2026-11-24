#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SONIC(GR00T gear_sonic_deploy) → 天工3 迁移桥（实验用，吊带硬试）.

把 SONIC 当成一台"G1"喂，让它以为自己在控制 G1：
  天工3 /robot_state (ROS 2)  ──► 伪造成 G1 LowState_ ──► DDS rt/lowstate ──► SONIC
  SONIC ──► DDS rt/lowcmd (LowCmd_, 29 路 q/dq/kp/kd/tau) ──► 天工3 /arm/cmd (ArmCtrl)

关节映射见 docs/tiangong3_sonic_joint_map.json（腿/腰/肩/肘 23 对轴向完全一致，
手臂末端 4 对是不同关节结构，符号需上机校准）。SONIC 侧请加 --disable-crc-check，
这样本桥不必算 G1 的 CRC。

为什么这么做：SONIC 是 G1 专项 29 维策略（质量 34.8kg、髋到踝 0.477m），天工3 是
65.8kg / 0.706m —— 零样本必然站不住，**只在吊带/软垫上做"能不能动、往哪动"的验证**，
不要当成可用方案。喷涂交付的天工3 执行通道是另一条路（上肢轨迹直发 /arm/cmd）。

依赖（都在天工3 算力主机上，Ubuntu 24.04 + ROS 2 Jazzy）:
  pip install unitree_sdk2py          # 提供 hg LowState_/LowCmd_ 与 DDS Channel
  ros2 侧: ros2_bridge_msgs（机器人自带）

用法（先不要接 SONIC，先摸清接口）:
  python3 tiangong3_sonic_bridge.py --probe
      # 打印 /robot_state 的真实结构 + 每个电机的 name/pos，据此填 --id-map

  # 全链路（SONIC 已经以 --disable-crc-check 跑起来、并订阅 rt/lowstate）
  python3 tiangong3_sonic_bridge.py --iface lo --id-map id_map.json \
      --state-topic /robot_state --cmd-topic /arm/cmd --hybrid

安全默认值（吊带试跑也别关）:
  - 关节位置按 docs/tiangong3_sonic_joint_map.json 的 t3_lim 夹取；
  - 速度指令限幅 --dq-max（默认 2.0 rad/s）；
  - kp/kd 双向限幅 --kp-max/--kd-max；
  - 断流看门狗：超过 --watchdog 秒没收到 LowCmd，就把 kp 逐步降到 0（软掉），
    而不是保持最后一个目标（保持会把机器人顶住）。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAP_DEFAULT = os.path.join(BASE, "docs", "tiangong3_sonic_joint_map.json")

# DDS 话题（与 gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/robot_parameters.hpp 一致）
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_LOWCMD = "rt/lowcmd"
TOPIC_IMU_TORSO = "rt/secondary_imu"
NUM_MOTOR = 29


# ---------------------------------------------------------------- 映射
def load_map(path):
    rows = json.load(open(path, encoding="utf8"))
    if len(rows) != NUM_MOTOR:
        raise SystemExit(f"[桥] 映射表应 {NUM_MOTOR} 行, 实际 {len(rows)}: {path}")
    return rows


def load_id_map(path):
    """--id-map: {关节名(URDF): 天工电机 id}。缺省空 = 只按名字后缀猜 L/R 序号并告警。"""
    if not path:
        return {}
    d = json.load(open(path, encoding="utf8"))
    return {str(k): v for k, v in d.items()}


# ---------------------------------------------------------------- 主桥
def run(args):
    rows = load_map(args.map)
    id_map = load_id_map(args.id_map)

    # ---- ROS 2 侧（天工3）
    import rclpy
    from rclpy.node import Node
    from ros2_bridge_msgs.msg import ArmCtrl, MotorCtrl, RobotState

    # ---- DDS 侧（伪装 G1）
    from unitree_sdk2py.core.channel import (ChannelFactoryInitialize,
                                             ChannelPublisher, ChannelSubscriber)
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_, LowCmd_, LowState_

    ChannelFactoryInitialize(0, args.iface)
    pub_state = ChannelPublisher(TOPIC_LOWSTATE, LowState_)
    pub_state.Init()
    # 躯干 IMU(SONIC 另订阅 rt/secondary_imu; 没有它部分观测会被填默认值) ——
    # 天工3 只有一个 IMU, 直接复制基础 IMU 顶上
    pub_imu = ChannelPublisher(TOPIC_IMU_TORSO, IMUState_)
    pub_imu.Init()

    # 天工3 侧关节缓存: URDF 名 -> (pos, vel)
    jstate = {}
    imu = dict(quat=np.array([1.0, 0.0, 0.0, 0.0]), gyro=np.zeros(3), acc=np.zeros(3))
    last_cmd_t = [0.0]
    cmd = {"q": np.zeros(NUM_MOTOR), "dq": np.zeros(NUM_MOTOR),
           "kp": np.zeros(NUM_MOTOR), "kd": np.zeros(NUM_MOTOR),
           "tau": np.zeros(NUM_MOTOR)}
    lowcmd_seen = [False]

    class Bridge(Node):
        def __init__(self):
            super().__init__("tiangong3_sonic_bridge")
            self.create_subscription(RobotState, args.state_topic, self.on_state, 10)
            self.pub = self.create_publisher(ArmCtrl, args.cmd_topic, 10)
            self.create_timer(1.0 / args.rate, self.on_tick)

        # ---- 天工3 状态 -> 缓存
        def on_state(self, msg):
            # RobotState 的真实布局上机 --probe 看一眼；这里按"某处有 status[] 列表,
            # 每项 name/pos(/vel)"的通用形态抓取 —— 腿/腰/臂哪个子结构都收。
            for holder in vars(msg).values():
                status = getattr(holder, "status", None)
                if status is None:
                    continue
                for m in status:
                    name = str(getattr(m, "name", ""))
                    if not name:
                        continue
                    pos = float(getattr(m, "pos", 0.0))
                    vel = float(getattr(m, "vel", getattr(m, "spd", 0.0)))
                    jstate[name] = (pos, vel)
            # IMU: RobotState 里可能叫 imu / xsens / imu_state
            for key in ("imu", "imu_state", "xsens"):
                h = getattr(msg, key, None)
                if h is None:
                    continue
                # 姿态: 可能是 quota/quat 数组(4 元素), 也可能是带 w/x/y/z 的对象
                for qn in ("quaternion", "quat", "orientation"):
                    q = getattr(h, qn, None)
                    if q is None:
                        continue
                    try:
                        if hasattr(q, "w"):
                            imu["quat"] = np.array([q.w, q.x, q.y, q.z], float)
                        else:
                            imu["quat"] = np.array([float(q[i]) for i in range(4)], float)
                    except Exception:
                        pass
                    break
                for wn in ("gyroscope", "angular_velocity", "gyro"):
                    w = getattr(h, wn, None)
                    if w is None:
                        continue
                    try:
                        if hasattr(w, "x"):
                            imu["gyro"] = np.array([w.x, w.y, w.z], float)
                        else:
                            imu["gyro"] = np.array([float(w[i]) for i in range(3)], float)
                    except Exception:
                        pass
                    break
                for an in ("accelerometer", "linear_acceleration", "acc"):
                    a = getattr(h, an, None)
                    if a is None:
                        continue
                    try:
                        if hasattr(a, "x"):
                            imu["acc"] = np.array([a.x, a.y, a.z], float)
                        else:
                            imu["acc"] = np.array([float(a[i]) for i in range(3)], float)
                    except Exception:
                        pass
                    break

        # ---- 每拍: 组 G1 LowState + 组天工3 ArmCtrl
        def on_tick(self):
            now = time.time()
            # 1) LowState: 29 路按映射填
            st = LowState_()
            try:
                st.mode_machine = args.mode_machine
                st.mode_pr = 0
                for r in rows:
                    name = r["t3"]
                    pos, vel = jstate.get(name, (0.0, 0.0))
                    sign = float(r.get("sign", 1))
                    i = int(r["idx"])
                    st.motor_state[i].q = float(sign * pos)
                    st.motor_state[i].dq = float(sign * vel)
                    st.motor_state[i].motorstate = 1
                q = imu["quat"]          # [w,x,y,z]
                if args.imu_xyzw:
                    q = np.array([q[3], q[0], q[1], q[2]])   # 天工给的是 xyzw
                for k in range(4):
                    st.imu_state.quaternion[k] = float(q[k])
                for k in range(3):
                    st.imu_state.gyroscope[k] = float(imu["gyro"][k])
                    st.imu_state.accelerometer[k] = float(imu["acc"][k])
                pub_state.Write(st)
                # 2) 躯干 IMU(复制基础 IMU)
                im = IMUState_()
                for k in range(4):
                    im.quaternion[k] = float(q[k])
                for k in range(3):
                    im.gyroscope[k] = float(imu["gyro"][k])
                pub_imu.Write(im)
            except Exception as e:
                print(f"[桥] Warning 组 LowState 失败: {e}", flush=True)

            # 2) ArmCtrl: 把最新的 LowCmd 映射成天工电机命令
            if not lowcmd_seen[0]:
                return
            age = now - last_cmd_t[0]
            scale = 1.0 if age < args.watchdog else max(0.0, 1.0 - (age - args.watchdog) / 0.5)
            msg = ArmCtrl()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "sonic_bridge"
            msg.mode = 1 if args.hybrid else 0
            msg.label = 0
            for r in rows:
                i = int(r["idx"])
                name = r["t3"]
                jid = id_map.get(name)
                if jid is None:
                    continue          # 没配 id 的关节不发（宁可少发，不猜 id）
                c = MotorCtrl()
                c.name = int(jid)
                sign = float(r.get("sign", 1))
                lo, hi = (r.get("t3_lim") or [None, None])
                q = float(sign * cmd["q"][i])
                if lo is not None and hi is not None and hi > lo:
                    q = float(np.clip(q, lo, hi))
                c.pos = q
                c.spd = float(np.clip(sign * cmd["dq"][i], -args.dq_max, args.dq_max))
                if args.hybrid:
                    c.kp = float(np.clip(cmd["kp"][i], 0.0, args.kp_max)) * scale
                    c.kd = float(np.clip(cmd["kd"][i], 0.0, args.kd_max)) * scale
                    c.tor = float(np.clip(cmd["tau"][i], -args.tau_max, args.tau_max)) * scale
                else:
                    c.cur = float(args.cur)
                msg.ctrl.append(c)
            if msg.ctrl:
                self.pub.publish(msg)

    node = Bridge()

    # ---- DDS 命令订阅
    def on_lowcmd(m):
        try:
            for i in range(NUM_MOTOR):
                mc = m.motor_cmd[i]
                cmd["q"][i] = float(mc.q)
                cmd["dq"][i] = float(mc.dq)
                cmd["kp"][i] = float(mc.kp)
                cmd["kd"][i] = float(mc.kd)
                cmd["tau"][i] = float(mc.tau)
            last_cmd_t[0] = time.time()
            lowcmd_seen[0] = True
        except Exception as e:
            print(f"[桥] Warning 解析 LowCmd 失败: {e}", flush=True)

    sub = ChannelSubscriber(TOPIC_LOWCMD, LowCmd_)
    sub.Init(on_lowcmd, 10)

    print(f"[桥] 已启动: 状态 {args.state_topic} → {TOPIC_LOWSTATE}, "
          f"{TOPIC_LOWCMD} → {args.cmd_topic} (hybrid={args.hybrid}, "
          f"{args.rate} Hz, 无 id 的关节不发)")
    missing = [r["t3"] for r in rows if r["t3"] not in id_map]
    if missing:
        print(f"[桥] ⚠ 未配电机 id 的 {len(missing)} 个关节不会下发: {missing}")
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


# ---------------------------------------------------------------- 探针
def probe(args):
    """只读 /robot_state，打印真实结构 + 电机名/位置，供填 id 映射。"""
    import rclpy
    from rclpy.node import Node
    from ros2_bridge_msgs.msg import RobotState

    class Probe(Node):
        def __init__(self):
            super().__init__("tiangong3_state_probe")
            self.create_subscription(RobotState, args.state_topic, self.cb, 10)
            self._done = False

        def cb(self, msg):
            if self._done:
                return
            self._done = True
            print("=== RobotState 顶层字段 ===")
            for k, v in vars(msg).items():
                print(f"  {k}: {type(v).__name__}")
            print("=== 形似关节列表的子结构 ===")
            for k, v in vars(msg).items():
                status = getattr(v, "status", None)
                if status is None:
                    continue
                print(f"  [{k}].status 共 {len(status)} 项")
                for m in status[:40]:
                    print(f"    name={getattr(m,'name',None)!r} "
                          f"pos={getattr(m,'pos',None)} "
                          f"vel={getattr(m,'vel',getattr(m,'spd',None))}")
            print("=== IMU 候选 ===")
            for k in ("imu", "imu_state", "xsens"):
                h = getattr(msg, k, None)
                if h is not None:
                    print(f"  {k}: {type(h).__name__} fields={list(vars(h).keys())}")
            rclpy.shutdown()

    rclpy.init()
    n = Probe()
    print(f"[探针] 等待 {args.state_topic} …")
    rclpy.spin(n)
    n.destroy_node()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="只打印 /robot_state 结构")
    ap.add_argument("--iface", default="lo",
                    help="DDS 网卡; SONIC 用 lo 起(run_official_deploy.sh 就是这么起), 桥也要 lo")
    ap.add_argument("--map", default=MAP_DEFAULT, help="关节映射 json")
    ap.add_argument("--id-map", default=None,
                    help="天工电机 id 映射 json: {URDF关节名: 电机id}")
    ap.add_argument("--state-topic", default="/robot_state")
    ap.add_argument("--cmd-topic", default="/arm/cmd")
    ap.add_argument("--rate", type=float, default=200.0, help="桥输出频率 Hz")
    ap.add_argument("--hybrid", action="store_true",
                    help="用力位混合模式(mode=1, 用 SONIC 的 kp/kd/tau); 缺省位置模式")
    ap.add_argument("--kp", type=float, default=40.0, help="位置模式下不使用; 记录用")
    ap.add_argument("--kp-max", type=float, default=120.0)
    ap.add_argument("--kd-max", type=float, default=6.0)
    ap.add_argument("--dq-max", type=float, default=2.0, help="速度指令限幅 rad/s")
    ap.add_argument("--tau-max", type=float, default=20.0, help="前馈力矩限幅 Nm")
    ap.add_argument("--cur", type=float, default=5.0, help="位置模式最大电流 A")
    ap.add_argument("--watchdog", type=float, default=0.15,
                    help="LowCmd 断流多久后开始软掉(s)")
    ap.add_argument("--mode-machine", type=int, default=5,
                    help="回给 SONIC 的 G1 型号码(仅回显, 天工3 不消费)")
    ap.add_argument("--imu-xyzw", action="store_true",
                    help="天工 IMU 四元数是 xyzw 顺序时加这个(缺省 wxyz)")
    args = ap.parse_args()
    if args.probe:
        probe(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
