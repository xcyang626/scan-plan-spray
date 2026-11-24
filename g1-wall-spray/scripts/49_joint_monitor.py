#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机器人关节实时监视 (读取 /data_logger/{arm,waist,leg}_status).

用法 (机器人 nvidia 系统):
  source /opt/ros/jazzy/setup.bash; source ~/xos/setup.bash
  python3 49_joint_monitor.py                  # 5Hz 打印一行: 时间 + 右臂7 + 腰3
  python3 49_joint_monitor.py --hz 10 --leg    # 带腿
  python3 49_joint_monitor.py --once           # 只打一帧
  python3 49_joint_monitor.py --csv /tmp/j.csv # 同时写 CSV
输出示例:
  12:34:56.789 arm=[+0.165,-0.146,-0.024,-0.381,-0.004,-0.005,+0.006] waist=[-0.003,+0.015,-0.009]
"""
import argparse
import csv
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros2_bridge_msgs.msg import ArmCtrl, ArmStatus, LegStatus, WaistStatus

ARM_IDS = [21, 22, 23, 24, 25, 26, 27]
WAIST_IDS = [31, 32, 33]


class Monitor(Node):
    def __init__(self):
        super().__init__("joint_monitor")
        self.arm = {}
        self.waist = {}
        self.leg = {}
        self.stand = None
        self.cmd_arm = {}
        self.stand_cmd = None
        self.create_subscription(ArmStatus, "/data_logger/arm_status",
                                 self._arm_cb, qos_profile_sensor_data)
        self.create_subscription(WaistStatus, "/data_logger/waist_status",
                                 self._waist_cb, qos_profile_sensor_data)
        self.create_subscription(LegStatus, "/data_logger/leg_status",
                                 self._leg_cb, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, "/hric/robot/stand_status",
                                 self._stand_cb, qos_profile_sensor_data)
        # 指令侧: 播放器发的 /arm/cmd 与 /hric/robot/stand_cmd
        self.create_subscription(ArmCtrl, "/arm/cmd", self._cmd_arm_cb, 10)
        self.create_subscription(TwistStamped, "/hric/robot/stand_cmd",
                                 self._stand_cmd_cb, 10)

    def _cmd_arm_cb(self, msg):
        self.cmd_arm = {int(x.name): float(x.pos) for x in msg.ctrl}

    def _stand_cmd_cb(self, msg):
        self.stand_cmd = [float(msg.twist.linear.z), float(msg.twist.angular.x),
                          float(msg.twist.angular.y), float(msg.twist.angular.z)]

    def _stand_cb(self, msg):
        self.stand = [float(msg.twist.linear.z), float(msg.twist.angular.x),
                      float(msg.twist.angular.y), float(msg.twist.angular.z)]

    def _arm_cb(self, msg):
        self.arm = {int(x.name): float(x.pos) for x in msg.status}

    def _waist_cb(self, msg):
        self.waist = {int(x.name): float(x.pos) for x in msg.status}

    def _leg_cb(self, msg):
        self.leg = {int(x.name): float(x.pos) for x in msg.status}

    def ready(self):
        return all(i in self.arm for i in ARM_IDS) and all(i in self.waist for i in WAIST_IDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--leg", action="store_true", help="同时打印腿关节")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    rclpy.init()
    node = Monitor()
    # 等首帧
    t0 = time.monotonic()
    while not node.ready() and time.monotonic() - t0 < 5.0:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not node.ready():
        print("[错误] 5s 内没收到 arm/waist 关节反馈")
        return 1
    w = None
    if a.csv:
        w = open(a.csv, "w", newline="", encoding="utf8")
        cw = csv.writer(w)
        cw.writerow(["t_unix", "arm21", "arm22", "arm23", "arm24", "arm25",
                     "arm26", "arm27", "waist31", "waist32", "waist33",
                     "cmd21", "cmd22", "cmd23", "cmd24", "cmd25", "cmd26", "cmd27",
                     "stand_h", "stand_roll", "stand_pitch", "stand_yaw",
                     "scmd_h", "scmd_roll", "scmd_pitch", "scmd_yaw"])
        w.flush()
    period = 1.0 / max(a.hz, 0.2)
    nxt = time.monotonic()
    try:
        while True:
            rclpy.spin_once(node, timeout_sec=min(0.02, period))
            if time.monotonic() < nxt:
                continue
            nxt = time.monotonic() + period
            now = time.time()
            ts = time.strftime("%H:%M:%S", time.localtime(now)) + f".{int(now % 1 * 1000):03d}"
            arm = [node.arm.get(i, float("nan")) for i in ARM_IDS]
            wa = [node.waist.get(i, float("nan")) for i in WAIST_IDS]
            line = (f"{ts} arm=[" + ",".join(f"{v:+.3f}" for v in arm) +
                    "] waist=[" + ",".join(f"{v:+.3f}" for v in wa) + "]")
            if a.leg:
                ids = sorted(node.leg)
                line += " leg=[" + ",".join(f"{node.leg[i]:+.2f}" for i in ids) + "]"
            if node.stand is not None:
                line += " stand=[" + ",".join(f"{v:+.3f}" for v in node.stand) + "]"
            print(line, flush=True)
            if w is not None:
                ca = [node.cmd_arm.get(i, float("nan")) for i in ARM_IDS]
                st = node.stand or [float("nan")] * 4
                sc = node.stand_cmd or [float("nan")] * 4
                cw.writerow([f"{now:.3f}"] + [f"{v:.4f}" for v in arm + wa] +
                            [f"{v:.4f}" for v in ca] +
                            [f"{v:.4f}" for v in st] + [f"{v:.4f}" for v in sc])
                w.flush()
            if a.once:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if w is not None:
            w.close()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())