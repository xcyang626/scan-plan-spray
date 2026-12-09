# -*- coding: utf-8 -*-
"""在动作前面插一段"自动回位": 从实机当前姿态 -> 站立0.99/基座水平/右臂M.

为什么: pass-through 动作的首帧就是任务首帧(通常=实测位 M), 实机若不在该位,
只能靠播放器 3~8 s 的隐藏 start_approach. 本脚本把回位段显式写进动作时间轴:
  0 ~ hold          保持实测姿态(让操作员确认)
  hold ~ hold+T     min-jerk 平滑到目标(站立高度/基座 roll-pitch-yaw/右臂)
  hold+T ~ 末尾     原任务(时间整体后移, 任务内部一帧不动)

回位段的目标默认取原动作首帧(站高0.99、腰→0、右臂M), 与原任务无缝衔接.
实机姿态在生成时从 ROS 采集(只读), 也可 --source-json 复用上次采集.

用法(主机, 需 ROS 在线):
  python3 66_prepend_pose_approach.py --action <action.json> \
      --out-dir <new_dir> [--arm-pose-json initial_pose_M.json] \
      [--duration 0(=自动)] [--hold 0.5]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ARM_IDS = [21, 22, 23, 24, 25, 26, 27]
STAND_KEYS = ("height", "roll", "pitch", "yaw")


def min_jerk(u):
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def load_action(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    steps = data.get("steps") or []
    if len(steps) < 2:
        raise SystemExit("动作步数 <2")
    rate = float(data.get("rate_hz") or 0.0)
    if rate <= 0:
        raise SystemExit("rate_hz 非法")
    return data, steps, rate


def stand_of(step):
    s = step.get("stand") or {}
    return [float(s[k]) for k in STAND_KEYS]


def capture_pose(source_json=None, samples=30):
    """返回 (raw_dict, stand4, arm7). raw 可直接写回 --source-json."""
    if source_json:
        raw = json.loads(Path(source_json).read_text(encoding="utf-8"))
        return raw, list(raw["stand"]), list(raw["right_arm"])
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from geometry_msgs.msg import TwistStamped
        from ros2_bridge_msgs.msg import ArmStatus
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"ROS 导入失败({exc}); 可用 --source-json 离线复用采集") from exc

    class Capture(Node):
        def __init__(self):
            super().__init__("prepend_pose_capture")
            self.arm = None
            self.stand = None
            self.create_subscription(ArmStatus, "/data_logger/arm_status",
                                     self.arm_cb, qos_profile_sensor_data)
            self.create_subscription(TwistStamped, "/hric/robot/stand_status",
                                     self.stand_cb, qos_profile_sensor_data)

        def arm_cb(self, msg):
            self.arm = {int(x.name): float(x.pos) for x in msg.status}

        def stand_cb(self, msg):
            self.stand = [float(msg.twist.linear.z), float(msg.twist.angular.x),
                          float(msg.twist.angular.y), float(msg.twist.angular.z)]

    rclpy.init()
    node = Capture()
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.arm is not None and node.stand is not None:
                break
        if node.arm is None or node.stand is None:
            raise SystemExit("等待 /data_logger/arm_status + /hric/robot/stand_status 超时")
        arm_acc, stand_acc, n = [0.0] * 7, [0.0] * 4, 0
        end = time.monotonic() + max(0.2, samples / 50.0)
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)
            if node.arm is None or node.stand is None:
                continue
            if not all(i in node.arm for i in ARM_IDS):
                continue
            for k, i in enumerate(ARM_IDS):
                arm_acc[k] += node.arm[i]
            for k in range(4):
                stand_acc[k] += node.stand[k]
            n += 1
        if n == 0:
            raise SystemExit("采集样本为 0")
        arm = [x / n for x in arm_acc]
        stand = [x / n for x in stand_acc]
    finally:
        node.destroy_node()
        rclpy.shutdown()
    raw = {"captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "samples": n, "stand": stand, "right_arm": arm}
    return raw, stand, arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arm-pose-json", default=None,
                    help="目标右臂(默认用原动作首帧的右臂, 即 M)")
    ap.add_argument("--source-json", default=None,
                    help="复用已采集的实机姿态(离线); 不给则现场 ROS 采集")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="回位段时长 s; 0=自动(按峰值速度约束) ")
    ap.add_argument("--max-arm-speed", type=float, default=0.15,
                    help="自动时长用的右臂峰值 rad/s")
    ap.add_argument("--max-height-speed", type=float, default=0.03,
                    help="自动时长用的站高变化率 m/s")
    ap.add_argument("--max-attitude-speed", type=float, default=0.08,
                    help="自动时长用的基座姿态变化率 rad/s")
    ap.add_argument("--hold", type=float, default=0.5,
                    help="回位前在实测姿态保持 s")
    ap.add_argument("--save-capture", default=None,
                    help="把采集到的实机姿态另存为 json")
    a = ap.parse_args()

    data, steps, rate = load_action(a.action)
    task_start = [stand_of(s) for s in steps]
    task_arm = [[float(x) for x in s["right_arm"]] for s in steps]
    if a.arm_pose_json:
        pose = json.loads(Path(a.arm_pose_json).read_text(encoding="utf-8"))
        tgt_arm = [float(x) for x in pose["joint_positions_rad"]]
    else:
        tgt_arm = task_arm[0][:]
    tgt_stand = task_start[0][:]

    raw, src_stand, src_arm = capture_pose(a.source_json)
    if a.save_capture:
        Path(a.save_capture).write_text(json.dumps(raw, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    # 启动瞬间 /data_logger 的 stand 高度偶发为 0（或未初始化）；若直接拿它当起点，
    # min-jerk 会生成 0 -> 0.85 m 的大幅蹲/站，实机看起来就是起步震荡。
    _h = float(src_stand[0])
    _bad_att = any(abs(float(src_stand[k])) > 0.5 for k in range(1, 4))
    _bad_arm = any((not math.isfinite(float(q))) or abs(float(q)) > 3.2 for q in src_arm)
    if not (0.5 <= _h <= 1.2) or _bad_att or _bad_arm:
        print(f"[66] WARN 实测姿态异常 stand={['%.3f' % v for v in src_stand]} "
              f"arm_ok={not _bad_arm} -> 回位起点改用动作首帧(目标位), 避免起步大幅蹲/站")
        src_stand = list(tgt_stand)
        if _bad_arm:
            src_arm = list(tgt_arm)
    dq_arm = max(abs(x - y) for x, y in zip(src_arm, tgt_arm))
    dh = abs(src_stand[0] - tgt_stand[0])
    da = max(abs(src_stand[k] - tgt_stand[k]) for k in range(1, 4))
    if a.duration > 0:
        T = float(a.duration)
    else:
        T = max(3.0, 1.875 * dq_arm / a.max_arm_speed,
                1.875 * dh / a.max_height_speed,
                1.875 * da / a.max_attitude_speed)
        T = min(T, 12.0)
    print(f"[66] 实测站姿 {['%.4f' % v for v in src_stand]}")
    print(f"[66] 实测右臂 {['%.4f' % v for v in src_arm]}")
    print(f"[66] 目标站姿 {['%.4f' % v for v in tgt_stand]} / 右臂 M")
    print(f"[66] 差值 dq_arm={dq_arm:.4f} rad dh={dh:.4f} m dAtt={da:.4f} rad -> T={T:.2f}s")
    if dq_arm < 1e-4 and dh < 1e-4 and da < 1e-4:
        print("[66] 已在目标位, 仅插入 hold(不生成回位段)")

    new_steps = []
    ht = max(0.0, a.hold)
    n_hold = max(0, int(round(ht * rate)))
    for _ in range(n_hold):
        new_steps.append({"phase": "pre_hold", "stand": dict(zip(STAND_KEYS, src_stand)),
                          "right_arm": src_arm[:]})
    approach_n = max(2, int(round(T * rate)) + 1) if dq_arm > 1e-4 or dh > 1e-4 or da > 1e-4 else 0
    for i in range(approach_n):
        s = min_jerk(i / (approach_n - 1)) if approach_n > 1 else 1.0
        stand = [x + s * (y - x) for x, y in zip(src_stand, tgt_stand)]
        arm = [x + s * (y - x) for x, y in zip(src_arm, tgt_arm)]
        new_steps.append({"phase": "pre_approach",
                          "stand": dict(zip(STAND_KEYS, stand)), "right_arm": arm})
    shift = (len(new_steps) - 1) / rate if new_steps else 0.0
    # 回位段最后一步已等于任务首帧, 任务首步跳过避免重复
    task_skip = 1 if new_steps else 0
    for st in steps[task_skip:]:
        cp = dict(st)
        cp["time_s"] = float(st["time_s"]) + shift
        new_steps.append(cp)
    for i, st in enumerate(new_steps):
        st["time_s"] = i / rate
        st["duration"] = 1.0 / rate

    # 指标
    qa = [[*stand_of(s), *[float(x) for x in s["right_arm"]]] for s in new_steps]
    vel = [[(b[k] - a2[k]) / (1.0 / rate) for k in range(10)] for a2, b in zip(qa, qa[1:])]
    acc = [[(b[k] - a2[k]) * rate for k in range(10)] for a2, b in zip(vel, vel[1:])]
    metrics = {"duration_s": (len(new_steps) - 1) / rate, "step_count": len(new_steps),
               "max_speed_rad_s": [max(abs(v[k]) for v in vel) for k in range(10)],
               "max_acceleration_rad_s2": [max(abs(v[k]) for v in acc) for k in range(10)]}

    out = dict(data)
    out["steps"] = new_steps
    out["metrics"] = metrics
    out["measured_initial"] = {"stand": dict(zip(STAND_KEYS, src_stand)),
                               "right_arm": src_arm}
    out["pre_approach"] = {
        "source": ("json:" + a.source_json) if a.source_json else "live_ros",
        "hold_s": ht, "duration_s": T, "rate_hz": rate,
        "from_stand": src_stand, "from_arm": src_arm,
        "to_stand": tgt_stand, "to_arm": tgt_arm,
        "task_start_time_s": (len(new_steps) - len(steps) + task_skip) / rate,
        "max_dq_arm_rad": dq_arm, "max_dheight_m": dh, "max_dattitude_rad": da,
        "min_jerk": True,
    }
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / Path(a.action).name
    out_path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n",
                        encoding="utf-8")
    print(f"[66] 新动作 {len(new_steps)} 步 / {metrics['duration_s']:.2f}s "
          f"(回位 {shift:.2f}s), 任务从 t={out['pre_approach']['task_start_time_s']:.2f}s 开始")
    print(f"[66] 峰值: 关节 {max(metrics['max_speed_rad_s']):.3f} rad/s, "
          f"加速度 {max(metrics['max_acceleration_rad_s2']):.2f} rad/s^2")
    print("[66] out", out_path.resolve())


if __name__ == "__main__":
    main()
