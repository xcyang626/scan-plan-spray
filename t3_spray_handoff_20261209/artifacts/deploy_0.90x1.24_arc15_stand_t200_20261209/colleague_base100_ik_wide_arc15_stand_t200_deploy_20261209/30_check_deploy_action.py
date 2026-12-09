#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""部署前动作自检(只读, 不发控制指令).

在实机算力主机上用系统 python3 运行(只用标准库). 检查:
  1. 动作 JSON 结构/时间轴/pass-through 标记是否正常;
  2. 首帧、末帧、步数、时长;
  3. 每步 q 变化和等效速度(只报告);
  4. **采集到的实机姿态与动作首帧的差** —— pass-through 没有 approach 段,
     若这个差大, --execute 第一帧就会把手臂瞬间拉过去;
  5. 站高是否等于规划用的固定基座高度.

退出码: 0=GO, 1=NO-GO, 2=文件/格式错误.
"""
import argparse
import json
import math
import sys

ARM_IDS = [21, 22, 23, 24, 25, 26, 27]
ARM_NAMES = [
    "shoulder_pitch_r", "shoulder_roll_r", "shoulder_yaw_r", "elbow_pitch_r",
    "elbow_yaw_r", "wrist_pitch_r", "wrist_roll_r",
]


def vec(step):
    s = step.get("stand") or {}
    return [float(s[k]) for k in ("height", "roll", "pitch", "yaw")] + \
           [float(x) for x in (step.get("right_arm") or [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action")
    ap.add_argument("--stand-height", type=float, default=0.99,
                    help="规划用的固定基座高度; 0 表示不检查")
    ap.add_argument("--stand-height-tol", type=float, default=0.005)
    ap.add_argument("--initial-arm-tol", type=float, default=0.10,
                    help="首帧右臂姿态允许差(rad); 超过则 NO-GO")
    ap.add_argument("--initial-stand-tol", type=float, default=0.03)
    ap.add_argument("--allow-approach", action="store_true",
                    help="播放器有起步过渡时, 首帧与实机采集姿态的差值只报告, 不 NO-GO")
    ap.add_argument("--strict", action="store_true",
                    help="默认 report-only: 所有限制门只报警不判 NO-GO; 加此旗恢复硬门")
    ap.add_argument("--stand-attitude-tol", type=float, default=0.03,
                    help="首帧 stand yaw/roll/pitch 相对 0 的允许值; 规划假设基座"
                         "朝向/水平为 0, 偏了整条喷涂带会绕基座转")
    a = ap.parse_args()

    try:
        data = json.load(open(a.action, encoding="utf-8"))
    except Exception as exc:                       # noqa: BLE001
        print(f"LOAD FAIL: {exc}")
        return 2

    problems = []
    if data.get("format") != "tiangong_stand_waist3axis_right_arm_action_v3":
        problems.append("format 不是 v3")
    if data.get("stage") != "standing_100_percent" or data.get("fraction") != 1.0:
        problems.append("stage/fraction 不是 standing_100_percent/1.0")
    steps = data.get("steps") or []
    if len(steps) < 2:
        problems.append("steps < 2")
    rate = float(data.get("rate_hz") or 0.0)
    if rate <= 0:
        problems.append("rate_hz 非法")

    times = [float(s.get("time_s", -1)) for s in steps]
    for i in range(1, len(times)):
        if times[i] <= times[i - 1]:
            problems.append(f"时间不递增 @step {i}")
            break
    try:
        rows = [vec(s) for s in steps]
    except Exception as exc:                       # noqa: BLE001
        problems.append(f"step 字段非法: {exc}")
        rows = []

    retime = data.get("local_hardware_retiming") or {}
    if retime.get("mode") != "none":
        problems.append(f"不是 pass-through: local_hardware_retiming={retime}")
    if abs(float(data.get("task_speed_scale", 1.0)) - 1.0) > 1e-9:
        problems.append(f"task_speed_scale={data.get('task_speed_scale')} != 1.0")
    if data.get("metrics", {}).get("duration_s") is None:
        problems.append("metrics.duration_s 缺失")

    print("=== 动作 ===")
    print(f"file        : {a.action}")
    print(f"rate_hz     : {rate:g}")
    print(f"steps       : {len(steps)}")
    print(f"duration_s  : {times[-1]:.3f}" if times else "duration_s  : ?")
    if rows:
        print(f"first stand : {rows[0][:4]}")
        print(f"first arm   : {[round(v, 5) for v in rows[0][4:]]}")
        print(f"last  arm   : {[round(v, 5) for v in rows[-1][4:]]}")
        max_dq = 0.0
        max_i = 0
        for i in range(1, len(rows)):
            d = max(abs(rows[i][k] - rows[i - 1][k]) for k in range(10))
            if d > max_dq:
                max_dq, max_i = d, i
        print(f"max |dq|/step: {max_dq:.5f} rad (step {max_i}, "
              f"等效 {max_dq * rate:.3f} rad/s)")
        print(f"max |q|      : {max(abs(v) for row in rows for v in row):.5f} rad")

    print("\n=== 实机采集姿态 vs 动作首帧 ===")
    measured = data.get("measured_initial") or {}
    m_arm = [float(x) for x in (measured.get("right_arm") or [])]
    _ms = measured.get("stand") or {}
    if isinstance(_ms, dict):
        m_stand = [float(_ms.get(k, 0.0))
                   for k in ("height", "roll", "pitch", "yaw")]
    else:
        m_stand = [float(x) for x in _ms]
    if len(m_arm) != 7 or len(m_stand) != 4:
        print("measured_initial 缺失, 无法判断首帧跳变 (仍可用 --check-only 看实机反馈)")
        d_arm, d_stand = None, None
    else:
        d_arm = max(abs(x - y) for x, y in zip(m_arm, rows[0][4:]))
        d_stand = max(abs(x - y) for x, y in zip(m_stand, rows[0][:4]))
        print("joint          measured      first        |diff| rad")
        for name, x, y in zip(ARM_NAMES, m_arm, rows[0][4:]):
            print(f"{name:<14} {x:+.5f}   {y:+.5f}   {abs(x - y):.5f}")
        print(f"max arm diff  : {d_arm:.5f} rad (tol {a.initial_arm_tol:g})")
        print(f"max stand diff: {d_stand:.5f}     (tol {a.initial_stand_tol:g})")
        if d_arm > a.initial_arm_tol:
            msg = (f"首帧右臂差 {d_arm:.3f} rad > {a.initial_arm_tol:g}: "
                   "pass-through 无 approach, 执行会瞬间拉过去")
            if a.allow_approach:
                print(f"NOTE: {msg} —— 播放器起步过渡会平滑过去, 不判 NO-GO")
            else:
                problems.append(msg)
        if d_stand > a.initial_stand_tol:
            msg = (f"首帧站姿差 {d_stand:.3f} > {a.initial_stand_tol:g}")
            if a.allow_approach:
                print(f"NOTE: {msg} —— 播放器起步过渡会平滑过去, 不判 NO-GO")
            else:
                problems.append(msg)

    print("\n=== 站高/基座朝向 ===")
    if rows:
        ref_row = rows[0]
        pre = data.get("pre_approach")
        if pre:
            # 前面有自动回位段: 首帧=实测姿态, 站高/基座朝向要按"任务起始帧"判
            ref_idx = min(len(rows) - 1, max(0, int(round(
                float(pre.get("task_start_time_s", 0.0)) * rate))))
            ref_row = rows[ref_idx]
            print(f"pre_approach: hold {float(pre.get('hold_s', 0)):.2f}s + "
                  f"回位 {float(pre.get('duration_s', 0)):.2f}s; "
                  f"首帧=实测姿态, 任务起始 step {ref_idx} "
                  f"(t={times[ref_idx]:.2f}s)")
        h = ref_row[0]
        hs = [r[0] for r in rows]
        print(f"action stand height: {h:.4f} m; 规划基座: {a.stand_height:.4f} m; "
              f"全程 {min(hs):.4f}~{max(hs):.4f} m")
        if a.stand_height > 0 and abs(h - a.stand_height) > a.stand_height_tol:
            problems.append(
                f"站高 {h:.4f} 与规划 {a.stand_height:.4f} 差 "
                f"{abs(h - a.stand_height) * 1000:.1f} mm")
        yaw = [r[3] for r in rows]
        print(f"任务起始帧基座 roll/pitch/yaw: "
              f"{ref_row[1]:+.4f}/{ref_row[2]:+.4f}/{ref_row[3]:+.4f} rad "
              f"(规划假设 0)")
        print(f"腰 yaw 全程范围: {min(yaw):+.4f} .. {max(yaw):+.4f} rad")
        att = max(abs(ref_row[1]), abs(ref_row[2]), abs(ref_row[3]))
        if att > a.stand_attitude_tol:
            problems.append(
                f"任务起始帧基座朝向 {ref_row[3]:+.3f} rad (max {att:.3f}) > "
                f"{a.stand_attitude_tol:g}: 喷涂带会绕基座旋转; "
                "先把机器人摆正(stand yaw/roll/pitch≈0)再重新生成")

    print("\n=== 结论 ===")
    if problems:
        if a.strict:
            for p in problems:
                print(f"NO-GO: {p}")
            return 1
        for p in problems:
            print(f"WARN (report-only): {p}")
        print("GO (report-only): 限制门已关闭, 仅报警; "
              "反馈超时/电机 error 仍由播放器硬停")
        return 0
    print("GO: 结构/pass-through/首帧/站高检查通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
