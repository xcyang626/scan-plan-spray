#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""喷涂机 SDK 接进轨迹执行循环的最小示例.

把「到点开喷 / 到点关喷」交给 SprayGateSDK：每个控制周期把当前轨迹时间喂给
gate.tick(t)，其余（激活、取控制权、续约、收尾全停）都在封装里。

用法 (每个新终端先 source 环境):
  source /opt/ros/jazzy/setup.bash
  source /opt/sprayer_sdk/current/bin/env.sh
  export ROS_DOMAIN_ID=0

  # 只打印命令，不动设备
  python3 integration_example.py --timeline ../examples/spray_timeline.example.json \
    --on fan_start,mixer_start,a_pump_start,b_pump_start \
    --off b_pump_stop,a_pump_stop,mixer_stop,fan_stop --dry-run

  # 实喷（本示例不动机器人，只把时间轴走一遍）
  python3 integration_example.py --timeline ... --on ... --off ...

真实集成时把下面的 while 循环换成你的轨迹执行器：每执行一帧/一步就用
该帧的轨迹时间调一次 gate.tick(t)。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import rclpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk"))
from sprayer_sdk_ctl import SprayGateSDK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", required=True,
                    help="spray_timeline.json（含 events:[{t,state}]）")
    ap.add_argument("--on", dest="on_cmds", required=True,
                    help="开喷命令，逗号分隔")
    ap.add_argument("--off", dest="off_cmds", required=True,
                    help="关喷命令，逗号分隔（建议与 --on 逆序）")
    ap.add_argument("--client-name", default="planner_integration",
                    help="控制权 owner 名称")
    ap.add_argument("--lease-s", type=float, default=60.0,
                    help="控制权租约秒数（服务端只接受 2~60）")
    ap.add_argument("--rate-hz", type=float, default=50.0,
                    help="示例循环频率（真实集成时由你的执行器决定）")
    ap.add_argument("--total-s", type=float, default=None,
                    help="示例走多久；默认取时间轴 duration_s")
    ap.add_argument("--deactivate-on-exit", action="store_true",
                    help="收尾时停用 SDK 并释放 PLC（交还原任务平台）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印 ON/OFF 命令，不发设备命令")
    a = ap.parse_args()

    tl = json.loads(Path(a.timeline).read_text(encoding="utf-8"))
    total = float(a.total_s if a.total_s is not None
                  else tl.get("duration_s", 10.0))

    rclpy.init()
    node = rclpy.create_node("sprayer_integration_example")
    gate = SprayGateSDK(
        node, tl, a.on_cmds, a.off_cmds, log=node.get_logger(),
        dry_run=a.dry_run, lease_s=a.lease_s, client_name=a.client_name,
        deactivate_on_exit=a.deactivate_on_exit)

    try:
        gate.prepare()                      # 激活 + 取控制权（dry-run 不取）
        print(f"[example] 开始走 {total:.2f}s 的时间轴，"
              f"rate={a.rate_hz:.0f}Hz, dry_run={a.dry_run}")
        dt = 1.0 / max(a.rate_hz, 1.0)
        t0 = time.monotonic()
        while True:
            t = time.monotonic() - t0
            # ↓↓↓ 真实集成：在这里执行你的轨迹帧，然后喂同一时间基准的 t
            gate.tick(t)
            if t >= total:
                break
            rclpy.spin_once(node, timeout_sec=dt)
        print("[example] 时间轴走完")
    finally:
        gate.shutdown()                     # 关喷 + stop_all（全停并撤权）
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
