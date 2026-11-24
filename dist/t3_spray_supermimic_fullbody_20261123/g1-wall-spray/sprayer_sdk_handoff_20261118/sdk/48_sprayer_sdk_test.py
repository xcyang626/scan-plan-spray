#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""喷涂机 SDK 单独控制测试 (在机器人 nvidia 主机上跑, 不依赖机器人动作).

用法 (每个新终端先 source 环境):
  source /opt/ros/jazzy/setup.bash
  source /opt/sprayer_sdk/current/bin/env.sh
  export ROS_DOMAIN_ID=0        # 换成部署实际域

  python3 48_sprayer_sdk_test.py --status          # 只读: 生命周期 + 遥测
  python3 48_sprayer_sdk_test.py --prepare         # 未激活则配置+激活 (不启动设备)
  python3 48_sprayer_sdk_test.py --group fan --run-s 2        # 启动→2s→停止
  python3 48_sprayer_sdk_test.py --group a_pump --run-s 2
  python3 48_sprayer_sdk_test.py --group b_pump --run-s 2
  python3 48_sprayer_sdk_test.py --group spray_all --run-s 5 # 风机+双泵一起
  python3 48_sprayer_sdk_test.py --on normal_spray_on --off normal_spray_off --run-s 5
  python3 48_sprayer_sdk_test.py --group a_pump --run-s 2 --dry-run
  python3 48_sprayer_sdk_test.py --watch 10        # 连读 10s 遥测

安全: 除 --status/--prepare/--dry-run 外都会操作真实设备; 启动后中断/异常
自动补发停止命令, 结束时执行 9.1 stop_all(全停+撤销控制权)。收尾约定:
  - 完整结束/交还原任务平台: 默认已 stop_all; 再加 --deactivate 执行 9.2
    (change_state 4 + 核对 connected=false / commanded_outputs 为空);
  - 只交下一位 SDK 成员: --handover (不发 stop_all, 只 release)。
文档未给出"喷涂模式"组合命令名, --group spray 会先试探 spray_start/spray_stop,
被拒则提示改用具体组或 --on/--off。
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rclpy  # noqa: E402
from sprayer_sdk_ctl import SprayerSDK  # noqa: E402

GROUPS = {
    "fan": ("fan_start", "fan_stop"),
    "mixer": ("mixer_start", "mixer_stop"),
    "a_pump": ("a_pump_start", "a_pump_stop"),
    "b_pump": ("b_pump_start", "b_pump_stop"),
    "a_valve": ("a_lower_start", "a_lower_stop"),
    "b_valve": ("b_lower_start", "b_lower_stop"),
    # 完整教程第7节: 正常喷涂模式 / 预喷涂 / 全局流体阀 / 吹扫
    "spray": ("normal_spray_on", "normal_spray_off"),
    # 整机联动: 风机 + A/B 泵阀 同时启停 (混合/双组份时加 mixer_start/mixer_stop)
    "spray_all": ("fan_start,mixer_start,a_pump_start,b_pump_start",
                  "b_pump_stop,a_pump_stop,mixer_stop,fan_stop"),
    "prespray": ("pre_spray_on", "pre_spray_off"),
    "fluid_valve": ("fluid_valve_on", "fluid_valve_off"),
    "purge": ("purge_start", "purge_stop"),
}
STATE_KEYS = ("valid", "lifecycle_state", "current_pressure", "current_frequency",
              "a_current_flow", "a_current_opening", "b_current_flow",
              "b_current_opening", "tension_pressure_n", "displacement_cm",
              "enabled_modules", "commanded_outputs", "fault", "owner")


def brief_state(snap):
    if not isinstance(snap, dict):
        return snap
    return {k: snap[k] for k in STATE_KEYS if k in snap}


def show_status(sdk, log):
    st = sdk.status()
    log(f"[status] {st}")
    gs = sdk.get_status()
    if gs is not None:
        log(f"[get_status] success={gs['success']} message={gs['message'][:200]}")
    sn = sdk.state()
    log(f"[state] {brief_state(sn) if sn else '无消息 (话题未发布/域不对?)'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="只读状态")
    ap.add_argument("--prepare", action="store_true", help="仅配置+激活")
    ap.add_argument("--group", choices=list(GROUPS), default=None,
                    help="启停命令组 (真实设备)")
    ap.add_argument("--on", default=None, help="自定义启动命令 (逗号分隔)")
    ap.add_argument("--off", default=None, help="自定义停止命令 (逗号分隔)")
    ap.add_argument("--run-s", type=float, default=2.0, help="启动后保持秒数")
    ap.add_argument("--watch", type=float, default=0.0, help="连读遥测秒数")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="先设工艺参数 (可多次), 如 --set fan_manual_frequency=30")
    ap.add_argument("--lease-s", type=float, default=60.0,
                    help="控制权租约秒数 (服务端限制 2~60)")
    ap.add_argument("--client-name", default="zcode_sprayer_test")
    ap.add_argument("--stop-all", action="store_true",
                    help="只执行 9.1 全停 (stop_all, 撤销控制权)")
    ap.add_argument("--deactivate", action="store_true",
                    help="执行 9.2 停用并释放 PLC (change_state 4 + 核对)")
    ap.add_argument("--handover", action="store_true",
                    help="收尾走 9.4: 只 release, 不发 stop_all")
    ap.add_argument("--restart-sdk", action="store_true",
                    help="SDK 无响应时重启 sprayer-sdk.service (需 sudo)")
    ap.add_argument("--dry-run", action="store_true", help="只打印将发送的命令")
    a = ap.parse_args()
    if not (a.status or a.prepare or a.group or a.on or a.watch
            or a.restart_sdk or a.stop_all or a.deactivate):
        ap.error("至少给一个动作: --status / --prepare / --group / --on / "
                 "--watch / --stop-all / --deactivate")

    rclpy.init()
    node = rclpy.create_node("sprayer_sdk_test")
    log = lambda s: print(s, flush=True)  # noqa: E731
    try:
        if a.restart_sdk:
            import subprocess
            log("[sdk] 3s 后重启 sprayer-sdk.service (Ctrl-C 取消)...")
            time.sleep(3)
            r = subprocess.run(["sudo", "systemctl", "restart",
                                "sprayer-sdk.service"])
            log(f"[sdk] systemctl restart 返回 {r.returncode}")
            time.sleep(3)
        sdk = SprayerSDK(node, log)
        if a.status:
            show_status(sdk, log)
        if a.watch > 0:
            t_end = time.monotonic() + a.watch
            while time.monotonic() < t_end:
                sn = sdk.state(timeout=1.0)
                log(f"[watch] {brief_state(sn) if sn else '无消息'}")
                time.sleep(0.5)
        if a.prepare:
            ok, snap = sdk.ensure_active()
            log(f"[prepare] {'SDK 已激活/PLC 已连接' if ok else '激活失败'}: "
                f"{sdk._lifecycle(snap)}")
            if not ok:
                return 1
        if a.stop_all:
            ok, msg = sdk.stop_all()
            log(f"[stop_all] {'OK' if ok else 'FAIL'}: {msg}")
            sn = sdk.state()
            log(f"[state] {brief_state(sn) if sn else '无消息'}")
            return 0 if ok else 1
        if a.deactivate:
            ok, info = sdk.deactivate()
            log(f"[deactivate] {'OK: inactive / active=false / connected=false / '
                'commanded_outputs 空' if ok else 'FAIL'}: {info}")
            return 0 if ok else 1
        if a.set and not (a.group or a.on):
            ok, snap = sdk.ensure_active()
            if not ok:
                log(f"[错误] SDK 未激活: {snap}")
                return 1
            tok = sdk.acquire(a.client_name, a.lease_s)
            if not tok:
                return 1
            try:
                for kv in a.set:
                    if "=" not in kv:
                        log(f"[set] 跳过非法参数 {kv}")
                        continue
                    name, val = kv.split("=", 1)
                    ok, msg = sdk.setpoint(tok, name.strip(), float(val))
                    log(f"[set] {name.strip()}={val.strip()}: {'OK' if ok else 'FAIL ' + msg}")
            finally:
                sdk.release(tok)
            return 0
        if a.group or a.on:
            on_cmds = ([c.strip() for c in a.on.split(",") if c.strip()]
                       if a.on else list(GROUPS[a.group][0].split(",")))
            off_cmds = ([c.strip() for c in a.off.split(",") if c.strip()]
                        if a.off else list(GROUPS[a.group][1].split(",")))
            ok, snap = sdk.ensure_active()
            if not ok:
                log(f"[错误] SDK 未激活/PLC 未连接: {snap if snap else '无状态'}")
                return 1
            if a.dry_run:
                log(f"[dry-run] 将发送: ON {on_cmds} -> 保持 {a.run_s:.1f}s -> "
                    f"OFF {off_cmds}")
                return 0
            tok = sdk.acquire(a.client_name, a.lease_s)
            if not tok:
                return 1
            started = False
            try:
                for kv in a.set:
                    if "=" not in kv:
                        continue
                    name, val = kv.split("=", 1)
                    ok, msg = sdk.setpoint(tok, name.strip(), float(val))
                    log(f"[set] {name.strip()}={val.strip()}: {'OK' if ok else 'FAIL ' + msg}")
                for c in on_cmds:
                    ok, msg = sdk.command(tok, c)
                    log(f"[ON ] {c}: {'OK' if ok else 'FAIL ' + msg}")
                    if not ok:
                        raise RuntimeError(f"启动命令 {c} 失败: {msg}")
                started = True
                sn = sdk.state()
                log(f"[state] {brief_state(sn) if sn else '无消息'}")
                t_end = time.monotonic() + a.run_s
                nxt_tel = 0.0
                while time.monotonic() < t_end:
                    now = time.monotonic()
                    if now >= nxt_tel:
                        nxt_tel = now + 1.0
                        sn = sdk.state(timeout=0.6)
                        if sn:
                            keys = ("current_frequency", "current_pressure",
                                    "a_current_flow", "a_current_opening",
                                    "b_current_flow", "b_current_opening",
                                    "tension_pressure_n")
                            tel = " ".join(f"{k.replace('current_','')}="
                                           f"{sn.get(k)}" for k in keys if k in sn)
                            log(f"  遥测 {tel} outs={sn.get('commanded_outputs')}")
                    log(f"  运行中 {t_end - time.monotonic():.1f}s")
                    time.sleep(0.5)
                sn = sdk.state()
                log(f"[state] {brief_state(sn) if sn else '无消息'}")
            except KeyboardInterrupt:
                log("[中断]")
            finally:
                if started:
                    for c in off_cmds:
                        ok, msg = sdk.command(tok, c)
                        log(f"[OFF] {c}: {'OK' if ok else 'FAIL ' + msg}")
                if a.handover:
                    # 9.4: 只交下一位 SDK 成员, 不停用; release 本会话 token
                    sdk.release(tok)
                    log("[handover] 已 release, SDK 保持 active")
                else:
                    # 9.1: 全停并撤销控制权 (之后不再 release)
                    ok, msg = sdk.stop_all()
                    log(f"[stop_all] {'OK' if ok else 'FAIL'}: {msg}")
                if a.deactivate:
                    ok, info = sdk.deactivate()
                    log(f"[deactivate] {'OK' if ok else 'FAIL'}: {info}")
            return 0
        return 0
    except RuntimeError as exc:
        log(f"[错误] {exc}")
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())