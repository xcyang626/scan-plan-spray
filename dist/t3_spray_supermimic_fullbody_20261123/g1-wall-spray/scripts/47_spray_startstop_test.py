# -*- coding: utf-8 -*-
"""喷涂机启停台架测试 (不依赖机器人/ROS, 只走 Modbus TCP).

工艺测试第一步: 先单独验证喷涂机的启动/停止控制, 喷涂动作后面再做.
复用 spray_modbus.py 的协议层; 本脚本加: 前后寄存器读回、运行倒计时、
中断/异常自动补停、干跑.

用法:
  python3 scripts/47_spray_startstop_test.py --read-only      # 只读状态
  python3 scripts/47_spray_startstop_test.py --dry-run        # 打印将发送的命令
  python3 scripts/47_spray_startstop_test.py                  # 启→停 5s→停 (pulse normal)
  python3 scripts/47_spray_startstop_test.py --run-s 10 --mode level
  python3 scripts/47_spray_startstop_test.py --start-only     # 只启动(手动观察后 --stop-only)
  python3 scripts/47_spray_startstop_test.py --stop-only      # 只停止

命令位(厂商 PenTu_test 自动界面瞬时按钮): normal=reg13 bit1(默认),
valve=reg9 bit2, prespray=reg13 bit0, purge=reg12 bit3.
pulse=脉冲(边沿启停, 按一次启动/再按一次停止); level=电平(位1喷/位0停).
若 pulse 模式"按 200ms 只喷 200ms", 说明 PLC 是电平语义, 改 --mode level.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spray_modbus as sm  # noqa: E402

HINT_REGS = {13: "启停命令(正常/预喷)", 9: "流体阀命令", 12: "吹扫命令",
             232: "风机频率(模拟量)", 10: "流量A(模拟量)", 20: "流量B(模拟量)"}


def read_all(mb, addrs):
    out = {}
    for a in addrs:
        try:
            out[a] = mb.read_holding(a, 1)[0]
        except Exception as exc:
            out[a] = f"读失败({exc})"
    return out


def show(tag, vals):
    print(f"[{tag}]")
    for a, v in vals.items():
        name = HINT_REGS.get(a, "")
        if isinstance(v, int):
            print(f"  reg{a:>3} = {v:#06x} ({v})  {name}")
        else:
            print(f"  reg{a:>3} = {v}  {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.2.1")
    ap.add_argument("--port", type=int, default=502)
    ap.add_argument("--unit", type=int, default=1)
    ap.add_argument("--cmd", choices=list(sm.COMMANDS), default="normal")
    ap.add_argument("--mode", choices=["pulse", "level"], default="pulse")
    ap.add_argument("--pulse-ms", type=int, default=200)
    ap.add_argument("--run-s", type=float, default=5.0,
                    help="启动后保持运行秒数, 然后自动停止")
    ap.add_argument("--read-only", action="store_true")
    ap.add_argument("--start-only", action="store_true")
    ap.add_argument("--stop-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--countdown", type=float, default=3.0,
                    help="发启动命令前的安全倒计时秒数")
    a = ap.parse_args()
    if a.start_only and a.stop_only:
        ap.error("--start-only 与 --stop-only 互斥")
    addr, bit = sm.COMMANDS[a.cmd]

    if a.dry_run:
        print(f"[dry-run] {a.host}:{a.port} unit={a.unit} cmd={a.cmd} "
              f"reg={addr} bit={bit} mode={a.mode} pulse={a.pulse_ms}ms")
        if a.read_only:
            print("[dry-run] 只读寄存器:", list(HINT_REGS))
            return 0
        if a.stop_only:
            print(f"[dry-run] STOP: {'pulse' if a.mode == 'pulse' else 'write 0'}")
            return 0
        print(f"[dry-run] START: {'pulse' if a.mode == 'pulse' else 'write 1'}")
        if not a.start_only:
            print(f"[dry-run] 保持 {a.run_s:.1f}s -> STOP")
        return 0

    try:
        mb = sm.ModbusTCP(a.host, a.port, a.unit, timeout=2.0).connect()
    except Exception as exc:
        print(f"[错误] 连不上 PLC {a.host}:{a.port}: {exc}")
        print("  检查: 喷涂机上电/PLC 服务运行/网络可达 (先 ping 192.168.2.1)")
        return 1

    started = False
    try:
        before = read_all(mb, list(HINT_REGS))
        show("启动前", before)
        if a.read_only:
            return 0

        def stop():
            if a.mode == "level":
                mb.write_bit(addr, bit, False)
            else:
                mb.pulse_bit(addr, bit, a.pulse_ms)
            print(f"[STOP] reg={addr} bit={bit} ({a.mode})")

        if a.stop_only:
            stop()
            show("停止后", read_all(mb, [addr, 232, 10, 20]))
            return 0

        print(f"\n即将启动喷涂机 (cmd={a.cmd} reg={addr} bit={bit}, "
              f"{a.mode}, 保持 {a.run_s:.1f}s)。确认现场安全、急停在手边!")
        t_end = time.monotonic() + a.countdown
        while time.monotonic() < t_end:
            print(f"  {t_end - time.monotonic():.0f}...", end="", flush=True)
            time.sleep(0.2)
        print()

        if a.mode == "level":
            mb.write_bit(addr, bit, True)
        else:
            mb.pulse_bit(addr, bit, a.pulse_ms)
        started = True
        print(f"[START] reg={addr} bit={bit} ({a.mode})")
        show("启动后", read_all(mb, [addr, 232, 10, 20]))

        if a.start_only:
            print("已启动 (--start-only)。观察完毕后手动停止:")
            print(f"  python3 {Path(__file__).name} --stop-only "
                  f"--cmd {a.cmd} --mode {a.mode}")
            started = False     # 交给用户手动停, 不自动补停
            return 0

        t_end = time.monotonic() + a.run_s
        while time.monotonic() < t_end:
            print(f"  运行中 {t_end - time.monotonic():.1f}s", end="\r",
                  flush=True)
            time.sleep(0.2)
        print()
        stop()
        started = False
        time.sleep(0.3)
        show("停止后", read_all(mb, [addr, 232, 10, 20]))
        print("[完成] 启→停 测试结束。若启动后机器未运行: 检查喷涂机自动模式/"
              "风机泵参数; 若停止后仍喷: 立即按现场急停并改 --mode level 重试")
        return 0
    except KeyboardInterrupt:
        print("\n[中断]")
        return 130
    finally:
        if started:
            try:
                if a.mode == "level":
                    mb.write_bit(addr, bit, False)
                else:
                    mb.pulse_bit(addr, bit, a.pulse_ms)
                print("[安全] 异常/中断自动补停已发送")
            except Exception as exc:
                print(f"[危险] 自动补停失败: {exc} —— 立即按现场急停!")
        mb.close()


if __name__ == "__main__":
    sys.exit(main())