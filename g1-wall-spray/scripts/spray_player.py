# -*- coding: utf-8 -*-
"""独立喷枪时间轴播放器(不依赖 ROS), 用于台架/现场联调.

与 play_stand_arm_json.py --spray-timeline 等价的时间轴执行器:
按 JSON 里的 t(动作时间轴)实时脉冲 PLC. 机器人动作由播放器负责,
本脚本只验证"时间轴 -> 开关"这一段(可先 --dry-run).

用法:
  python3 scripts/spray_player.py --timeline <plan>/spray_timeline.json --dry-run
  python3 scripts/spray_player.py --timeline ... --host 192.168.2.1 --cmd normal
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spray_modbus as sm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--host", default="192.168.2.1")
    ap.add_argument("--port", type=int, default=502)
    ap.add_argument("--unit", type=int, default=1)
    ap.add_argument("--cmd", choices=list(sm.COMMANDS), default="normal")
    ap.add_argument("--pulse-ms", type=int, default=200)
    ap.add_argument("--mode", choices=["pulse", "level"], default="pulse")
    ap.add_argument("--start-delay", type=float, default=3.0,
                    help="启动倒计时秒数(与机器人播放器同时开始)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    tl = json.load(open(a.timeline, encoding="utf8"))
    events = tl.get("events") or []
    addr, bit = sm.COMMANDS[a.cmd]
    mb = None if a.dry_run else sm.ModbusTCP(a.host, a.port, a.unit).connect()
    print(f"[spray] {len(events)} events, cmd={a.cmd} reg={addr} bit={bit} "
          f"dry={a.dry_run}; {a.start_delay:.1f}s 后开始")
    time.sleep(max(0.0, a.start_delay))
    t0 = time.monotonic()
    state = 0
    try:
        for ev in events:
            target = t0 + float(ev["t"])
            while target - time.monotonic() > 0:
                time.sleep(min(0.01, target - time.monotonic()))
            s = int(ev["state"])
            if s == state:
                continue
            state = s
            if mb is None:
                print(f"[dry] t={ev['t']:.2f}s -> {'ON' if s else 'OFF'}")
            elif a.mode == "level":
                mb.write_bit(addr, bit, bool(s))
                print(f"[spray] t={ev['t']:.2f}s -> {'ON' if s else 'OFF'} (level)")
            else:
                mb.pulse_bit(addr, bit, a.pulse_ms)
                print(f"[spray] t={ev['t']:.2f}s -> {'ON' if s else 'OFF'}")
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        if state == 1:
            try:
                if mb is None:
                    print("[dry] abort -> OFF")
                elif a.mode == "level":
                    mb.write_bit(addr, bit, False)
                    print("[spray] abort -> OFF (level)")
                else:
                    mb.pulse_bit(addr, bit, a.pulse_ms)
                    print("[spray] abort -> OFF")
            except Exception as exc:
                print("[spray] abort OFF failed:", exc)
        if mb is not None:
            mb.close()
    print("[spray] done")


if __name__ == "__main__":
    main()
