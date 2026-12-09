# -*- coding: utf-8 -*-
"""喷涂机 Modbus TCP 客户端 (无第三方依赖).

PLC: 192.168.2.1:502, 从站 1. 地址用协议偏移地址(与 C# 源码
WriteSingleRegister/ReadHoldingRegisters 的 addr 一致, 即 4xxxx 的 xxxx-40001).

启停命令来自厂商 PenTu_test 的"自动界面-操作栏"(瞬时按钮: 按下置位/松开复位):
  预喷涂启停        reg 13 bit 0
  正常喷涂模式启停  reg 13 bit 1   <- 默认用这个
  流体阀启停        reg  9 bit 2
  吹扫启停          reg 12 bit 3
"""
import argparse
import socket
import struct
import sys
import time


class ModbusTCP:
    def __init__(self, host="192.168.2.1", port=502, unit=1, timeout=1.0):
        self.host, self.port, self.unit = host, port, unit
        self.timeout = timeout
        self.sock = None
        self.tid = 0

    def connect(self):
        self.sock = socket.create_connection((self.host, self.port),
                                             timeout=self.timeout)
        self.sock.settimeout(self.timeout)
        return self

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def _xfer(self, pdu):
        self.tid = (self.tid + 1) & 0xFFFF
        frame = struct.pack(">HHHB", self.tid, 0, len(pdu) + 1, self.unit) + pdu
        self.sock.sendall(frame)
        hdr = self._recv_exact(7)
        tid, proto, length, unit = struct.unpack(">HHHB", hdr)
        if tid != self.tid or proto != 0:
            raise RuntimeError(f"bad MBAP tid={tid} proto={proto}")
        body = self._recv_exact(length - 1)
        if body and body[0] & 0x80:
            raise RuntimeError(f"modbus exception fc={body[0]:#x} code={body[1]}")
        return body

    def _recv_exact(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise RuntimeError("modbus connection closed")
            buf += chunk
        return buf

    def read_holding(self, addr, count=1):
        body = self._xfer(struct.pack(">BHH", 0x03, addr, count))
        nbytes = body[1]
        vals = struct.unpack(">" + "H" * (nbytes // 2), body[2:2 + nbytes])
        return list(vals[:count])

    def write_register(self, addr, value):
        self._xfer(struct.pack(">BHH", 0x06, addr, value & 0xFFFF))

    def write_bit(self, addr, bit, value):
        reg = self.read_holding(addr, 1)[0]
        if value:
            reg |= (1 << bit)
        else:
            reg &= ~(1 << bit)
        self.write_register(addr, reg)
        return reg

    def pulse_bit(self, addr, bit, ms=200):
        self.write_bit(addr, bit, True)
        time.sleep(max(0.02, ms / 1000.0))
        self.write_bit(addr, bit, False)


COMMANDS = {
    "normal": (13, 1),      # 正常喷涂模式启停
    "valve": (9, 2),        # 流体阀启停
    "prespray": (13, 0),    # 预喷涂启停
    "purge": (12, 3),       # 吹扫启停
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.2.1")
    ap.add_argument("--port", type=int, default=502)
    ap.add_argument("--unit", type=int, default=1)
    ap.add_argument("--read", type=int, default=None, help="读保持寄存器地址")
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--write", type=int, nargs=2, default=None,
                    metavar=("ADDR", "VALUE"))
    ap.add_argument("--pulse", choices=list(COMMANDS), default=None,
                    help="脉冲一个启停命令")
    ap.add_argument("--pulse-addr-bit", type=int, nargs=2, default=None,
                    metavar=("ADDR", "BIT"))
    ap.add_argument("--hold", type=int, choices=[0, 1], default=None,
                    help="电平模式: 直接把命令位写成 0/1 (不脉冲)")
    ap.add_argument("--ms", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(f"[dry-run] {a.host}:{a.port} unit={a.unit} read={a.read} "
              f"write={a.write} pulse={a.pulse or a.pulse_addr_bit} ms={a.ms}")
        return 0
    m = ModbusTCP(a.host, a.port, a.unit).connect()
    try:
        if a.read is not None:
            print(m.read_holding(a.read, a.count))
        if a.write is not None:
            m.write_register(a.write[0], int(a.write[1], 0))
            print("write ok", a.write)
        if a.pulse is not None or a.pulse_addr_bit is not None:
            addr, bit = (COMMANDS[a.pulse] if a.pulse
                         else tuple(a.pulse_addr_bit))
            before = m.read_holding(addr, 1)[0]
            if a.hold is None:
                m.pulse_bit(addr, bit, a.ms)
            else:
                m.write_bit(addr, bit, bool(a.hold))
            after = m.read_holding(addr, 1)[0]
            print(f"pulse/hold ok reg={addr} bit={bit} before={before:#06x} "
                  f"after={after:#06x}")
    finally:
        m.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
