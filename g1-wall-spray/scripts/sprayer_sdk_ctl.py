# -*- coding: utf-8 -*-
"""喷涂机 SDK (ROS 2 服务) 控制封装 —— 供 48 测试脚本与播放器 SDK 后端共用.

同事集成接口 (pentu_sdk.md):
  环境: source /opt/ros/jazzy/setup.bash; source /opt/sprayer_sdk/current/bin/env.sh
        export ROS_DOMAIN_ID=0   # 换成部署实际域
  服务: /sprayer_sdk/change_state  lifecycle_msgs/srv/ChangeState (1=配置 3=激活 4=停用)
        /sprayer_sdk/control       sprayer_interfaces/srv/Control (acquire/renew/release)
        /sprayer_sdk/command       sprayer_interfaces/srv/Command (fan_start/stop, ...)
        /sprayer_sdk/setpoint      sprayer_interfaces/srv/Setpoint (工艺参数)
        /sprayer_sdk/stop_all      std_srvs/srv/Trigger (全停并撤销控制权)
        /sprayer_sdk/get_status    std_srvs/srv/Trigger
  话题: /sprayer_sdk/state (遥测), /sprayer_sdk/status (生命周期/owner)

结束流程 (pentu_sdk 第 9 节):
  - 9.1 stop_all: 全停确认, **已撤销当前控制权 → 之后不要再 release**;
  - 9.2 deactivate: change_state(4) + 核对 inactive/active=false/connected=false/
    commanded_outputs 为空, 才可交接给原任务平台;
  - 9.4 只交下一位 SDK 成员: 不发 stop_all, 只 release(本轮已停的输出)。

设计: 不硬编码消息类型 —— 从 ROS 图里查 /sprayer_sdk/state|status 的实际类型,
rosidl 动态加载, 换成任何字段结构都不崩.
"""
import json
import re
import time

import rclpy


class _LogAdapter:
    """兼容两种日志: 可调用(print/lambda) 或 rclpy Logger 对象."""

    def __init__(self, log):
        self._log = log

    def __call__(self, s):
        if callable(self._log):
            self._log(s)
        else:
            self._log.info(str(s))

    def info(self, s):
        self.__call__(s)

    def warn(self, s):
        if hasattr(self._log, "warn"):
            self._log.warn(str(s))
        else:
            self.__call__(s)

    def error(self, s):
        if hasattr(self._log, "error"):
            self._log.error(str(s))
        else:
            self.__call__(s)


def _dyn_msg_type(node, topic):
    """从 ROS 图查话题类型并动态加载; 查不到返回 None."""
    try:
        for name, types in node.get_topic_names_and_types():
            if name == topic and types:
                from rosidl_runtime_py.utilities import get_message
                return get_message(types[0])
    except Exception:
        pass
    return None


def _msg_dict(msg):
    try:
        from rosidl_runtime_py.convert import message_to_ordereddict
        return message_to_ordereddict(msg)
    except Exception:
        return str(msg)


class SprayerSDK:
    """喷涂机 SDK 会话: 状态探测 / 激活 / token / 命令 / 遥测."""

    CMD = "sprayer_interfaces/srv/Command"
    CTL = "sprayer_interfaces/srv/Control"
    SET = "sprayer_interfaces/srv/Setpoint"

    def __init__(self, node, log=print):
        self.node = node
        self.log = _LogAdapter(log)
        try:
            from sprayer_interfaces.srv import Command, Control, Setpoint
            from lifecycle_msgs.srv import ChangeState
            from std_srvs.srv import Trigger
        except Exception as exc:
            raise RuntimeError(
                "导入 sprayer_interfaces 失败 —— 先加载 SDK 环境:\n"
                "  source /opt/ros/jazzy/setup.bash\n"
                "  source /opt/sprayer_sdk/current/bin/env.sh\n"
                "  export ROS_DOMAIN_ID=0\n"
                f"原始错误: {exc}")
        self._Command, self._Control, self._Setpoint = Command, Control, Setpoint
        self.cli_state = node.create_client(ChangeState, "/sprayer_sdk/change_state")
        from lifecycle_msgs.srv import GetState
        self.cli_get_state = node.create_client(GetState, "/sprayer_sdk/get_state")
        self.cli_ctl = node.create_client(Control, "/sprayer_sdk/control")
        self.cli_cmd = node.create_client(Command, "/sprayer_sdk/command")
        self.cli_set = node.create_client(Setpoint, "/sprayer_sdk/setpoint")
        self.cli_get = node.create_client(Trigger, "/sprayer_sdk/get_status")
        self.cli_stop = node.create_client(Trigger, "/sprayer_sdk/stop_all")

    # ---------- 基础 ----------
    def _call(self, cli, req, timeout=2.0):
        if not cli.service_is_ready():
            if not cli.wait_for_service(timeout_sec=min(timeout, 4.0)):
                return None
        fut = cli.call_async(req)
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < timeout:
            rclpy.spin_once(self.node, timeout_sec=0.02)
        return fut.result() if fut.done() else None

    def _grab(self, topic, timeout=3.0):
        """订阅一次拿最新一帧 (动态类型)."""
        typ = _dyn_msg_type(self.node, topic)
        if typ is None:
            return None
        box = {}
        sub = self.node.create_subscription(typ, topic,
                                            lambda m: box.setdefault("m", m), 10)
        t0 = time.monotonic()
        try:
            while "m" not in box and time.monotonic() - t0 < timeout:
                rclpy.spin_once(self.node, timeout_sec=0.05)
        finally:
            self.node.destroy_subscription(sub)
        return _msg_dict(box["m"]) if "m" in box else None

    def status(self, timeout=3.0):
        return self._grab("/sprayer_sdk/status", timeout)

    def state(self, timeout=3.0):
        return self._grab("/sprayer_sdk/state", timeout)

    @staticmethod
    def _unwrap(snap):
        """status 话题是 {data: "<json>"}: 拆包成 dict."""
        if isinstance(snap, dict) and isinstance(snap.get("data"), str):
            try:
                inner = json.loads(snap["data"])
                if isinstance(inner, dict):
                    return inner
            except Exception:
                pass
        return snap if isinstance(snap, dict) else {}

    @staticmethod
    def _lifecycle(snap):
        """从 status 快照里提取生命周期关键字段 (字段名兼容多种写法)."""
        snap = SprayerSDK._unwrap(snap)
        if not isinstance(snap, dict):
            return {}
        out = {}
        for k in ("lifecycle_state", "state", "active", "connected", "fault",
                  "owner", "valid"):
            if k in snap:
                out[k] = snap[k]
        return out

    # ---------- 生命周期 ----------
    def get_state(self, timeout=5.0):
        """直接问生命周期服务 (status 话题在 configure 前不存在)."""
        from lifecycle_msgs.srv import GetState
        res = self._call(self.cli_get_state, GetState.Request(), timeout)
        if res is None:
            return None
        st = getattr(res, "current_state", None)
        if st is None:
            return None
        return {"id": int(getattr(st, "id", -1)),
                "label": str(getattr(st, "label", ""))}

    def transition(self, tid, timeout=10.0):
        from lifecycle_msgs.srv import ChangeState
        req = ChangeState.Request()
        req.transition.id = int(tid)
        res = self._call(self.cli_state, req, timeout)
        return bool(res is not None and getattr(res, "success", False))

    def ensure_active(self, timeout=20.0):
        """按 get_state 的真实状态只发合法转换 (非法转换会让 SDK 节点崩溃!).

        unconfigured -> configure(1) -> activate(3); inactive -> activate(3);
        active -> 不动. 返回 (ok, 状态信息).
        """
        st = None
        for _ in range(4):
            st = self.get_state(timeout=3.0)
            if st is not None:
                break
            time.sleep(0.5)
        if st is None:
            return False, {"error": "get_state 服务无响应 (服务发现超时)"}
        label = st["label"].lower()
        self.log(f"[sdk] lifecycle: {st['label']} (id={st['id']})")
        if label == "active":
            snap = self.status(1.0)
            info = self._lifecycle(snap)
            ok = bool(info.get("active", True)) and not bool(info.get("fault"))
            return ok, info or st
        if label == "unconfigured":
            if not self.transition(1):
                return False, {"error": "configure(1) 失败", **st}
            st = self.get_state() or st
            label = st["label"].lower()
        if label == "inactive":
            if not self.transition(3):
                return False, {"error": "activate(3) 失败", **st}
            st = self.get_state() or st
            label = st["label"].lower()
        snap = self.status(1.5)
        info = self._lifecycle(snap)
        connected = info.get("connected")
        ok = label == "active" and connected is not False
        self.log(f"[sdk] 激活后: state={label} connected={connected} "
                 f"fault={info.get('fault')}")
        return ok, info or st

    # ---------- 控制权 ----------
    def acquire(self, client_name="zcode_line_test", lease_s=60.0):
        from sprayer_interfaces.srv import Control
        req = Control.Request()
        req.operation = "acquire"
        req.client_name = client_name
        # 服务端限制 2~60s; 默认 60 + 15s 续约
        req.lease_seconds = float(max(2.0, min(60.0, lease_s)))
        res = self._call(self.cli_ctl, req, timeout=5.0)
        if res is None:
            return None
        ok = bool(getattr(res, "success", False))
        token = str(getattr(res, "token", "") or "")
        msg = str(getattr(res, "message", "") or "")
        if not token:
            m = re.search(r"token='([A-Za-z0-9_-]+)'", msg)
            token = m.group(1) if m else ""
        if ok and token:
            return token
        self.log(f"[sdk] 申请控制权失败: success={ok} msg={msg}")
        return None

    def renew_async(self, token):
        from sprayer_interfaces.srv import Control
        req = Control.Request()
        req.operation = "renew"
        req.token = token
        if not self.cli_ctl.service_is_ready():
            return None
        return self.cli_ctl.call_async(req)

    def release(self, token):
        from sprayer_interfaces.srv import Control
        req = Control.Request()
        req.operation = "release"
        req.token = token
        res = self._call(self.cli_ctl, req, timeout=3.0)
        return bool(res is not None and getattr(res, "success", False))

    # ---------- 命令 / 参数 ----------
    def command(self, token, name, timeout=2.0):
        from sprayer_interfaces.srv import Command
        req = Command.Request()
        req.token = token
        req.command = str(name)
        res = self._call(self.cli_cmd, req, timeout)
        if res is None:
            return False, "服务无响应"
        return bool(getattr(res, "success", False)), str(getattr(res, "message", "") or "")

    def setpoint(self, token, name, value, timeout=2.0):
        from sprayer_interfaces.srv import Setpoint
        req = Setpoint.Request()
        req.token = token
        req.name = str(name)
        req.value = float(value)
        res = self._call(self.cli_set, req, timeout)
        if res is None:
            return False, "服务无响应"
        return bool(getattr(res, "success", False)), str(getattr(res, "message", "") or "")

    def get_status(self):
        from std_srvs.srv import Trigger
        res = self._call(self.cli_get, Trigger.Request(), timeout=3.0)
        if res is None:
            return None
        return {"success": bool(res.success), "message": str(res.message)}

    def stop_all(self, timeout=8.0):
        """9.1 全停: 停止所有输出并撤销控制权 (之后不要再 release)."""
        from std_srvs.srv import Trigger
        res = self._call(self.cli_stop, Trigger.Request(), timeout)
        if res is None:
            return False, "服务无响应"
        return bool(getattr(res, "success", False)), str(getattr(res, "message", "") or "")

    def deactivate(self, timeout=12.0):
        """9.2 停用并释放 PLC; 返回 (ok, 核对信息)."""
        ok_tr = self.transition(4, timeout)
        snap = self.status() or {}
        info = self._lifecycle(snap)
        outs = snap.get("commanded_outputs") if isinstance(snap, dict) else None
        phase = str(info.get("lifecycle_state", info.get("state", ""))).lower()
        ok = (ok_tr
              and phase in ("inactive", "unconfigured")
              and not info.get("active")
              and not info.get("connected")
              and not outs)
        return ok, {"transition": ok_tr, "status": info,
                    "commanded_outputs": outs}

    def close(self):
        pass


class SprayGateSDK:
    """播放器用: 按动作时间轴开/关喷涂机 (SDK 服务后端).

    与 Modbus SprayGate 同接口: prepare() / tick(t) / force_off() / shutdown().
    ON 时依次发送 on_cmds, OFF 时发送 off_cmds; token 有效期租约内每 15s 异步续约.
    """

    def __init__(self, node, timeline, on_cmds, off_cmds, log,
                 dry_run=False, lease_s=60.0, client_name="zcode_line_test",
                 deactivate_on_exit=False):
        self.log = _LogAdapter(log)
        self.dry = dry_run
        self.events = sorted(list(timeline.get("events") or []),
                             key=lambda e: float(e["t"]))
        self.idx = 0
        self.state = 0
        self.on_cmds = [c.strip() for c in str(on_cmds).split(",") if c.strip()]
        self.off_cmds = [c.strip() for c in str(off_cmds).split(",") if c.strip()]
        if not self.on_cmds or not self.off_cmds:
            raise ValueError("SDK 后端必须给 --spray-on-cmds / --spray-off-cmds")
        self.lease_s = lease_s
        self.client_name = client_name
        self.deactivate_on_exit = deactivate_on_exit
        self.sdk = SprayerSDK(node, log)
        self.token = None
        self._last_renew = time.monotonic()
        self._renew_fut = None

    def prepare(self):
        if self.dry:
            # dry-run 不连 PLC、不激活、不申请控制权, 只按时间轴打印开关事件.
            # (2026-11-25: 喷涂机未上电/未连网时 dry-run 也必须能空跑)
            self.log.info("[spray-sdk-dry] dry-run: 跳过激活/控制权/PLC 连接, 只打印开关事件")
            return
        ok, snap = self.sdk.ensure_active()
        if not ok:
            raise RuntimeError(f"SDK 未激活/PLC 未连接: {snap}")
        tok = self.sdk.acquire(self.client_name, self.lease_s)
        if not tok:
            raise RuntimeError("申请喷涂机控制权失败 (owner 被占用?)")
        self.token = tok
        self.log.info(f"[spray-sdk] 已取得控制权 (lease {self.lease_s:.0f}s, "
                      f"ROS_DOMAIN_ID={__import__('os').environ.get('ROS_DOMAIN_ID', '未设置')})")

    def _send(self, cmds, t):
        tag = "ON" if self.state == 1 else "OFF"
        if self.dry:
            self.log.info(f"[spray-sdk-dry] t={t:.2f}s -> {tag} {cmds}")
            return True
        ok_all = True
        for c in cmds:
            ok, msg = self.sdk.command(self.token, c)
            self.log.info(f"[spray-sdk] t={t:.2f}s -> {tag} {c}: "
                          f"{'OK' if ok else 'FAIL ' + msg}")
            ok_all = ok_all and ok
        return ok_all

    def _maybe_renew(self):
        now = time.monotonic()
        if self.dry or self.token is None:
            return
        if self._renew_fut is not None and self._renew_fut.done():
            try:
                res = self._renew_fut.result()
                if res is not None and not getattr(res, "success", True):
                    self.log.warn("[spray-sdk] 续约被拒, 继续用当前租约")
            except Exception:
                pass
            self._renew_fut = None
        if now - self._last_renew >= 15.0:
            self._last_renew = now
            self._renew_fut = self.sdk.renew_async(self.token)

    def tick(self, t):
        while self.idx < len(self.events) and float(self.events[self.idx]["t"]) <= t + 1e-9:
            ev = self.events[self.idx]
            self.idx += 1
            s = int(ev["state"])
            if s == self.state:
                continue
            self.state = s
            ok = self._send(self.on_cmds if s == 1 else self.off_cmds, t)
            if not ok and s == 1:
                raise RuntimeError("开喷命令失败, 中止动作")
        self._maybe_renew()

    def force_off(self):
        self.state = 0
        try:
            self._send(self.off_cmds, "force-off")
        except Exception as exc:
            self.log.error(f"[spray-sdk] force-off 失败: {exc}")

    def shutdown(self):
        """停止动作后必须全停: 不依赖 state/token, 先逐条阻塞发 OFF, 再 stop_all 兜底.

        2026-11-26: 用户反馈 Ctrl-C 后喷涂机仍在喷. 原实现只在 state==1 时发 OFF,
        OFF 走异步 future, stop_all 失败也不重试, 打断时很容易整条链没发出去.
        """
        self._wait_pending(1.0)
        self.state = 0
        if self.dry:
            for c in self.off_cmds:
                self.log.info(f"[spray-sdk-dry] shutdown -> OFF {c}")
            self.token = None
            return
        for c in self.off_cmds:
            ok, msg = False, "no token"
            if self.token:
                try:
                    ok, msg = self.sdk.command(self.token, c, timeout=1.5)
                except Exception as exc:
                    msg = str(exc)
            self.log.info(f"[spray-sdk] shutdown OFF {c}: {'OK' if ok else 'FAIL ' + msg}")
        for attempt in (1, 2, 3):
            try:
                ok, msg = self.sdk.stop_all(timeout=5.0)
            except Exception as exc:
                ok, msg = False, str(exc)
            self.log.info(f"[spray-sdk] stop_all#{attempt}: {'OK' if ok else 'FAIL ' + msg}"
                          f" (全停并撤销控制权)")
            if ok:
                break
            time.sleep(0.3)
        self.token = None
        if self.deactivate_on_exit:
            try:
                ok, info = self.sdk.deactivate()
                self.log.info(f"[spray-sdk] 停用/释放 PLC: {'OK' if ok else 'FAIL'} {info}")
            except Exception as exc:
                self.log.error(f"[spray-sdk] deactivate 失败: {exc}")
