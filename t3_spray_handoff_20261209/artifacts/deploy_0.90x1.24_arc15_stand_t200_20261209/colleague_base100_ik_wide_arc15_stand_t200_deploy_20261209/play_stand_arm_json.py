#!/usr/bin/env python3
"""Guarded player for standing waist-yaw/roll/pitch and right-arm action."""
from __future__ import annotations
import argparse,json,math,os,time
from pathlib import Path
import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros2_bridge_msgs.msg import ArmCtrl,ArmStatus,LegStatus,MotorCtrl,WaistStatus

ARM_IDS=[21,22,23,24,25,26,27]; WAIST_IDS=[31,32,33]
LEG_IDS=list(range(51,57))+list(range(61,67))

def arguments():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("action",type=Path)
    mode=p.add_mutually_exclusive_group(required=True); mode.add_argument("--check-only",action="store_true"); mode.add_argument("--execute",action="store_true")
    p.add_argument("--feedback-timeout",type=float,default=3.0)
    p.add_argument("--initial-arm-tolerance",type=float,default=0.10)
    p.add_argument("--initial-height-tolerance",type=float,default=0.08)
    p.add_argument("--initial-attitude-tolerance",type=float,default=0.15)
    p.add_argument("--initial-report-only",dest="initial_report_only",action="store_true",default=True,
                   help="默认: 首帧姿态不匹配只告警, 不拒绝执行")
    p.add_argument("--initial-guard",dest="initial_report_only",action="store_false",
                   help="恢复首帧不匹配即拒绝执行")
    p.add_argument("--tracking-arm-tolerance",type=float,default=0.40)
    p.add_argument("--tracking-height-tolerance",type=float,default=0.10)
    p.add_argument("--tracking-attitude-tolerance",type=float,default=0.25)
    p.add_argument("--accepted-height-tolerance",type=float,default=0.03)
    p.add_argument("--accepted-angle-tolerance",type=float,default=0.15)
    p.add_argument("--tracking-grace",type=float,default=3.0)
    p.add_argument("--max-consecutive-errors",type=int,default=25)
    p.add_argument("--tracking-report-only",dest="tracking_report_only",action="store_true",default=True,
                   help="默认: 跟踪超差只告警, 不停止命令流")
    p.add_argument("--tracking-guard",dest="tracking_report_only",action="store_false",
                   help="恢复旧的硬跟踪守卫(超差停止)")
    p.add_argument("--start-approach-s",type=float,default=3.0,
                   help="执行前从实机当前姿态平滑到动作首帧的最短时间; 0=关闭")
    p.add_argument("--start-approach-max-s",type=float,default=8.0,
                   help="起步过渡最长时间上限")
    p.add_argument("--start-approach-peak",type=float,default=0.80,
                   help="起步过渡的目标峰值关节速度(rad/s), 用来按时长放大过渡")
    p.add_argument("--start-approach-height-peak",type=float,default=0.05,
                   help="起步过渡的目标峰值站高变化速度(m/s), 防止蹲/站差大时站高走太快")
    p.add_argument("--assume-stand-height",type=float,default=0.99,
                   help="stand_status 高度无效(<0.5/>1.2)时假定的站高; 防止 0->0.99 的大幅起步")
    p.add_argument("--start-hold-s",type=float,default=0.5,
                   help="起步过渡前先在实机当前姿态保持的时间(s), 让操作员/PD 稳定")
    p.add_argument("--start-settle-s",type=float,default=0.5,
                   help="走到动作首帧后先保持的时间(s), 再开始任务时钟")
    p.add_argument("--speed-ramp-s",type=float,default=2.0,
                   help="任务开始后速度前馈从 speed-ramp-min 升到 1.0 的时间(s)")
    p.add_argument("--speed-ramp-min",type=float,default=0.35,
                   help="任务开始时的速度前馈比例(0~1)")
    # 喷涂机启停(Modbus TCP): 时间轴由 make_spray_timeline.py 从 plan 生成
    p.add_argument("--spray-timeline",type=Path,default=None,
                   help="喷枪开关时间轴 JSON; 有则按动作时间轴脉冲 PLC")
    p.add_argument("--spray-host",default="192.168.2.1")
    p.add_argument("--spray-port",type=int,default=502)
    p.add_argument("--spray-unit",type=int,default=1)
    p.add_argument("--spray-cmd",choices=["normal","valve","prespray","purge"],
                   default="normal",help="normal=正常喷涂模式启停(reg13 bit1)")
    p.add_argument("--spray-pulse-ms",type=int,default=200)
    p.add_argument("--spray-mode",choices=["pulse","level"],default="pulse",
                   help="pulse=瞬时按钮(边沿启停); level=保持电平(位=1 喷, =0 停)")
    p.add_argument("--spray-force-off",action="store_true",
                   help="开始前先发一次停止脉冲(仅在确认机器当前是开的时候用)")
    p.add_argument("--spray-dry-run",action="store_true",
                   help="只打印开关事件不启动设备; SDK 后端仍会激活/取控制权")
    p.add_argument("--spray-backend",choices=["modbus","sdk"],default="modbus",
                   help="启停后端: modbus=PLC寄存器; sdk=机器人 sprayer_sdk ROS2 服务")
    p.add_argument("--spray-on-cmds",default="",
                   help="SDK 后端: 开喷命令, 逗号分隔 (如 a_pump_start,b_pump_start)")
    p.add_argument("--spray-off-cmds",default="",
                   help="SDK 后端: 停喷命令, 逗号分隔 (如 a_pump_stop,b_pump_stop)")
    p.add_argument("--spray-lease-s",type=float,default=600.0,
                   help="SDK 控制权租约秒数 (期间每15s自动续约)")
    p.add_argument("--spray-client-name",default="zcode_line_test",
                   help="SDK 控制权 client_name")
    p.add_argument("--spray-deactivate-on-exit",action="store_true",
                   help="SDK 后端收尾时执行 9.2 停用并释放 PLC(交还原任务平台), "
                        "默认只做 9.1 stop_all(全停+撤销控制权)")
    return p.parse_args()

def _min_jerk(u):
    return 10.0*u**3-15.0*u**4+6.0*u**5

def stand_vector(step):
    value=step.get("stand") or {}; return [float(value[k]) for k in ("height","roll","pitch","yaw")]

def load_action(path):
    data=json.loads(path.read_text(encoding="utf-8"))
    if data.get("format")!="tiangong_stand_waist3axis_right_arm_action_v3": raise ValueError("unsupported action format")
    if data.get("outputs")!=["/hric/robot/stand_cmd","/arm/cmd"]: raise ValueError("invalid outputs")
    if data.get("forbidden_outputs")!=["/waist/cmd","/leg/cmd"]: raise ValueError("direct waist/leg output must stay forbidden")
    if data.get("right_arm_motor_ids")!=ARM_IDS: raise ValueError("right-arm IDs must be 21..27")
    if data.get("stage")!="standing_100_percent" or data.get("fraction")!=1.0: raise ValueError("only the 100% standing action is accepted")
    steps=data.get("steps") or []; previous=-math.inf
    if len(steps)<2: raise ValueError("action must contain at least two steps")
    for i,step in enumerate(steps):
        t=float(step.get("time_s",-1)); stand=stand_vector(step); arm=step.get("right_arm") or []
        if t<=previous: raise ValueError(f"non-increasing time at step {i}")
        if len(arm)!=7 or not all(math.isfinite(float(x)) for x in [*stand,*arm]): raise ValueError(f"invalid values at step {i}")
        h,r,p,y=stand
        if not (0.60<=h<=1.02 and -0.70<=r<=0.70 and -0.70<=p<=0.70 and -2.20<=y<=2.20):
            raise ValueError(f"expanded stand range exceeded at step {i}: {stand}")
        previous=t
    return data

class Player(Node):
    def __init__(self,a):
        super().__init__("standing_waist3axis_right_arm_player"); self.a=a
        self.arm_pub=self.create_publisher(ArmCtrl,"/arm/cmd",10)
        self.stand_pub=self.create_publisher(TwistStamped,"/hric/robot/stand_cmd",10)
        self.arm_pos={}; self.arm_errors={}; self.waist_errors={}; self.leg_errors={}
        self.stand_status=None; self.cmd_status=None; self.arm_rx=self.waist_rx=self.leg_rx=self.stand_rx=self.cmd_rx=0.0
        self.height_bias=0.0
        self.create_subscription(ArmStatus,"/data_logger/arm_status",self.arm_cb,qos_profile_sensor_data)
        self.create_subscription(WaistStatus,"/data_logger/waist_status",self.waist_cb,qos_profile_sensor_data)
        self.create_subscription(LegStatus,"/data_logger/leg_status",self.leg_cb,qos_profile_sensor_data)
        self.create_subscription(TwistStamped,"/hric/robot/stand_status",self.stand_cb,qos_profile_sensor_data)
        self.create_subscription(TwistStamped,"/hric/robot/stand_cmd_status",self.cmd_cb,qos_profile_sensor_data)
    @staticmethod
    def twist(msg): return [float(msg.twist.linear.z),float(msg.twist.angular.x),float(msg.twist.angular.y),float(msg.twist.angular.z)]
    def arm_cb(self,msg):
        self.arm_pos={int(x.name):float(x.pos) for x in msg.status}; self.arm_errors={int(x.name):int(x.error) for x in msg.status}; self.arm_rx=time.monotonic()
    def waist_cb(self,msg): self.waist_errors={int(x.name):int(x.error) for x in msg.status}; self.waist_rx=time.monotonic()
    def leg_cb(self,msg): self.leg_errors={int(x.name):int(x.error) for x in msg.status}; self.leg_rx=time.monotonic()
    def stand_cb(self,msg): self.stand_status=self.twist(msg); self.stand_rx=time.monotonic()
    def cmd_cb(self,msg): self.cmd_status=self.twist(msg); self.cmd_rx=time.monotonic()
    def wait_feedback(self,timeout=10.0):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            rclpy.spin_once(self,timeout_sec=0.05)
            if (all(i in self.arm_pos for i in ARM_IDS) and all(i in self.waist_errors for i in WAIST_IDS)
                and all(i in self.leg_errors for i in LEG_IDS) and self.stand_status is not None and self.cmd_status is not None): return
        raise RuntimeError("missing arm/waist/leg/stand feedback")
    def base_guard(self):
        now=time.monotonic(); ages={"arm":now-self.arm_rx,"waist":now-self.waist_rx,"leg":now-self.leg_rx,"stand":now-self.stand_rx,"stand_cmd_status":now-self.cmd_rx}
        stale={k:v for k,v in ages.items() if v>self.a.feedback_timeout}
        if stale: raise RuntimeError(f"stale feedback: {stale}")
        errors={**{i:self.arm_errors.get(i,-1) for i in ARM_IDS},**{i:self.waist_errors.get(i,-1) for i in WAIST_IDS},**{i:self.leg_errors.get(i,-1) for i in LEG_IDS}}
        bad={i:e for i,e in errors.items() if e!=0}
        if bad: raise RuntimeError(f"motor errors: {bad}")
    def errors(self,stand,arm):
        arm_e=max(abs(self.arm_pos[i]-q) for i,q in zip(ARM_IDS,arm))
        height=abs(self.stand_status[0]-self.height_bias-stand[0])
        attitude=max(abs(self.stand_status[k]-stand[k]) for k in range(1,4))
        accepted_height=abs(self.cmd_status[0]-stand[0])
        accepted_angle=max(abs(self.cmd_status[k]-stand[k]) for k in range(1,4))
        return arm_e,height,attitude,accepted_height,accepted_angle
    def initial_guard(self,stand,arm):
        self.base_guard(); self.height_bias=0.0
        values=self.errors(stand,arm); arm_e,height,attitude,cmd_h,cmd_a=values
        if arm_e>self.a.initial_arm_tolerance or height>self.a.initial_height_tolerance or attitude>self.a.initial_attitude_tolerance:
            msg=(f"initial mismatch: arm={arm_e:.4f}, height={height:.4f}, "
                 f"attitude={attitude:.4f}")
            if self.a.initial_report_only:
                self.get_logger().warning("initial report-only (no stop): "+msg)
            else:
                raise RuntimeError(msg)
        self.height_bias=self.stand_status[0]-stand[0]
        self.get_logger().info(f"Height bias calibrated: {self.height_bias:+.5f} m")
        if cmd_h>self.a.accepted_height_tolerance or cmd_a>self.a.accepted_angle_tolerance:
            self.get_logger().warning(f"accepted command differs before publishing: height={cmd_h:.4f}, angle={cmd_a:.4f}")
    @staticmethod
    def motor(motor_id,position,speed):
        x=MotorCtrl(); x.name=motor_id; x.pos=position; x.spd=speed
        x.cur=float(os.getenv("TOUR_ARM_CURRENT","5.0")); x.kp=float(os.getenv("TOUR_KP","50.0")); x.kd=float(os.getenv("TOUR_KD","2.0")); x.tor=0.0; return x
    def publish(self,stand,arm,old_arm,dt):
        stamp=self.get_clock().now().to_msg(); body=TwistStamped(); body.header.stamp=stamp; body.header.frame_id="pelvis"
        body.twist.linear.z=stand[0]; body.twist.angular.x=stand[1]; body.twist.angular.y=stand[2]; body.twist.angular.z=stand[3]
        msg=ArmCtrl(); msg.header.stamp=stamp; msg.header.frame_id="arm"; msg.mode=0; msg.label=101
        for motor_id,q,old in zip(ARM_IDS,arm,old_arm):
            # 速度只做前馈, 不再用 1.0 rad/s 上限截断 (那会变成动作限速)
            speed=max(0.05,1.20*abs(q-old)/max(dt,1e-4))*getattr(self,"speed_scale",1.0)
            msg.ctrl.append(self.motor(motor_id,q,speed))
        self.stand_pub.publish(body); self.arm_pub.publish(msg)
    def _hold(self,stand,arm,dur,rate):
        """在给定姿态保持 dur 秒(50Hz 发布), 不改变姿态."""
        dur=float(dur)
        if dur<=0.0: return
        rate=max(float(rate),1.0); n=max(1,int(round(dur*rate))); dt=1.0/rate
        old=arm; epoch=time.monotonic()
        for i in range(n):
            target=epoch+i*dt
            while target-time.monotonic()>0: rclpy.spin_once(self,timeout_sec=min(0.005,target-time.monotonic()))
            self.base_guard()
            self.publish(stand,arm,old,dt); old=arm
            rclpy.spin_once(self,timeout_sec=0.0)

    def start_approach(self,steps,rate_hz):
        """从实机当前姿态平滑走到动作首帧: 保持 -> 5 次 min-jerk -> 保持."""
        a=self.a
        if a.start_approach_s<=0.0: return 0.0
        q_now=[float(self.arm_pos[i]) for i in ARM_IDS]
        q_tgt=[float(x) for x in steps[0]["right_arm"]]
        raw=[float(x) for x in self.stand_status]; stand_tgt=stand_vector(steps[0])
        h=raw[0]
        if not (0.5<=h<=1.2):
            # stand_status 偶发全 0; 不能拿 0 当起点, 否则会 0->0.99 大幅蹲/站
            h_cmd=None
            try: h_cmd=float(self.cmd_status[0])
            except Exception: h_cmd=None
            h=h_cmd if (h_cmd is not None and 0.5<=h_cmd<=1.2) else float(a.assume_stand_height)
            self.get_logger().warning(
                f"stand_status height {raw[0]:.3f} invalid -> use {h:.3f} "
                f"(cmd_status={getattr(self,'cmd_status',None)})")
        stand_now=[h]+raw[1:]
        dq=max(abs(x-y) for x,y in zip(q_now,q_tgt))
        ds=max(abs(x-y) for x,y in zip(stand_now,stand_tgt))
        dh=abs(stand_now[0]-stand_tgt[0])
        rate=max(float(rate_hz),1.0)
        hold=float(getattr(a,"start_hold_s",0.0)); settle=float(getattr(a,"start_settle_s",0.0))
        if hold>0.0:
            self.get_logger().info(f"Start hold {hold:.2f}s at current pose")
            self._hold(stand_now,q_now,hold,rate)
        if dq<0.01 and ds<0.01:
            self.get_logger().info("Start approach skipped: already at action start")
            if settle>0.0:
                self.get_logger().info(f"Start settle {settle:.2f}s at action start")
                self._hold(stand_tgt,q_tgt,settle,rate)
            return hold+settle
        T=min(a.start_approach_max_s,max(a.start_approach_s,1.875*dq/max(a.start_approach_peak,1e-3),
                                        1.875*dh/max(a.start_approach_height_peak,1e-3)))
        n=max(2,int(round(T*rate))+1); dt=1.0/rate
        self.get_logger().info(f"Start approach: dq={dq:.3f} rad, ds={ds:.3f}, dh={dh:.3f}m, T={T:.2f}s, {n} steps min-jerk")
        epoch=time.monotonic(); old_arm=q_now
        for i in range(n):
            target=epoch+i*dt
            while target-time.monotonic()>0: rclpy.spin_once(self,timeout_sec=min(0.005,target-time.monotonic()))
            self.base_guard()
            s=_min_jerk(i/(n-1))
            arm=[x+s*(y-x) for x,y in zip(q_now,q_tgt)]
            stand=[x+s*(y-x) for x,y in zip(stand_now,stand_tgt)]
            self.publish(stand,arm,old_arm,dt); old_arm=arm
            rclpy.spin_once(self,timeout_sec=0.0)
        if settle>0.0:
            self.get_logger().info(f"Start settle {settle:.2f}s at action start")
            self._hold(stand_tgt,q_tgt,settle,rate)
        return hold+T+settle

class SprayGate:
    """按动作时间轴脉冲喷涂机启停(Modbus TCP, 瞬时按钮语义)."""
    def __init__(self,timeline,host,port,unit,cmd,pulse_ms,dry_run,log,mode="pulse"):
        import sys as _sys
        _sys.path.insert(0,str(Path(__file__).resolve().parent))
        import spray_modbus as sm
        self.events=list(timeline.get("events") or [])
        self.idx=0; self.state=0; self.dry=dry_run; self.log=log
        self.addr,self.bit=sm.COMMANDS[cmd]; self.pulse_ms=pulse_ms
        self.mode=mode
        self.mb=None if dry_run else sm.ModbusTCP(host,port,unit).connect()
    def _send(self,t=None):
        if self.dry:
            self.log.info(f"[spray-dry] t={t} -> {'ON' if self.state else 'OFF'}")
            return
        if self.mode=="level":
            self.mb.write_bit(self.addr,self.bit,bool(self.state))
        else:
            self.mb.pulse_bit(self.addr,self.bit,self.pulse_ms)
        self.log.info(f"[spray] t={t} -> {'ON' if self.state else 'OFF'} "
                      f"(reg={self.addr} bit={self.bit})")
    def tick(self,t):
        while self.idx<len(self.events) and float(self.events[self.idx]["t"])<=t+1e-9:
            ev=self.events[self.idx]; self.idx+=1
            s=int(ev["state"])
            if s==self.state: continue
            self.state=s; self._send(t)
    def force_off(self):
        self.state=0; self._send("force-off")
    def shutdown(self):
        # 2026-11-26: 退出时无条件发 OFF (不再看 state), 失败重试一次
        self.state=0
        for attempt in (1,2):
            try:
                self._send("shutdown"); break
            except Exception as exc:
                self.log.error(f"[spray] shutdown OFF failed (try {attempt}): {exc}")
        if self.mb is not None:
            try: self.mb.close()
            except Exception: pass


def run():
    import signal
    # kill (SIGTERM) 也走同一条清理路径: 停动作 + 关喷涂机
    def _sigterm(signum, frame): raise KeyboardInterrupt
    try: signal.signal(signal.SIGTERM, _sigterm)
    except Exception: pass
    a=arguments(); data=load_action(a.action); steps=data["steps"]; rclpy.init(); p=Player(a)
    spray=None
    try:
        p.wait_feedback(); first_stand=stand_vector(steps[0]); first_arm=[float(x) for x in steps[0]["right_arm"]]; p.initial_guard(first_stand,first_arm)
        p.get_logger().info(f"Preflight passed: steps={len(steps)}, duration={steps[-1]['time_s']:.2f}s")
        if a.check_only:
            print(json.dumps({"ok":True,"check_only":True,"stand_status":p.stand_status,"stand_cmd_status":p.cmd_status},indent=2)); return 0
        if a.spray_timeline is not None:
            _tl=json.load(open(a.spray_timeline,encoding="utf8"))
            # 66 前置自动回位段会把原任务整体后移; spray_timeline 的时间是
            # 原任务 t=0 基准, 必须按 task_start_time_s 平移, 否则提前开喷.
            _pre=data.get("pre_approach") or {}
            _t_off=float(_pre.get("task_start_time_s",0.0) or 0.0)
            if _t_off>1e-9:
                _tl=dict(_tl)
                _tl["events"]=[dict(e,t=float(e["t"])+_t_off)
                               for e in (_tl.get("events") or [])]
                p.get_logger().info(
                    f"Spray timeline shifted +{_t_off:.2f}s (pre_approach)")
            if a.spray_backend=="sdk":
                if not a.spray_on_cmds or not a.spray_off_cmds:
                    raise SystemExit("SDK 后端必须给 --spray-on-cmds/--spray-off-cmds, 例如:\n"
                                     "  --spray-on-cmds a_pump_start,b_pump_start "
                                     "--spray-off-cmds a_pump_stop,b_pump_stop")
                from sprayer_sdk_ctl import SprayGateSDK
                spray=SprayGateSDK(p,_tl,a.spray_on_cmds,a.spray_off_cmds,
                                   p.get_logger(),dry_run=a.spray_dry_run,
                                   lease_s=a.spray_lease_s,
                                   client_name=a.spray_client_name,
                                   deactivate_on_exit=a.spray_deactivate_on_exit)
                spray.prepare()
                p.get_logger().info(
                    f"Spray SDK timeline: {len(_tl.get('events') or [])} events, "
                    f"ON={a.spray_on_cmds} OFF={a.spray_off_cmds}, "
                    f"dry_run={a.spray_dry_run}, lease={a.spray_lease_s:.0f}s")
            else:
                spray=SprayGate(_tl,a.spray_host,a.spray_port,a.spray_unit,
                                a.spray_cmd,a.spray_pulse_ms,a.spray_dry_run,p.get_logger(),
                                mode=a.spray_mode)
                p.get_logger().info(
                    f"Spray timeline: {len(_tl.get('events') or [])} events, "
                    f"cmd={a.spray_cmd}, dry_run={a.spray_dry_run}")
            if a.spray_force_off: spray.force_off()
        p.start_approach(steps,float(data.get("rate_hz") or 50.0))
        epoch=time.monotonic(); old_arm=first_arm; consecutive=0
        for i,step in enumerate(steps):
            if spray is not None: spray.tick(float(step["time_s"]))
            target=epoch+float(step["time_s"])
            while target-time.monotonic()>0: rclpy.spin_once(p,timeout_sec=min(0.005,target-time.monotonic()))
            p.base_guard(); stand=stand_vector(step); arm=[float(x) for x in step["right_arm"]]; dt=max(1e-4,float(step.get("duration",0.02)))
            _rmin=float(getattr(a,"speed_ramp_min",1.0)); _rs=float(getattr(a,"speed_ramp_s",0.0))
            if _rs>0.0:
                _el=time.monotonic()-epoch
                p.speed_scale=min(1.0,_rmin+(1.0-_rmin)*max(0.0,_el)/_rs)
            else:
                p.speed_scale=1.0
            p.publish(stand,arm,old_arm,dt); rclpy.spin_once(p,timeout_sec=0.0)
            if time.monotonic()-epoch>=a.tracking_grace:
                arm_e,height,attitude,cmd_h,cmd_a=p.errors(stand,arm)
                outside=(arm_e>a.tracking_arm_tolerance or height>a.tracking_height_tolerance or attitude>a.tracking_attitude_tolerance or cmd_h>a.accepted_height_tolerance or cmd_a>a.accepted_angle_tolerance)
                consecutive=consecutive+1 if outside else 0
                if consecutive>=a.max_consecutive_errors:
                    msg=(f"tracking out of tolerance: arm={arm_e:.4f}, height={height:.4f}, "
                         f"attitude={attitude:.4f}, accepted_height={cmd_h:.4f}, "
                         f"accepted_angle={cmd_a:.4f}")
                    if a.tracking_report_only:
                        # 只回报, 不改动作/不减速/不停止命令流
                        if not getattr(p,"_tracking_warned",False):
                            p.get_logger().warning("tracking report-only (no stop): "+msg)
                            p._tracking_warned=True
                        p.tracking_warnings=getattr(p,"tracking_warnings",0)+1
                        consecutive=0
                    else:
                        raise RuntimeError("tracking guard: "+msg)
            old_arm=arm
            if (i+1)%250==0: p.get_logger().info(f"Progress {i+1}/{len(steps)} phase={step.get('phase')}")
        p.get_logger().info("Action completed")
        print(json.dumps({"ok":True,"step_count":len(steps),
                          "tracking_warnings":getattr(p,"tracking_warnings",0),
                          "tracking_report_only":bool(a.tracking_report_only)},indent=2))
        return 0
    except KeyboardInterrupt:
        # 先屏蔽二次 Ctrl-C, 保证清理过程不被打断
        try: signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception: pass
        p.get_logger().warning("interrupted; stopping the spray machine now")
        if spray is not None:
            try: spray.shutdown()
            except Exception as exc: p.get_logger().error(f"spray shutdown failed: {exc}")
            spray=None
        return 130
    except Exception as exc:
        p.get_logger().error(f"ABORT: {exc}; command streaming stopped")
        return 2
    finally:
        if spray is not None:
            try: spray.shutdown()
            except Exception as exc: p.get_logger().error(f"spray shutdown failed: {exc}")
        try: p.destroy_node()
        except Exception: pass
        try: rclpy.shutdown()
        except Exception: pass

if __name__=="__main__": raise SystemExit(run())
