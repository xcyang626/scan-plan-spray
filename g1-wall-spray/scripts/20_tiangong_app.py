#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤20: 天工3 站姿喷涂控制台(独立页面, 与 G1 工作站分开)。

嵌入同事的《天工站立腰三轴+右臂 100% 真机部署包 v2.0》
(scripts/vendor/tiangong_stand_waist3axis_hardware_deploy_v2.0/, 原样不动)。
页面上每一步都是**原样调用包内脚本**, 控制指令全部走他的播放器
(只发 /hric/robot/stand_cmd + /arm/cmd, 不碰 /waist/cmd /leg/cmd):

  ① 轨迹   上传/选择腰三轴+右臂关节轨迹 CSV(包内格式: time_s + 腰3 + 右臂7)
  ② 生成   make_live_100_action.py  采集实机当前站姿 → 100% 动作 JSON(只读反馈)
  ③ 预检   play_stand_arm_json.py --check-only   校验动作/反馈/初始误差, 不发布
  ④ 执行   play_stand_arm_json.py --execute      受保护播放(错误码/超时/跟踪守卫)

启动:  python3 scripts/20_tiangong_app.py [--port 8091] [--host 127.0.0.1]
       控制实机需在天工3 算力主机上运行(Ubuntu 24.04 + ROS 2 Jazzy + ros2_bridge_msgs)。
       工作站上也能开: 用于轨迹管理/查看历史; 缺 ROS 环境时生成/预检/执行自动禁用。

环境(station/env.json → env.local.json 覆盖; 环境变量 G1W_T3_* 再覆盖):
  t3_ros_setup   source 片段, 默认 /opt/ros/jazzy + ~/tour_demo 工作空间
  t3_python      带 rclpy/numpy 的解释器, 默认 python3(系统 Python, 不要用 conda)
  t3_params      页面参数默认值覆盖(stand_height/approach_s/return_s/task_ramp_s/max_total_s)

安全: 页面【中止】= SIGINT 播放器进程(停止指令流), **不是物理急停**;
      实机现场必须另配实体急停并有专人监护(见包内 README §6)。
"""
import os, sys, json, time, argparse, threading, subprocess, signal, shlex, re, math
import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR_TAG = "tiangong_stand_waist3axis_hardware_deploy_v2.0"
VENDOR = os.path.join(BASE, "scripts", "vendor", VENDOR_TAG)
if not os.path.isdir(VENDOR):
    raise SystemExit(f"[t3-console] 找不到部署包: {VENDOR}")
sys.path.insert(0, VENDOR)          # action_math 是纯标准库, 任何机器可离线校验 CSV
import action_math                   # noqa: E402  (同事包内模块, 原样使用)

T3_RUNS = os.path.join(BASE, "station", "t3_runs")          # 每次生成的动作目录
T3_TRAJ = os.path.join(BASE, "station", "t3_trajectories")  # 轨迹库(上传+默认+规划)
T3_PLANS = os.path.join(BASE, "station", "t3_plans")        # 规划产物(cfg/图/npz)
T3_CLOUD = os.path.join(BASE, "station", "t3_clouds")       # 上传的点云
STATIC = os.path.join(BASE, "station", "static")            # three.js / URDFLoader
SCRIPTS = os.path.join(BASE, "scripts")
T3_WS_CACHE = os.path.join(BASE, "output", "ws_cache")      # 02 工作区缓存(与 G1 页共用)
T3_CROUCH_LO = 0.53                                         # 天工3 蹲姿地板(规划同源)
os.makedirs(T3_RUNS, exist_ok=True)
os.makedirs(T3_TRAJ, exist_ok=True)
os.makedirs(T3_PLANS, exist_ok=True)
os.makedirs(T3_CLOUD, exist_ok=True)
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

# 天工3 URDF(页面左侧 3D 模型): 路径来自机器人登记表, 与 G1 页同一份 model_dir
try:
    _REG = json.load(open(os.path.join(BASE, "station", "robot_registry.json"),
                          encoding="utf8"))
    T3_MODEL_DIR = os.path.expanduser(
        (_REG.get("tiangong3") or {}).get("model_dir") or "")
    # 02/03 的 tiangong3_kinematics 需要 URDF; 机器人主机没有 ~/桌面 路径时,
    # 由这里把注册表的 model_dir 传给它(工作站/机器人同一套代码)。
    T3_URDF = os.path.join(T3_MODEL_DIR, "tiangong3.urdf") if T3_MODEL_DIR else ""
except Exception:
    T3_MODEL_DIR = ""
    T3_URDF = ""

# ---- 环境配置(与 10_station_app 同一套 env.json/env.local.json 约定) ----
ENV = {}
try:
    ENV.update(json.load(open(os.path.join(BASE, "station", "env.json"), encoding="utf8")))
    ENV.update(json.load(open(os.path.join(BASE, "station", "env.local.json"),
                              encoding="utf8")))
except Exception:
    pass
T3_PY = (os.environ.get("G1W_T3_PY") or ENV.get("t3_python") or "python3").strip()
# 规划解释器: 02/03/21 只要 numpy+scipy+matplotlib(不要 ROS)。工作站上复用
# env.local 的 isaac_py; 机器人主机可用 G1W_T3_PLAN_PY 指到带科学栈的 Python。
T3_PLAN_PY = (os.environ.get("G1W_T3_PLAN_PY") or ENV.get("t3_plan_py")
              or ENV.get("isaac_py") or T3_PY).strip()
# 默认 source 片段: 官方 SDK 的 xos 工作空间(ros2_bridge_msgs 在其中) + 同事部署包
# 工作空间; 缺失时容错(探针会报真因)
T3_ROS_SETUP = (os.environ.get("G1W_T3_ROS_SETUP")
                or ENV.get("t3_ros_setup")
                or ("source /opt/ros/jazzy/setup.bash; "
                    "source ~/xos/setup.bash 2>/dev/null || true; "
                    "source ~/tour_demo/install/setup.bash 2>/dev/null || true")).strip()
T3_PARAMS_DEFAULT = {
    "stand_height": 0.98,   # 全程固定站高(转换器限 [0.85,1.02])
    "approach_s": 25.0,     # 当前姿态 → CSV 首点 五次过渡
    "return_s": 25.0,       # CSV 末点 → 初始姿态 五次过渡
    "task_ramp_s": 3.0,     # 任务轨迹首尾速度缓升缓降
    "max_total_s": 380.0,   # 完整动作时长上限
    # 转换器重定时门限(rad/s, rad/s^2): 手臂速度 0.9 是默认任务时长的主要约束;
    # 提高可缩短任务段, 但实机先小步试(跟踪守卫仍生效)
    "max_arm_speed": 0.90, "max_arm_accel": 4.00,
    "max_waist_speed": 0.50, "max_waist_accel": 2.50,
}


def _merge_params():
    p = dict(T3_PARAMS_DEFAULT)
    over = ENV.get("t3_params")
    if isinstance(over, dict):
        for k in p:
            if k in over:
                p[k] = over[k]
    return p


PARAMS = _merge_params()
# 天工3 规划参数(我们 03 的口径; 同事包只负责"轨迹 → 动作 → 下发")
PLAN_PARAMS_DEFAULT = {
    "dist": 0.70,       # 站位离墙(同事实测 ~0.70m; 纯垂直覆盖随距离变近显著变大)
    "pitch": 0.10,      # 之字形行距
    "waist_rp": 25.0,   # 腰 roll/pitch 限位(5/10/15/20/25; 25°=同事CSV上限)
    "waist_yaw": 90.0,  # 腰 yaw 限幅(15/30/45/60/90); 纯垂直 0.8m 覆盖需大 yaw
    "width": 0.90,      # 请求喷涂带宽(实际等宽带由 03 求解, 下限 0.20)
    "h_top": 1.95,      # 最高行(斜喷 80/70/60 上仰可到 1.95; 纯垂直 1.65)
    "dt": 0.36,         # 规划路点名义时间(部署包转换器会重定时)
    # 斜喷(2026-10-26): 90° 优先; 低行 90° 够不到/姿态别扭时才降 80/70/60
    "angled": True,
    "gun_yaw": 10.0,    # 枪轴绕墙面法向的偏航(仅在非 90° 行生效)
    "angle_schedule": "ramp",   # ramp=逐行升档 / auto=每行取最大可行角
    "spray_angles": "90,80,70,60",
    "joint_safe_deg": 5.7,      # 关节两端安全裕量(文档限位未重标定, 不贴限位走
}
PLAN_WAIST_CHOICES = (5.0, 8.0, 10.0, 15.0, 20.0, 25.0)
PLAN_YAW_CHOICES = (15.0, 30.0, 45.0, 60.0, 90.0)
MIN_PLAN_BAND = 0.20       # 喷涂带宽度下限(与 03 的 MIN_BAND_W / 用户定稿一致)


def _merge_plan_params():
    p = dict(PLAN_PARAMS_DEFAULT)
    over = ENV.get("t3_plan_params")
    if isinstance(over, dict):
        for k in p:
            if k in over:
                p[k] = over[k]
    return p


PLAN_PARAMS = _merge_plan_params()

# 播放器退出码语义(包内 play_stand_arm_json.py run(): 0/130/2; -2=被 SIGINT 打穿)
_RC_TEXT = {0: "正常完成", 130: "手动中断(Ctrl-C/页面中止)", 2: "守卫中止(见日志)",
            -2: "被中止信号终止"}
_STAGE_TIMEOUT = {"generate": 900.0, "preflight": 180.0, "execute": 1500.0,
                  "plan": 900.0}

LOCK = threading.RLock()
JOB = {
    "state": "idle",     # idle|planning|planned|generating|generated|preflight|ready|
                         # executing|done|aborted|error
    "error": None,
    "plan": None,        # {"dir","csv","summary","at"}
    "run": None,         # {"dir","action","generated_at","source_csv","manifest"}
    "preflight": None,   # {"ok":bool,"at":ts,"rc":int,"note":str}
    "progress": None,    # {"i","n","phase"} —— 解析播放器 Progress 日志
    "log": [],
}
PROC = {"p": None, "kind": None, "aborting": False}   # 当前子进程(同刻至多一个)
HEALTH = {"verify": None, "ros": None, "plan": None, "at": 0.0, "probing": False}
_RUNS_CACHE = {"at": 0.0, "data": None}
RE_PROGRESS = re.compile(r"Progress (\d+)/(\d+)")
RE_PHASE = re.compile(r"phase=(\w+)")
RE_JSON_LINE = re.compile(r"^\s*(\{.*\})\s*$")


def log(s):
    with LOCK:
        JOB["log"].append(time.strftime("%H:%M:%S ") + s)
        del JOB["log"][:-500]


def _ts():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------- 轨迹库
def _default_traj_seed():
    """首次启动把包内默认轨迹种到轨迹库(可删可换, 不动 vendor 原件)."""
    dst = os.path.join(T3_TRAJ, "default_joint_trajectory.csv")
    if not os.path.exists(dst):
        src = os.path.join(VENDOR, "joint_trajectory.csv")
        if os.path.exists(src):
            import shutil
            shutil.copy2(src, dst)


def traj_summary(path):
    """离线解析 CSV(纯标准库): 行数/时长/腰三轴与右臂范围。供选择与上传校验。"""
    times, rows = action_math.load_task(path)      # 格式不对会抛 ValueError
    cols = list(zip(*rows))
    rng = lambda k: [round(min(cols[k]), 4), round(max(cols[k]), 4)]
    return {"rows": len(times),
            "duration_s": round(times[-1], 2),
            "waist_yaw": rng(0), "waist_roll": rng(1), "waist_pitch": rng(2),
            "arm": [round(min(min(c) for c in cols[3:]), 4),
                    round(max(max(c) for c in cols[3:]), 4)]}


def list_trajectories():
    _default_traj_seed()
    out = []
    for fn in sorted(os.listdir(T3_TRAJ)):
        if not fn.lower().endswith(".csv"):
            continue
        p = os.path.join(T3_TRAJ, fn)
        try:
            s = traj_summary(p)
        except Exception as ex:                     # 库里有坏文件也要能列出(标记坏)
            s = {"err": str(ex)}
        s.update(name=fn, size_kb=round(os.path.getsize(p) / 1024, 1),
                 mtime=int(os.path.getmtime(p)))
        out.append(s)
    return out


# ---------------------------------------------------------------- 动作历史
def _read_json(p):
    try:
        return json.load(open(p, encoding="utf8"))
    except Exception:
        return None


def run_record(d):
    """一个 run 目录 → 页面展示记录(manifest + console.json 事件)。"""
    mani = _read_json(os.path.join(d, "manifest.json"))
    cons = _read_json(os.path.join(d, "console.json")) or {}
    action = os.path.join(d, "stand_waist3axis_right_arm_100_percent.json")
    m = mani.get("metrics", {}) if isinstance(mani, dict) else {}
    src = (mani or {}).get("source_trajectory", "") if isinstance(mani, dict) else ""
    rec = {"dir": os.path.basename(d), "has_action": os.path.exists(action),
           "generated_at": cons.get("generated_at"),
           "source_csv": os.path.basename(src) if src else None,
           "duration_s": m.get("duration_s"), "step_count": m.get("step_count"),
           "preflight": cons.get("preflight"),
           "executions": cons.get("executions") or []}
    return rec


def list_runs(force=False):
    now = time.time()
    if not force and _RUNS_CACHE["data"] is not None and now - _RUNS_CACHE["at"] < 3:
        return _RUNS_CACHE["data"]
    dirs = sorted((os.path.join(T3_RUNS, x) for x in os.listdir(T3_RUNS)
                   if os.path.isdir(os.path.join(T3_RUNS, x))), reverse=True)
    data = [run_record(d) for d in dirs[:30]]
    _RUNS_CACHE.update(at=now, data=data)
    return data


def console_update(run_dir, **kw):
    """往 run 目录的 console.json 合并事件(历史跨重启保留)。"""
    p = os.path.join(run_dir, "console.json")
    d = _read_json(p) or {}
    d.update(kw)
    try:
        json.dump(d, open(p, "w", encoding="utf8"), ensure_ascii=False, indent=1)
        _RUNS_CACHE["at"] = 0.0
    except Exception as ex:
        log(f"⚠ console.json 写入失败: {ex}")


# ---------------------------------------------------------------- 环境探针
def _probe(force=False):
    """verify=转换器离线自检(任何机器可跑); ros=rclpy+ros2_bridge_msgs 可用性。"""
    with LOCK:
        fresh = time.time() - HEALTH["at"] < 300
        if (fresh and not force) or HEALTH["probing"]:
            return
        HEALTH["probing"] = True
    try:
        try:
            r = subprocess.run([sys.executable, "verify_converter_math.py"],
                               cwd=VENDOR, capture_output=True, text=True, timeout=60)
            HEALTH["verify"] = {"ok": r.returncode == 0 and r.stdout.count("PASS") >= 3,
                                "detail": (r.stdout + r.stderr).strip()[-400:]}
        except Exception as ex:
            HEALTH["verify"] = {"ok": False, "detail": str(ex)}
        try:
            code = ("import rclpy, numpy; "
                    "from ros2_bridge_msgs.msg import ArmCtrl, ArmStatus, "
                    "WaistStatus, LegStatus")
            cmd = f"{T3_ROS_SETUP} && exec {shlex.quote(T3_PY)} -c {shlex.quote(code)}"
            r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                               timeout=60)
            HEALTH["ros"] = {
                "ok": r.returncode == 0,
                "detail": (r.stderr or r.stdout).strip()[-400:] or "OK",
                "py": T3_PY, "setup": T3_ROS_SETUP}
        except Exception as ex:
            HEALTH["ros"] = {"ok": False, "detail": str(ex), "py": T3_PY,
                             "setup": T3_ROS_SETUP}
        try:
            code = "import numpy, scipy, matplotlib; print('OK')"
            r = subprocess.run([T3_PLAN_PY, "-c", code], capture_output=True,
                               text=True, timeout=60)
            HEALTH["plan"] = {
                "ok": r.returncode == 0,
                "detail": (r.stderr or r.stdout).strip()[-400:] or "OK",
                "py": T3_PLAN_PY}
        except Exception as ex:
            HEALTH["plan"] = {"ok": False, "detail": str(ex), "py": T3_PLAN_PY}
        HEALTH["at"] = time.time()
    finally:
        with LOCK:
            HEALTH["probing"] = False


def health_async(force=False):
    if force:
        with LOCK:
            HEALTH["at"] = 0.0
    if not HEALTH["probing"] and time.time() - HEALTH["at"] >= 300:
        threading.Thread(target=_probe, args=(True,), daemon=True).start()
    with LOCK:
        h = {k: HEALTH[k] for k in ("verify", "ros", "plan", "probing")}
    return h


def ros_ready():
    h = HEALTH.get("ros")
    return bool(h and h.get("ok"))


def plan_ready():
    h = HEALTH.get("plan")
    return bool(h and h.get("ok"))


# ---------------------------------------------------------------- 阶段执行
def _proc_busy():
    p = PROC["p"]
    return p is not None and p.poll() is None


def _vendor_cmd(script, args):
    """bash -c '<ros_setup> && exec <py> <script> <args>' —— exec 保证信号直达
    播放器(Abort 的 SIGINT 不被 bash 截住)。"""
    argv = [shlex.quote(x) for x in args]
    inner = (f"{T3_ROS_SETUP} && exec {shlex.quote(T3_PY)} "
             f"{shlex.quote(os.path.join(VENDOR, script))} " + " ".join(argv))
    return ["bash", "-c", inner]


def _run_stage(kind, script, args, on_ok, done_state, cmd=None, cwd=None,
               extra_env=None, timeout=None, set_state=True, label=None):
    """流式跑子进程: 日志进页面, Progress 行解析成进度。

    cmd/cwd/extra_env/timeout: 规划链路(02/03/21)用; 缺省走包内部署包脚本。
    set_state=False: 规划链路的多步串联中, 单步失败不直接改写 JOB 状态,
    由调用方决定最终错误文案。
    """
    cmd = cmd or _vendor_cmd(script, args)
    cwd = cwd or VENDOR
    timeout = timeout or _STAGE_TIMEOUT.get(kind, 600.0)
    log(f"▶ {label or ' '.join([script] + args)}")
    try:
        # PYTHONUNBUFFERED: 子进程 stdout 是管道(块缓冲), 不加的话播放器的
        # Progress 行会攒到退出才吐 —— 页面进度条就废了(rclpy 日志走 stderr
        # 本就是行缓冲, 这里把 stdout 也拉成行缓冲, 两条路都不丢)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, cwd=cwd,
                             env={**os.environ, "PYTHONUNBUFFERED": "1",
                                  **(extra_env or {})})
    except Exception as ex:
        with LOCK:
            if set_state:
                JOB.update(state="error", error=f"{kind} 启动失败: {ex}")
        log(f"✖ {kind} 启动失败: {ex}")
        return False
    with LOCK:
        PROC.update(p=p, kind=kind, aborting=False)
        JOB["progress"] = None
    t0 = time.time()
    rc, last_json = None, None
    try:
        for line in p.stdout:
            line = line.rstrip()
            if line:
                log("│ " + line)
                m = RE_PROGRESS.search(line)
                if m:
                    ph = RE_PHASE.search(line)
                    with LOCK:
                        JOB["progress"] = {"i": int(m.group(1)), "n": int(m.group(2)),
                                           "phase": ph.group(1) if ph else None}
                mj = RE_JSON_LINE.match(line)
                if mj:
                    last_json = mj.group(1)
        rc = p.wait(timeout=timeout - (time.time() - t0)
                    if time.time() - t0 < timeout else 1)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait()
        log(f"⚠ {kind} 超时({timeout:.0f}s), 进程已强杀")
    finally:
        with LOCK:
            PROC.update(p=None, kind=None)
            was_aborting = PROC["aborting"]
    ok = rc == 0
    note = _RC_TEXT.get(rc, f"退出码 {rc}")
    if ok:
        log(f"✔ {kind} {note}")
        on_ok(last_json) if on_ok else None
        if set_state:
            with LOCK:
                JOB.update(state=done_state, error=None)
    else:
        log(f"✖ {kind} {note} —— 见上方日志")
        with LOCK:
            # 页面中止: 状态由 api_abort 归类为 aborted, 收尾不得改成 error
            if set_state and not was_aborting:
                JOB.update(state="error", error=f"{kind} {note}")
    return ok


# ---------------------------------------------------------------- 规划(我们的 03)
def _t3_ws_paths(waist_rp, dist):
    # v2 = 天工3 工具轴修正版(喷嘴 -z, 纯垂直). 工作区随站位距离变化(腕平面
    # x = dist-0.40), 所以缓存键必须带站位. 与旧 +x 版缓存分开, 防混用.
    def _p(rp):
        return os.path.join(
            T3_WS_CACHE,
            f"tiangong3_v2_rp{int(round(rp))}_d{int(round(dist * 100))}"
            f"_c{int(round(T3_CROUCH_LO * 100))}")
    d = _p(waist_rp)
    if not os.path.exists(os.path.join(d, "tiangong_workspace.npz")):
        # 新腰限档(如 8°)可能还没有工作区缓存: 用最近的已有档作种子网格,
        # 实际关节限位仍由 G1W_WAIST_RP 精确执行, 点级 IK 门会兜底.
        for _rp in (10, 15, 5, 20, 25):
            _d2 = _p(_rp)
            if os.path.exists(os.path.join(_d2, "tiangong_workspace.npz")):
                d = _d2
                break
    return d, os.path.join(d, "tiangong_workspace.npz")


def _plan_thread(plan_dir, cfg_path, ws_dir, ws_npz, csv_path, sum_path,
                 env_common, waist_rp, params, cloud_path=""):
    """11(有点云时) → 02(缺缓存才跑) → 03 之字轨迹 → 21 转部署包 CSV。

    规划用我们的 03(站位/腰限/行距/带宽/最高行); 产物直接是同事包格式,
    后续【生成动作/预检/执行】完全走同事的转换器与播放器。
    """
    cloud_rep = {}
    try:
        if cloud_path:
            rep_path = os.path.join(plan_dir, "cloud_report.json")
            ok = _run_stage(
                "plan", "11_cloud_scan.py", [], None, None,
                cmd=[T3_PLAN_PY, os.path.join(SCRIPTS, "11_cloud_scan.py"),
                     "--cloud", cloud_path, "--dist", f"{float(params['dist']):.3f}",
                     "--out", rep_path,
                     "--png", os.path.join(plan_dir, "cloud_report.png"),
                     "--h-top", f"{float(params.get('h_top', 1.65)):.2f}"],
                cwd=SCRIPTS, timeout=300, set_state=False,
                label="11 点云解析(墙距/喷涂带/最高行/障碍)")
            if not ok:
                raise RuntimeError("11 点云解析失败(见日志: 格式/点云内容)")
            rep = _read_json(rep_path) or {}
            if "distance" not in rep or "stroke_u" not in rep:
                raise RuntimeError("11 点云报告缺 distance/stroke_u(见日志)")
            cfg = json.load(open(cfg_path, encoding="utf8"))
            cfg.update({"wall_x": round(float(rep["distance"]), 4),
                        "stroke_u": [round(float(v), 4) for v in rep["stroke_u"]],
                        "h_top": round(float(rep["h_top"]), 4),
                        "obstacles": rep.get("obstacles") or [],
                        "cloud": cloud_path})
            json.dump(cfg, open(cfg_path, "w", encoding="utf8"),
                      ensure_ascii=False, indent=1)
            cloud_rep = {k: rep.get(k) for k in
                         ("distance", "wall_u", "wall_h", "stroke_u", "h_top",
                          "obstacles", "warns")}
            log(f"点云解析: 墙距 {float(rep['distance']):.3f}m · 喷涂带 "
                f"[{rep['stroke_u'][0]:.2f},{rep['stroke_u'][1]:.2f}]m · 最高行 "
                f"{float(rep['h_top']):.2f}m · 障碍 {len(rep.get('obstacles') or [])} 项")
            if abs(float(rep["distance"]) - float(params["dist"])) > 0.05:
                log(f"⚠ 点云墙距 {float(rep['distance']):.2f}m 与页面站位 "
                    f"{float(params['dist']):.2f}m 相差 >5cm —— 建议把站位改成实测值")
        if not os.path.exists(ws_npz):
            log(f"工作区缓存缺失(腰 roll/pitch ±{waist_rp:.0f}°, 站位 "
                f"{params.get('dist', 0):.2f}m): 先算 02(3 档 yaw, 约 6 分钟)…")
            ok = _run_stage(
                "plan", "02_tiangong_workspace.py", [], None, None,
                cmd=[T3_PLAN_PY, os.path.join(SCRIPTS, "02_tiangong_workspace.py")],
                cwd=SCRIPTS, extra_env={**env_common, "G1W_OUT": ws_dir},
                timeout=1800, set_state=False,
                label=f"02 天工3 工作区重算(腰 roll/pitch ±{waist_rp:.0f}°)")
            if not ok:
                raise RuntimeError("02 工作区重算失败(见日志)")
        # 03 还要读舱室静态场景(与腰限/站位无关): 与 G1 页 ensure_workspace 同款
        for _f in ("wall_section.npz", "wall_section_meta.json"):
            _src = os.path.join(BASE, "output", _f)
            _dst = os.path.join(ws_dir, _f)
            if os.path.exists(_src) and not os.path.exists(_dst):
                os.symlink(_src, _dst)
        meta_path = os.path.join(plan_dir, "trajectory_meta.json")
        # 等宽闭环(与 10_station_app 的 G1 口径一致): 03 的网格准入是近似的,
        # 解出的带宽右缘可能"网格过、点级 IK 败" —— 天工3 默认参数实测底行
        # (h=0.75) 右端 u=0.62 处腰 yaw 45°/roll 10° 同时饱和, 残差 17mm。
        # 走线点有失败说明该带宽下存在解不动的点, 按内窗 3cm 收紧重解; 上限
        # 单调递减(防止解出同宽原地打转), 直到 0 失败或到 0.2m 下限。
        _w_cap = None
        _row_force = {}
        for _att in range(16):
            _env = {**env_common, "G1W_OUT": plan_dir}
            if _w_cap is not None:
                _env["G1W_WMAX"] = f"{_w_cap:.2f}"
            if _row_force:
                _env["G1W_ANGLE_FORCE"] = ",".join(
                    f"{h:.2f}:{a}" for h, a in sorted(_row_force.items()))
            ok = _run_stage(
                "plan", "03_plan_trajectories.py", [], None, None,
                cmd=[T3_PLAN_PY, os.path.join(SCRIPTS, "03_plan_trajectories.py")],
                cwd=SCRIPTS, extra_env=_env, timeout=900, set_state=False,
                label=("03 天工3 之字轨迹规划" if _w_cap is None
                       else f"03 之字轨迹重解(带宽上限 {_w_cap:.2f}m, 第 {_att+1} 次)"))
            if not ok:
                raise RuntimeError("03 轨迹规划失败(见日志: 常见原因=带宽下限/顶行不可达/腰限过紧)")
            m = _read_json(meta_path) or {}
            # 关节换支/奇异: 先把出问题的那一行角度降一档(90->80->70->60),
            # 重新规划; 降到底仍有跳变才收紧带宽。这样优先用角度避开奇异点。
            _jrows = [round(float(x), 2) for x in (m.get("jump_rows") or [])]
            if int(m.get("q_jumps_gt06") or 0) > 0 and _jrows:
                # 优先收窄带宽保 90°: 中间行(如 0.95m)的换支常常是行端落在
                # 奇异区, 带宽收 4cm 就能让整行留在同一分支; 收窄到 0.34m
                # 仍有跳变, 才降该行角度(避免中间出现 60° 大幅改姿态)。
                _bw_now = m.get("band_width")
                if _bw_now is not None and float(_bw_now) > 0.34 + 1e-9:
                    _next_cap = round(float(_bw_now) + 0.01, 2)
                    if _w_cap is None or _next_cap < _w_cap:
                        _w_cap = _next_cap
                        log(f"▶ 关节跳变行 {_jrows}: 先收紧带宽到 {_next_cap:.2f}m "
                            f"保 90° 重解(第 {_att+2} 次)")
                        continue
                _cur_ang = {round(float(rp.get("h", -1)), 2): int(rp.get("angle_deg", 90))
                            for rp in (m.get("row_params") or [])}
                _changed = False
                for _h in _jrows:
                    _cur = int(_row_force.get(_h, _cur_ang.get(_h, 90)))
                    if _cur <= 60:
                        continue
                    _row_force[_h] = max(60, _cur - 10)
                    _changed = True
                if _changed:
                    log(f"▶ 关节跳变行 {_jrows}: 角度降档 "
                        + ", ".join(f"{h:.2f}m->{a}°" for h, a in sorted(_row_force.items()))
                        + f" 重解(第 {_att+2} 次)")
                    continue
            _sfail = max(int(m.get("ik_fail") or 0), int(m.get("stroke_ik_fail") or 0),
                      int(m.get("q_jumps_gt06") or 0))
            _bw = m.get("band_width")
            if _sfail <= 0 or _bw is None:
                break
            # 03 的 band_width 是内窗(u_hi-u_lo)。重解上限必须从**上一次的 cap**
            # 单调减(不能从 band+0.08 回推: band 0.79 会算出 0.84, solver 仍解 0.79,
            # 10 次都在原地打转); 每次 -3cm, 直到右端坏点被切掉。
            _prev = (_w_cap if _w_cap is not None
                     else float(params.get("width") or 0.90))
            _next = round(_prev - 0.03, 2)
            if _att == 15 or _next < MIN_PLAN_BAND:
                log(f"⚠ 重解 16 次仍有 {_sfail} 个轨迹点未收敛/跳变(带宽 {_bw}m, "
                    f"上限已到 {_prev:.2f}m) —— 请放宽腰限/调整站位/降低 h_top")
                break
            log(f"▶ 等宽闭环: 带宽 {_bw}m 有 {_sfail} 个轨迹点不可达/跳变, "
                f"收紧上限到 {_next:.2f}m 重解(第 {_att+2} 次)")
            _w_cap = _next
        meta = meta_path
        ok = _run_stage(
            "plan", "21_plan_to_vendor_csv.py", [], None, None,
            cmd=[T3_PLAN_PY, os.path.join(SCRIPTS, "21_plan_to_vendor_csv.py"),
                 "--traj", os.path.join(plan_dir, "trajectory.npz"),
                 "--meta", meta, "--out", csv_path, "--summary", sum_path,
                 "--dt", f"{float(PLAN_PARAMS['dt']):.3f}"],
            cwd=SCRIPTS, extra_env=env_common, timeout=300, set_state=False,
            label="21 轨迹 → 部署包 CSV")
        if not ok:
            raise RuntimeError("21 轨迹转换失败(见日志)")
        summary = _read_json(sum_path) or {}
        if cloud_rep:
            summary["cloud"] = cloud_rep
        with LOCK:
            JOB.update(state="planned", error=None, run=None, preflight=None,
                       progress=None,
                       plan={"dir": plan_dir, "csv": os.path.basename(csv_path),
                             "summary": summary, "params": params,
                             "at": time.time()})
        log(f"轨迹就绪: {os.path.basename(csv_path)} "
            f"({summary.get('points', '?')} 点 / {summary.get('duration_s', '?')}s / "
            f"带宽 {summary.get('band_width_m', '?')}m) —— 下一步【生成动作】")
    except Exception as ex:
        with LOCK:
            aborted = PROC["aborting"]
        if not aborted:
            with LOCK:
                JOB.update(state="error", error=f"规划失败: {ex}")
        log(f"✖ 规划失败: {ex}")


def api_plan_traj(body):
    """按页面参数跑我们的天工3 规划, 产出同事包格式 CSV。"""
    with LOCK:
        if _proc_busy():
            return 409, {"err": f"正在执行 {PROC['kind']}, 请先等待或中止"}
    try:
        dist = float(body.get("dist", PLAN_PARAMS["dist"]))
        pitch = float(body.get("pitch", PLAN_PARAMS["pitch"]))
        waist_rp = float(body.get("waist_rp", PLAN_PARAMS["waist_rp"]))
        yaw = float(body.get("waist_yaw", PLAN_PARAMS["waist_yaw"]))
        width = float(body.get("width", PLAN_PARAMS["width"]))
        h_top = float(body.get("h_top", PLAN_PARAMS["h_top"]))
        angled = bool(int(body.get("angled", 1 if PLAN_PARAMS.get("angled", True) else 0)))
        gun_yaw = float(body.get("gun_yaw", PLAN_PARAMS.get("gun_yaw", 10.0)))
        angle_schedule = str(body.get("angle_schedule",
                                     PLAN_PARAMS.get("angle_schedule", "ramp")) or "ramp")
        spray_angles = str(body.get("spray_angles",
                                   PLAN_PARAMS.get("spray_angles", "90,80,70,60")) or "90,80,70,60")
        joint_safe_deg = float(body.get("joint_safe_deg",
                                        PLAN_PARAMS.get("joint_safe_deg", 5.7)))
    except (TypeError, ValueError):
        return 400, {"err": "规划参数必须是数字"}
    # 与 G1 页/注册表同口径的硬边界; 规划器内部还会再校验一次
    if not 0.65 <= dist <= 0.94:
        return 400, {"err": f"站位离墙 {dist:.2f}m 超出天工3 可用带 [0.65,0.94]m"}
    if waist_rp not in PLAN_WAIST_CHOICES:
        return 400, {"err": f"腰 roll/pitch 限位仅支持 {PLAN_WAIST_CHOICES}, 收到 {waist_rp}°"}
    if yaw not in PLAN_YAW_CHOICES:
        return 400, {"err": f"腰 yaw 限幅仅支持 {PLAN_YAW_CHOICES}, 收到 {yaw}°"}
    if not 0.05 <= pitch <= 0.20:
        return 400, {"err": f"行距 {pitch:.2f}m 超出 [0.05,0.20]m"}
    if not 0.28 <= width <= 0.95:
        return 400, {"err": f"喷涂带宽 {width:.2f}m 超出 [0.28,0.95]m"}
    if not 0.85 <= h_top <= 2.00:
        return 400, {"err": f"最高行 {h_top:.2f}m 超出 [0.85,2.00]m"}
    if angled:
        if not -30.0 <= gun_yaw <= 30.0:
            return 400, {"err": f"枪轴偏航 {gun_yaw:.1f}° 超出 ±30°"}
        if not 0.0 <= joint_safe_deg <= 15.0:
            return 400, {"err": f"关节安全裕量 {joint_safe_deg:.1f}° 超出 [0,15]°"}
        try:
            _angs = [int(float(v)) for v in spray_angles.split(",") if v.strip()]
        except ValueError:
            return 400, {"err": f"可用角度解析失败: {spray_angles!r} (示例 90,80,70,60)"}
        if not _angs or any(v not in (60, 70, 80, 90) for v in _angs):
            return 400, {"err": f"可用角度只支持 60/70/80/90, 收到 {_angs}"}
        if not (angle_schedule in ("ramp", "auto", "bands", "cycle")
                or angle_schedule.startswith("fixed:")):
            return 400, {"err": f"角度排布只支持 ramp/auto/bands/cycle/fixed:NN, "
                                f"收到 {angle_schedule!r}"}
    _all90 = bool(angled and _angs and set(_angs) == {90})
    if not plan_ready():
        return 409, {"err": "规划环境不可用(numpy/scipy/matplotlib 导入失败)—— "
                            f"当前规划解释器: {T3_PLAN_PY}; 可用 env.json 的 "
                            "t3_plan_py 或 G1W_T3_PLAN_PY 指定带科学栈的 Python"}
    ts = _ts()
    plan_dir = os.path.join(T3_PLANS, f"plan_{ts}")
    os.makedirs(plan_dir, exist_ok=True)
    cfg_path = os.path.join(plan_dir, "cfg.json")
    # 点云(可选): 规划时先跑 11_cloud_scan, 用实测墙距/喷涂带/最高行/障碍覆盖 cfg
    cloud_name = str(body.get("cloud") or "").strip()
    cloud_path = ""
    if cloud_name:
        _cp = os.path.join(T3_CLOUD, os.path.basename(cloud_name))
        if not os.path.isfile(_cp):
            return 400, {"err": f"点云不存在: {cloud_name} —— 请重新上传"}
        cloud_path = _cp
    # 无点云时与 G1 页同口径: wall_x = dist(机器人系墙距), u0=0.
    # 带宽以墙面中心 0.455m 为基准居中(不是从 u=0.005 左对齐): 自然优先把
    # 带宽收到 0.44m 时仍喷墙面中段, 不会整条带跑到最左边.
    _u_mid = 0.455
    _u_lo = max(0.005, _u_mid - width / 2.0)
    _u_hi = min(0.905, _u_lo + width)
    if _u_hi - _u_lo < width - 1e-6:
        _u_lo = max(0.005, _u_hi - width)
    cfg = {"robot": "tiangong3", "d_robot": round(dist, 4),
           "wall_x": round(dist, 4), "floor_z": 0.0, "u0": 0.0,
           "stroke_u": [round(_u_lo, 4), round(_u_hi, 4)],
           "h_top": round(h_top, 4), "pitch": round(pitch, 4), "posture": "stand"}
    json.dump(cfg, open(cfg_path, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    csv_name = (f"plan_{ts}_d{dist:.2f}_rp{waist_rp:.0f}_y{yaw:.0f}"
                f"_w{width:.2f}.csv")
    csv_path = os.path.join(T3_TRAJ, csv_name)
    sum_path = os.path.join(plan_dir, "summary.json")
    ws_dir, ws_npz = _t3_ws_paths(waist_rp, dist)
    env_common = {
        "G1W_ROBOT": "tiangong3",
        "G1W_D_ROBOT": f"{dist:.4f}",       # 02 腕平面 = dist-0.40m ±4cm
        "G1W_WAIST_RP": f"{math.radians(waist_rp):.9f}",
        # NN 模型只有 rp25 训练档; 腰限更紧(如 ±8°)时仍用 rp25 模型作种子,
        # 实际关节限位由 G1W_WAIST_RP 精确执行(超限种子会被 batch_ik 钳回).
        "G1W_WAIST_DEG": "25",
        "G1W_WAIST_YAW_MAX": str(int(round(yaw))),
        "G1W_CROUCH_LO": str(T3_CROUCH_LO),
        # 全 90° 时 0.75m 及以下行在 0.54m 带宽会换支; 从 0.85m 起
        # (0.85~1.65m = 0.8m 高)可做到 0 跳变. 斜喷混合角度仍允许 0.55 行.
        "G1W_STAND_HMIN": ("0.85" if (not angled or _all90) else "0"),
        "G1W_IN": ws_dir, "G1W_WS": ws_npz,
        "G1W_CFG": cfg_path,
    }
    if angled:
        env_common.update({
            "G1W_T3_ANGLED": "1",
            "G1W_SPRAY_ANGLES": spray_angles,
            "G1W_GUN_YAW": f"{gun_yaw:.3f}",
            "G1W_ANGLE_SCHEDULE": angle_schedule,
            "G1W_ANGLE_MARGIN": "0.03",
            "G1W_JOINT_SAFE": f"{math.radians(joint_safe_deg):.9f}",
            # 首轮直接用稳定带宽上限: 页面的"喷涂带宽"现在真正控制它.
            # 0.90 -> 0.62(稳定 0.54m); 0.44 -> 0.46(自然优先 0.40m).
            "G1W_WMAX": f"{min(0.62, max(0.30, width + 0.02)):.2f}",
        })
    if T3_URDF:
        env_common["T3_URDF"] = T3_URDF
    with LOCK:
        JOB.update(state="planning", error=None, plan=None, run=None,
                   preflight=None, progress=None)
    params = {"dist": dist, "pitch": pitch, "waist_rp": waist_rp,
              "waist_yaw": yaw, "width": width, "h_top": h_top,
              "angled": bool(angled), "gun_yaw": gun_yaw,
              "angle_schedule": angle_schedule, "spray_angles": spray_angles,
              "joint_safe_deg": joint_safe_deg,
              "cloud": os.path.basename(cloud_path) if cloud_path else None}
    threading.Thread(target=_plan_thread, args=(
        plan_dir, cfg_path, ws_dir, ws_npz, csv_path, sum_path,
        env_common, waist_rp, params, cloud_path), daemon=True).start()
    log(f"规划参数: 站位 {dist:.2f}m · 腰 rp ±{waist_rp:.0f}° / yaw ±{yaw:.0f}° · "
        f"行距 {pitch:.2f}m · 带宽 {width:.2f}m · 最高行 {h_top:.2f}m"
        + (f" · 斜喷 90°优先({spray_angles}, 偏航 {gun_yaw:.0f}°, {angle_schedule})"
           if angled else " · 纯垂直 90°")
        + (f" · 点云 {os.path.basename(cloud_path)}" if cloud_path else " · 无点云(虚拟墙面)")
        + " (规划=我们的 03, 动作/下发=同事部署包)")
    return 200, {"ok": True, "dir": os.path.basename(plan_dir), "csv": csv_name}


def api_generate(body):
    traj = str(body.get("trajectory") or "").strip()
    tp = os.path.join(T3_TRAJ, os.path.basename(traj))
    if not (traj and os.path.isfile(tp)):
        return 400, {"err": f"轨迹不存在: {traj}"}
    if not ros_ready():
        return 409, {"err": "机载 ROS 环境不可用(rclpy/ros2_bridge_msgs 导入失败)—— "
                            "生成需在天工3 算力主机上运行, 或检查 env.json 的 "
                            "t3_ros_setup/t3_python; 点页面【环境】徽章可看详情"}
    try:
        h = float(body.get("stand_height", PARAMS["stand_height"]))
        a = float(body.get("approach_s", PARAMS["approach_s"]))
        r = float(body.get("return_s", PARAMS["return_s"]))
        t = float(body.get("task_ramp_s", PARAMS["task_ramp_s"]))
        m = float(body.get("max_total_s", PARAMS["max_total_s"]))
        mas = float(body.get("max_arm_speed", PARAMS["max_arm_speed"]))
        maa = float(body.get("max_arm_accel", PARAMS["max_arm_accel"]))
        mws = float(body.get("max_waist_speed", PARAMS["max_waist_speed"]))
        mwa = float(body.get("max_waist_accel", PARAMS["max_waist_accel"]))
    except (TypeError, ValueError):
        return 400, {"err": "参数必须是数字"}
    # 与包内脚本同一口径的夹取: 站高硬界 [0.85,1.02], 其余给合理活动范围
    if not 0.85 <= h <= 1.02:
        return 400, {"err": f"站高 {h} 超出 [0.85,1.02] m"}
    a = min(max(a, 5.0), 120.0); r = min(max(r, 5.0), 120.0)
    t = min(max(t, 0.0), 20.0); m = min(max(m, 60.0), 1200.0)
    if not 0.20 <= mas <= 2.00:
        return 400, {"err": f"手臂速度上限 {mas} 超出 [0.20,2.00] rad/s"}
    if not 1.00 <= maa <= 8.00:
        return 400, {"err": f"手臂加速度上限 {maa} 超出 [1.00,8.00] rad/s²"}
    if not 0.20 <= mws <= 1.50:
        return 400, {"err": f"腰速度上限 {mws} 超出 [0.20,1.50] rad/s"}
    if not 1.00 <= mwa <= 6.00:
        return 400, {"err": f"腰加速度上限 {mwa} 超出 [1.00,6.00] rad/s²"}
    run_dir = os.path.join(T3_RUNS, f"gen_{_ts()}")
    # 注意: make_live_100_action.py 要求输出目录预先不存在, 这里不能 mkdir

    def on_ok(_):
        action = os.path.join(run_dir, "stand_waist3axis_right_arm_100_percent.json")
        mani = _read_json(os.path.join(run_dir, "manifest.json")) or {}
        mrec = mani.get("metrics", {}) if isinstance(mani, dict) else {}
        with LOCK:
            JOB.update(run={"dir": run_dir, "action": action,
                            "generated_at": _ts(),
                            "source_csv": os.path.basename(tp),
                            "manifest": mrec},
                       preflight=None, progress=None)
        console_update(run_dir, generated_at=_ts(), source_csv=os.path.basename(tp))
        log(f"动作就绪: {os.path.basename(run_dir)} "
            f"(时长 {mrec.get('duration_s', '?')}s / "
            f"{mrec.get('step_count', '?')} 步) —— 下一步【预检】")

    with LOCK:
        if _proc_busy():
            return 409, {"err": f"正在执行 {PROC['kind']}, 请先等待或中止"}
        JOB.update(state="generating", error=None, preflight=None, progress=None)
    threading.Thread(target=_run_stage, args=(
        "generate", "make_live_100_action.py",
        ["--trajectory-csv", tp, "--output-dir", run_dir,
         "--stand-height", f"{h:.3f}", "--approach-s", f"{a:.1f}",
         "--return-s", f"{r:.1f}", "--task-ramp-s", f"{t:.1f}",
         "--max-total-duration-s", f"{m:.0f}",
         "--max-arm-speed", f"{mas:.2f}", "--max-arm-acceleration", f"{maa:.2f}",
         "--max-waist-speed", f"{mws:.2f}", "--max-waist-acceleration", f"{mwa:.2f}"],
        on_ok, "generated"), daemon=True).start()
    log("采集实机站姿并生成 100% 动作(机器人保持站立静止, 遥控器回中)…")
    return 200, {"ok": True, "run_dir": os.path.basename(run_dir)}


def _load_run(run_dir_name):
    d = os.path.realpath(os.path.join(T3_RUNS, os.path.basename(run_dir_name)))
    root = os.path.realpath(T3_RUNS)
    action = os.path.join(d, "stand_waist3axis_right_arm_100_percent.json")
    if not (d.startswith(root + os.sep) and os.path.isfile(action)):
        return None, None
    return d, action


def api_select_run(body):
    d, action = _load_run(str(body.get("dir") or ""))
    if not d:
        return 400, {"err": "run 不存在或没有动作文件"}
    rec = run_record(d)
    with LOCK:
        if _proc_busy():
            return 409, {"err": f"正在执行 {PROC['kind']}"}
        JOB.update(run={"dir": d, "action": action,
                        "generated_at": rec.get("generated_at"),
                        "source_csv": rec.get("source_csv"),
                        "manifest": (_read_json(os.path.join(d, "manifest.json")) or {})
                        .get("metrics", {})},
                   preflight=None, state="generated",
                   error=None, progress=None)
    log(f"已选中动作 {os.path.basename(d)}"
        + (" —— 该动作此前预检通过, 但执行前请重新预检" if rec.get("preflight") else ""))
    return 200, {"ok": True}


def api_preflight():
    with LOCK:
        if _proc_busy():
            return 409, {"err": f"正在执行 {PROC['kind']}"}
        run = JOB.get("run")
    if not run or not os.path.isfile(run["action"]):
        return 400, {"err": "没有选中的动作 —— 先【生成动作】或从历史选中一条"}
    if not ros_ready():
        return 409, {"err": "机载 ROS 环境不可用 —— 预检需连接机器人反馈(见【环境】徽章)"}
    d = run["dir"]

    def on_ok(last_json):
        info = None
        if last_json:
            try:
                info = json.loads(last_json)
            except Exception:
                pass
        pf = {"ok": True, "at": time.time(), "rc": 0,
              "run": d, "action_mtime": os.path.getmtime(run["action"]),
              "note": "Preflight passed", "info": info}
        with LOCK:
            JOB["preflight"] = pf
        console_update(d, preflight=pf)

    with LOCK:
        JOB.update(state="preflight", error=None, progress=None)
    threading.Thread(target=_run_stage, args=(
        "preflight", "play_stand_arm_json.py",
        [run["action"], "--check-only"], on_ok, "ready"), daemon=True).start()
    return 200, {"ok": True}


def api_execute(body):
    with LOCK:
        if _proc_busy():
            return 409, {"err": f"正在执行 {PROC['kind']}"}
        run, pf, state = JOB.get("run"), JOB.get("preflight"), JOB.get("state")
    if not run or not os.path.isfile(run["action"]):
        return 400, {"err": "没有选中的动作"}
    if state != "ready" or not (pf and pf.get("ok")):
        return 409, {"err": "必须先【预检】通过才能执行(包内约定: 执行前即时预检)"}
    if pf.get("run") != run["dir"] or \
            pf.get("action_mtime") != os.path.getmtime(run["action"]):
        return 409, {"err": "预检不是针对当前动作 —— 请重新预检"}
    if not ros_ready():
        return 409, {"err": "机载 ROS 环境不可用(见【环境】徽章)"}
    if not body.get("confirm"):
        return 400, {"err": "请先勾选安全确认(净空/实体急停/监护/喷料关闭)"}
    d = run["dir"]
    log("★★ 开始执行 100% 站立动作 —— 页面【中止】只停指令流, 不是物理急停")

    def on_ok(last_json):
        console_update(d, executions=(run_record(d).get("executions") or [])
                       + [{"at": time.time(), "rc": 0, "ok": True}])
        with LOCK:
            JOB["preflight"] = None     # 执行过一次后预检作废, 再执行必须重预检

    threading.Thread(target=_run_stage, args=(
        "execute", "play_stand_arm_json.py",
        [run["action"], "--execute"], on_ok, "done"), daemon=True).start()
    with LOCK:
        JOB.update(state="executing", error=None)
    return 200, {"ok": True}


def api_abort():
    with LOCK:
        p, kind = PROC["p"], PROC["kind"]
        PROC["aborting"] = True      # 收尾线程据此不把 aborted 改写成 error
    if not (p and p.poll() is None):
        with LOCK:
            PROC["aborting"] = False
        return 200, {"ok": False, "note": "当前没有在跑的进程"}
    log("◆ 页面中止: SIGINT → 播放器(停止指令流)… ⚠ 终端中止不是物理急停, "
        "如机器人仍在运动请立即按实体急停!")
    try:
        p.send_signal(signal.SIGINT)
    except Exception:
        pass
    try:
        p.wait(timeout=8)
    except subprocess.TimeoutExpired:
        log("进程 8s 未退出, SIGKILL 强杀")
        p.kill()
        try:
            p.wait(timeout=3)
        except Exception:
            pass
    with LOCK:
        PROC.update(p=None, kind=None)
        # 我们主动终止的一律归为 aborted(无论收尾线程谁先到)
        JOB.update(state="aborted", error=None)
        run = JOB.get("run")
    if kind == "execute" and run:
        console_update(run["dir"], executions=(run_record(run["dir"]).get("executions") or [])
                       + [{"at": time.time(), "rc": 130, "ok": False, "aborted": True}])
        with LOCK:
            JOB["preflight"] = None
    return 200, {"ok": True}


# ---------------------------------------------------------------- 上传
def save_upload(raw, filename):
    fn = os.path.basename(filename or "trajectory.csv")
    if not fn.lower().endswith(".csv"):
        return None, "只接受 .csv 轨迹文件"
    dst = os.path.join(T3_TRAJ, f"{_ts()}_{fn}")
    open(dst, "wb").write(raw)
    try:
        s = traj_summary(dst)          # action_math.load_task 全量校验列名/时序/有限值
    except Exception as ex:
        os.remove(dst)
        return None, f"轨迹不合规(需包内格式 time_s+腰3+右臂7): {ex}"
    _RUNS_CACHE["at"] = 0.0
    return {"name": os.path.basename(dst),
            "summary": f"{s['rows']} 点 / {s['duration_s']}s / "
                       f"腰yaw{s['waist_yaw']}"}, None


def save_cloud(raw, filename):
    """上传点云(机器人系 x前 y左 z上, 单位m): 只存文件, 规划时跑 11 解析。"""
    fn = os.path.basename(filename or "cloud.ply")
    ext = os.path.splitext(fn)[1].lower()
    if ext not in (".ply", ".pcd", ".npy", ".txt", ".csv"):
        return None, "只接受点云 .ply/.pcd/.npy/.txt/.csv"
    if len(raw) < 1024:
        return None, "点云文件过小(<1KB)"
    dst = os.path.join(T3_CLOUD, f"{_ts()}_{fn}")
    open(dst, "wb").write(raw)
    return {"name": os.path.basename(dst),
            "size_kb": round(len(raw) / 1024, 1),
            "path": dst}, None


# ---------------------------------------------------------------- HTTP
class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            self._send(200, PAGE_HTML.encode(), "text/html; charset=utf-8")
        elif u.path == "/api/status":
            with LOCK:
                st = dict(state=JOB["state"], error=JOB["error"],
                          plan=JOB["plan"], run=JOB["run"],
                          preflight=JOB["preflight"],
                          progress=JOB["progress"], proc=PROC["kind"])
                st["log"] = JOB["log"][-40:]
            st["runs"] = list_runs()
            self._send(200, st)
        elif u.path == "/api/init":
            self._send(200, dict(
                vendor=VENDOR_TAG, params=PARAMS, plan_params=PLAN_PARAMS,
                plan_choices=dict(waist=PLAN_WAIST_CHOICES,
                                  yaw=PLAN_YAW_CHOICES),
                health=health_async(), trajectories=list_trajectories(),
                runs=list_runs(), py=T3_PY, plan_py=T3_PLAN_PY,
                ros_setup=T3_ROS_SETUP,
                model_url="/model/tiangong3_hand.urdf",
                model_ok=bool(T3_MODEL_DIR and os.path.isdir(T3_MODEL_DIR))))
        elif u.path.startswith("/static/"):     # three.js / URDF 加载器
            self._file(os.path.join(STATIC, u.path[8:]), STATIC)
        elif u.path.startswith("/model/"):      # 天工3 URDF + meshes(白名单 model_dir)
            self._file(os.path.join(T3_MODEL_DIR, u.path[7:]), T3_MODEL_DIR)
        elif u.path.startswith("/run/"):        # run 目录文件(动作/manifest/console)
            self._file(os.path.join(T3_RUNS, u.path[5:]))
        elif u.path.startswith("/traj/"):       # 轨迹库文件(下载)
            self._file(os.path.join(T3_TRAJ, u.path[6:]))
        elif u.path.startswith("/plan/"):       # 规划产物(cfg/图/npz/mp4)
            self._file(os.path.join(T3_PLANS, u.path[6:]))
        else:
            self._send(404, {"err": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        if u.path == "/api/upload":
            if n > MAX_UPLOAD_BYTES:
                self.close_connection = True
                return self._send(413, {"err": "文件过大"})
            fn, raw = self._multipart(n)
            if not fn:
                return self._send(400, {"err": "未解析到文件"})
            rec, err = save_upload(raw, fn)
            if err:
                return self._send(400, {"err": err})
            log(f"轨迹已上传: {rec['name']} ({rec['summary']})")
            return self._send(200, rec)
        if u.path == "/api/upload_cloud":
            if n > MAX_UPLOAD_BYTES:
                self.close_connection = True
                return self._send(413, {"err": "文件过大"})
            fn, raw = self._multipart(n)
            if not fn:
                return self._send(400, {"err": "未解析到文件"})
            rec, err = save_cloud(raw, fn)
            if err:
                return self._send(400, {"err": err})
            log(f"点云已上传: {rec['name']} ({rec['size_kb']}KB) —— "
                f"规划时先跑 11_cloud_scan")
            return self._send(200, rec)
        try:
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        except Exception:
            return self._send(400, {"err": "请求体不是合法 JSON"})
        if u.path == "/api/plan_traj":
            c, r = api_plan_traj(body)
        elif u.path == "/api/generate":
            c, r = api_generate(body)
        elif u.path == "/api/select_run":
            c, r = api_select_run(body)
        elif u.path == "/api/preflight":
            c, r = api_preflight()
        elif u.path == "/api/execute":
            c, r = api_execute(body)
        elif u.path == "/api/abort":
            c, r = api_abort()
        elif u.path == "/api/health":
            threading.Thread(target=_probe, args=(True,), daemon=True).start()
            c, r = 200, {"ok": True}
        else:
            c, r = 404, {"err": "not found"}
        self._send(c, r)

    def _multipart(self, n):
        ctype = self.headers.get("Content-Type", "")
        raw = self.rfile.read(n)
        if "boundary=" not in ctype:
            return None, raw
        bnd = ctype.split("boundary=")[1].encode()
        for part in raw.split(bnd):
            if b"filename=" in part:
                head, _, data = part.partition(b"\r\n\r\n")
                fn = head.split(b"filename=")[1].split(b'"')[1].decode()
                return fn, data.rsplit(b"\r\n", 1)[0]
        return None, raw

    def _file(self, p, base=None):
        rp = os.path.realpath(p)
        roots = (base,) if base else (T3_RUNS, T3_TRAJ, T3_PLANS)
        for b in roots:
            if not b:
                continue
            rb = os.path.realpath(b)
            if rp == rb or rp.startswith(rb + os.sep):
                break
        else:
            return self._send(403, {"err": "forbidden"})
        if not os.path.isfile(rp):
            return self._send(404, {"err": "no file"})
        ct = {".json": "application/json", ".csv": "text/csv",
              ".txt": "text/plain", ".png": "image/png",
              ".jpg": "image/jpeg", ".mp4": "video/mp4",
              ".js": "application/javascript", ".urdf": "application/xml",
              ".stl": "model/stl", ".npz": "application/octet-stream"}.get(
                  os.path.splitext(rp)[1].lower(), "application/octet-stream")
        self._send(200, open(rp, "rb").read(), ct)


# ---------------------------------------------------------------- 页面
PAGE_HTML = """<!doctype html><html><head><meta charset=utf-8>
<title>天工3 站姿喷涂控制台</title>
<style>
:root{--bg0:#0a0b10;--bg1:#101218;--bg2:#161923;--line:#23252e;--line2:#34374a;
--text:#f2f4f8;--text2:#a9b1bf;--text3:#6e7687;--brand:#0070f3;--brand2:#0060d0;
--violet:#5e6ad2;--teal:#14b8a6;--ok:#29d391;--warn:#f5a623;--err:#e5484d;
--ease:cubic-bezier(.2,.8,.2,1)}
*{box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
margin:0;background:var(--bg0);color:var(--text);font-size:14px;line-height:1.55;
-webkit-font-smoothing:antialiased}
body::before{content:"";position:fixed;inset:-30%;z-index:-2;pointer-events:none;
background:radial-gradient(26% 22% at 16% 12%,rgba(0,112,243,.14),rgba(0,112,243,0) 70%),
radial-gradient(24% 24% at 86% 14%,rgba(94,106,210,.12),rgba(94,106,210,0) 70%),
radial-gradient(24% 26% at 74% 88%,rgba(20,184,166,.08),rgba(20,184,166,0) 70%)}
header{padding:8px 22px;min-height:52px;display:flex;gap:14px;align-items:center;flex-wrap:wrap;
background:rgba(10,10,12,.7);backdrop-filter:blur(10px);
border-bottom:1px solid var(--line);position:sticky;top:0;z-index:10}
h1{font-size:16.5px;font-weight:700;margin:0;letter-spacing:.3px;
background:linear-gradient(90deg,#e8f0ff,#8ec2ff,var(--violet),#7ee8d0,#e8f0ff);
background-size:200% 100%;-webkit-background-clip:text;background-clip:text;
color:transparent;animation:tf 7s linear infinite}
@keyframes tf{from{background-position:0% 50%}to{background-position:200% 50%}}
.branddot{width:8px;height:8px;border-radius:99px;background:var(--brand);box-shadow:0 0 10px var(--brand)}
.badge{display:inline-flex;align-items:center;gap:5px;padding:3px 10px;border-radius:99px;
font-size:11.5px;background:rgba(255,255,255,.05);color:var(--text2);
border:1px solid var(--line);cursor:default}
.badge b{font-weight:600}
.badge.ok{color:#0b1510;background:var(--ok);border-color:transparent}
.badge.bad{color:#fff;background:var(--err);border-color:transparent}
.badge.warn{color:#1a1206;background:var(--warn);border-color:transparent}
header a{color:var(--text2);font-size:12.5px;text-decoration:none;border:1px solid var(--line);
padding:4px 10px;border-radius:8px}
header a:hover{color:var(--text);border-color:var(--line2)}
#steps{display:flex;gap:26px;padding:12px 24px 0;max-width:1280px;margin:0 auto;width:100%}
.step{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--text3)}
.step+.step::before{content:"";width:30px;height:2px;margin-right:12px;border-radius:2px;
background:rgba(255,255,255,.14)}
.step .dot{width:10px;height:10px;border-radius:99px;background:#232326}
.step.active{color:var(--warn)} .step.active .dot{background:var(--warn);animation:pl 1.2s infinite}
.step.done{color:var(--ok)} .step.done .dot{background:var(--ok)}
@keyframes pl{50%{opacity:.35}}
main{display:grid;grid-template-columns:340px 1fr;gap:16px;padding:14px 22px 28px;
max-width:1280px;margin:auto;align-items:start}
aside{position:sticky;top:14px}
.modelcard{height:calc(100vh - 90px);display:flex;flex-direction:column}
.rightgrid{display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start}
.rightgrid .span2{grid-column:1/-1}
.seg{display:flex;gap:6px;margin:9px 0 2px}
.seg button{width:auto;flex:1;margin:0;padding:6px 8px;font-size:12px;font-weight:600;
background:var(--bg2);border:1px solid var(--line);color:var(--text2)}
.seg button.on{background:rgba(0,112,243,.18);border-color:rgba(0,112,243,.6);color:#8ec2ff}
.card{position:relative;background:rgba(19,21,30,.62);border:1px solid rgba(255,255,255,.085);
border-radius:16px;padding:18px;box-shadow:0 12px 40px rgba(0,0,0,.45)}
.card-title{display:flex;align-items:center;gap:8px;font-size:14px;font-weight:650}
.card-title .ticon{width:7px;height:7px;border-radius:99px;background:var(--brand);
box-shadow:0 0 12px var(--brand);animation:pl 2.4s infinite}
label{display:block;margin:10px 0 4px;font-size:12.5px;color:var(--text2)}
input,select{width:100%;padding:8px 10px;background:var(--bg2);border:1px solid var(--line);
border-radius:8px;color:var(--text);font-size:13px}
input:focus,select:focus{outline:0;border-color:var(--brand);box-shadow:0 0 0 3px rgba(0,112,243,.18)}
button{width:100%;margin-top:10px;padding:11px;border:0;border-radius:8px;font-size:14.5px;
font-weight:600;cursor:pointer;color:#fff;transition:transform .15s var(--ease),filter .15s}
button:disabled{background:#1a1d22 !important;color:#5b6b7e !important;cursor:not-allowed !important;
box-shadow:none !important;filter:none !important}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.hint{font-size:12px;color:var(--text3);margin-top:8px;line-height:1.6}
.summary{margin-top:10px;padding:10px 12px;border-radius:10px;background:var(--bg2);
border:1px solid var(--line);font-size:12.5px;color:var(--text2);white-space:pre-wrap}
.sec2{font-size:12px;color:var(--text3);margin:12px 0 2px;letter-spacing:.3px}
/* 左侧 3D 模型(URDF): 与 G1 工作站同款 */
#rview{position:relative;margin-top:8px;border:1px solid var(--line);border-radius:10px;
background:linear-gradient(#151821,#0b0d12);flex:1;min-height:380px;overflow:hidden}
#rcanvas{width:100%;height:100%;display:block}
#rhint{position:absolute;left:10px;bottom:8px;font-size:11.5px;color:var(--text3)}
/* 右下图格 + 灯箱(可缩放/平移/关闭) */
.figgrid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px}
.figcell{border-radius:10px;overflow:hidden;background:#fff;border:1px solid var(--line);
cursor:zoom-in;position:relative;transition:transform .18s var(--ease),border-color .18s}
.figcell:hover{transform:translateY(-3px);border-color:rgba(0,112,243,.55)}
.figcell img{width:100%;height:240px;object-fit:contain;display:block;background:#fff}
.figcell .figcap{font-size:12px;color:var(--text2);padding:7px 10px;text-align:center;
background:var(--bg2);border-top:1px solid var(--line)}
#lightbox{display:none;position:fixed;inset:0;z-index:300;background:rgba(3,4,7,.9);
backdrop-filter:blur(6px);align-items:center;justify-content:center;overflow:hidden}
#lightbox img{max-width:94vw;max-height:92vh;border-radius:8px;cursor:grab;
touch-action:none;user-select:none;transition:transform .04s linear}
#lbClose{position:fixed;top:14px;right:18px;width:46px;height:46px;border-radius:50%;
background:rgba(255,255,255,.14);color:#fff;font-size:28px;line-height:1;border:1px solid
rgba(255,255,255,.28);cursor:pointer;z-index:301;padding:0;margin:0}
#lbClose:hover{background:rgba(229,72,77,.9)}
#lbHint{position:fixed;bottom:14px;left:50%;transform:translateX(-50%);font-size:12px;
color:#c9d1de;background:rgba(0,0,0,.5);padding:6px 14px;border-radius:99px;z-index:301}
#bPlan{background:linear-gradient(180deg,#7c5cff,#5b3fd6);box-shadow:0 4px 18px rgba(94,106,210,.4)}
#bGen{background:linear-gradient(180deg,#1478f8,#0060d0);box-shadow:0 4px 18px rgba(0,112,243,.4)}
#bPre{background:linear-gradient(180deg,#14b8c4,#0e7490)}
#bExec{background:linear-gradient(180deg,#34e39b,#0fa968);box-shadow:0 6px 26px rgba(41,211,145,.4)}
.chk{display:flex;align-items:flex-start;gap:8px;margin:12px 0 0;font-size:12.5px;
color:var(--text2);cursor:pointer;line-height:1.5}
.chk input{width:auto;margin-top:2px}
#abort{position:fixed;top:10px;right:18px;z-index:100;width:auto;padding:12px 22px;margin:0;
font-size:15px;font-weight:800;letter-spacing:1px;
background:linear-gradient(180deg,#ff4d4d,#c81e1e);border:2px solid #ff8080;border-radius:10px;
box-shadow:0 6px 28px rgba(229,72,77,.6)}
#abort:hover{filter:brightness(1.12)}
#state{font-size:13px;font-weight:700;padding:6px 14px;border-radius:8px;display:inline-block}
#state.run{background:rgba(0,112,243,.18);color:#8ec2ff}
#state.ok{background:rgba(41,211,145,.15);color:#5ce0b0}
#state.bad{background:rgba(229,72,77,.15);color:#ff9a9e}
#state.warn{background:rgba(245,166,35,.15);color:#ffca6d}
#pbar{height:10px;border-radius:99px;background:var(--bg2);border:1px solid var(--line);
overflow:hidden;margin-top:12px}
#pfill{height:100%;width:0%;border-radius:99px;
background:linear-gradient(90deg,var(--brand),var(--teal));transition:width .5s}
#ptext{font-size:12px;color:var(--text3);margin-top:6px}
#loglog{max-height:430px;overflow-y:auto;scrollbar-width:thin;white-space:pre-wrap;
word-break:break-all;font-size:12px;font-family:ui-monospace,Menlo,Consolas,monospace;
color:var(--text2);background:var(--bg1);border:1px solid var(--line);
border-radius:10px;padding:10px 12px}
#runs{display:flex;flex-direction:column;gap:6px}
.runrow{display:flex;justify-content:space-between;gap:10px;align-items:center;
padding:8px 12px;border:1px solid var(--line);border-radius:10px;cursor:pointer;font-size:12.5px}
.runrow:hover{border-color:var(--line2)}
.runrow.sel{border-color:var(--brand);box-shadow:0 0 0 2px rgba(0,112,243,.25)}
.runrow .meta{color:var(--text3);font-size:11.5px}
.runrow .tag{flex-shrink:0;font-size:11px;padding:2px 8px;border-radius:6px;
background:rgba(255,255,255,.06);color:var(--text3)}
.tag.ok{background:rgba(41,211,145,.2);color:#5ce0b0}
.tag.bad{background:rgba(229,72,77,.2);color:#ff9a9e}
.tag.run{background:rgba(0,112,243,.2);color:#8ec2ff}
@media(max-width:1100px){.rightgrid{grid-template-columns:1fr}}
@media(max-width:960px){main{grid-template-columns:1fr}aside{position:static}
.modelcard{height:auto}#rview{height:420px;flex:none}}

/* ---- v2 视觉整理: 更大的留白、卡片层级、步骤胶囊 ---- */
body{background:radial-gradient(70% 42% at 50% -8%,rgba(59,130,246,.12),rgba(59,130,246,0) 62%),var(--bg0)}
header{min-height:58px;padding:10px 24px;background:rgba(7,10,16,.82);backdrop-filter:blur(14px)}
h1{background:none;color:#f3f7ff;-webkit-text-fill-color:#f3f7ff;animation:none;font-size:17px;letter-spacing:.2px}
.badge{padding:4px 11px;font-size:11px;border-radius:99px}
#steps{max-width:1320px;padding:15px 26px 2px;gap:8px;flex-wrap:wrap}
.step{padding:6px 12px;border-radius:99px;background:rgba(255,255,255,.025);
border:1px solid rgba(255,255,255,.07);font-size:11.5px}
.step+.step::before{display:none}
.step.active{background:rgba(59,130,246,.12);border-color:rgba(59,130,246,.5);color:#9cc3ff}
.step.done{background:rgba(34,197,94,.10);border-color:rgba(34,197,94,.35)}
main{grid-template-columns:372px 1fr;gap:18px;padding:16px 24px 36px;max-width:1320px}
.card{padding:20px 20px 18px;border-radius:18px;
background:linear-gradient(180deg,rgba(18,24,35,.94),rgba(11,15,22,.96));
border:1px solid rgba(255,255,255,.075);box-shadow:0 18px 50px rgba(0,0,0,.42)}
.card:hover{border-color:rgba(255,255,255,.13)}
.card-title{font-size:13.5px;letter-spacing:.25px;padding-bottom:12px;margin-bottom:2px;
border-bottom:1px solid rgba(255,255,255,.055)}
label{font-size:12px;margin:12px 0 6px}
input,select{padding:9px 11px;border-radius:10px;background:#090e16;
border:1px solid rgba(255,255,255,.09);font-size:12.5px}
button{border-radius:11px;padding:12px;font-size:14px;letter-spacing:.25px}
#bPlan{background:linear-gradient(180deg,#4f8cff,#2563eb);box-shadow:0 8px 24px rgba(37,99,235,.35)}
#bGen{background:linear-gradient(180deg,#2dd4bf,#0d9488);box-shadow:0 8px 22px rgba(13,148,136,.28)}
#bPre{background:linear-gradient(180deg,#38bdf8,#0284c7)}
#bExec{background:linear-gradient(180deg,#34d399,#059669);box-shadow:0 8px 24px rgba(5,150,105,.30)}
.summary{background:rgba(255,255,255,.032);border:1px solid rgba(255,255,255,.06);
border-radius:12px;font-size:12px;line-height:1.75;color:#b8c4d6}
.hint{font-size:11.5px;line-height:1.7}
.sec2{font-size:10.5px;letter-spacing:.7px;color:#718198}
.modelcard{height:calc(100vh - 108px)}
#rview{background:radial-gradient(120% 95% at 50% 0%,#151d2a,#070a10 72%);border-radius:12px}
.seg button{padding:7px 10px;border-radius:9px;font-size:11.5px}
#state{font-size:12.5px;padding:7px 14px;border-radius:99px}
#state.run{background:rgba(59,130,246,.15);color:#93c5fd}
#state.ok{background:rgba(34,197,94,.14);color:#6ee7a8}
#state.warn{background:rgba(245,158,11,.14);color:#fbbf24}
#state.bad{background:rgba(239,68,68,.14);color:#fca5a5}
#pbar{height:6px;background:#080c13}
#loglog{max-height:300px;background:#070b11;border-radius:12px;font-size:11.5px;line-height:1.7}
.figcell{border-radius:12px}
.figcell img{height:250px}
.runrow{border-radius:12px;padding:10px 12px}
.runrow.sel{border-color:rgba(59,130,246,.6);box-shadow:0 0 0 3px rgba(59,130,246,.15)}
</style></head><body>
<header>
 <span class=branddot></span><h1>天工3 站姿喷涂控制台 · 腰三轴+右臂</h1>
 <span class=badge id=bVendor>部署包 v2.0</span>
 <span class="badge warn" id=bRos title="">ROS 环境</span>
 <span class="badge warn" id=bPlanEnv title="">规划环境</span>
 <span class="badge warn" id=bVerify title="">转换器自检</span>
 <a id=g1link href="http://127.0.0.1:8090">G1 工作站 →</a>
 <button id=abort style="display:block">■ 中 止</button>
</header>
<div id=steps>
 <span class=step id=st1>① 点云</span><span class=step id=st2>② 生成轨迹</span>
 <span class=step id=st3>③ 生成动作</span><span class=step id=st4>④ 执行动作</span>
</div>
<main>
 <aside>
  <div class="card modelcard">
   <div class=card-title><span class=ticon></span>机器人模型 · 天工3（手中心）</div>
   <div class=seg>
    <button id=vWhole type=button class=on>整机</button>
    <button id=vArm type=button>右臂</button>
   </div>
   <div id=rview><canvas id=rcanvas></canvas>
    <div id=rhint>3D 模型: 拖动旋转 / 滚轮缩放</div></div>
   <div class=hint style="margin-top:8px">不带喷枪的整机 URDF，工具基准点为手中心（腕心）；
   点【右臂】可切到腕部近景。</div>
  </div>
 </aside>
 <section class=rightgrid>
  <div class="card span2">
   <div class=card-title><span class=ticon></span>状态</div>
   <span id=state class=warn>待机</span>
   <span class=badge id=procBadge style="margin-left:8px">无进程</span>
   <div id=pbar><div id=pfill></div></div>
   <div id=ptext>—</div>
   <div class=summary id=errBox style="display:none"></div>
  </div>
  <div class=card>
   <div class=card-title><span class=ticon></span>① 点云输入</div>
   <label>点云文件 · PLY / PCD / NPY / TXT / CSV</label>
   <input type=file id=cloudfile accept=".ply,.pcd,.npy,.txt,.csv">
   <div class=summary id=cloudInfo>未上传 —— 将按站位距离生成虚拟墙面</div>
   <div class=hint>上传后【② 生成轨迹】会先跑 11_cloud_scan: 拟合墙距、喷涂带、
   最高行与凸出障碍, 再用实测墙面生成之字轨迹。不传点云也能用虚拟墙面规划。</div>
  </div>
  <div class=card>
   <div class=card-title><span class=ticon></span>② 生成轨迹</div>
   <div class=sec2>规划参数 · 我们的 03 天工3 运动学</div>
   <div class=row2>
    <div><label>站位离墙 m</label><input id=p_dist type=number step=0.01 value=0.90></div>
    <div><label>行距 m</label><input id=p_pitch type=number step=0.01 value=0.10></div>
   </div>
   <div class=row2>
    <div><label>腰 roll/pitch 限位</label><select id=p_waist></select></div>
    <div><label>腰 yaw 限幅</label><select id=p_yaw></select></div>
   </div>
   <div class=row2>
    <div><label>斜喷模式</label><select id=p_angled>
     <option value=1>90°优先 · 必要时降 80/70/60</option>
     <option value=0>纯垂直 90°</option></select></div>
    <div><label>枪轴偏航 °</label><input id=p_gunyaw type=number step=1 value=10></div>
   </div>
   <div class=row2>
    <div><label>角度排布</label><select id=p_angsched>
     <option value=ramp>逐行升档(60→70→80→90)</option>
     <option value=auto>每行取最大可行角</option></select></div>
    <div><label>可用角度</label><input id=p_angles type=text value="90,80,70,60"></div>
   </div>
   <div class=row2>
    <div><label>关节安全裕量 °</label><input id=p_jsafe type=number step=0.5 value=5.7></div>
    <div class=hint style="align-self:end;margin:0 0 8px">两端各收, 不贴文档限位</div>
   </div>
   <div class=row2>
    <div><label>喷涂带宽 m</label><input id=p_width type=number step=0.01 value=0.70></div>
    <div><label>最高行 m</label><input id=p_htop type=number step=0.05 value=1.95></div>
   </div>
   <div class=row2>
    <button id=bNatural type=button>上臂最自然（0.54m / 1.95m）</button>
    <button id=bSmall type=button>小范围（0.40m / 1.65m）</button>
   </div>
   <button id=bPlan>② 生成天工3 之字轨迹</button>
   <div class=summary id=planInfo>—</div>
   <div class=hint>规划用我们的 03(站位/腰限/行距/带宽/最高行)，输出直接是部署包格式
   (time_s + 腰3 + 右臂7)；手上的动作姿态、限速/限位和下发格式仍由同事转换器负责。</div>
   <div class=sec2>已有轨迹 · 规划产物 / 上传 / 包内默认</div>
   <select id=traj></select>
   <input type=file id=trajfile accept=".csv" style="margin-top:8px">
   <div class=summary id=trajInfo>—</div>
  </div>
  <div class=card>
   <div class=card-title><span class=ticon></span>③ 生成动作</div>
   <div class=row2>
    <div><label>站高 m</label><input id=stand_height type=number step=0.01 value=0.98></div>
    <div><label>总时长上限 s</label><input id=max_total_s type=number step=10 value=380></div>
   </div>
   <div class=row2>
    <div><label>进入过渡 s</label><input id=approach_s type=number step=1 value=25></div>
    <div><label>返回过渡 s</label><input id=return_s type=number step=1 value=25></div>
   </div>
   <div class=row2>
    <div><label>任务缓升缓降 s</label><input id=task_ramp_s type=number step=0.5 value=3></div>
    <div class=hint style="align-self:end;margin:0 0 8px">任务段首尾速度缓升缓降(包内默认 3s)</div>
   </div>
   <div class=row2>
    <div><label>手臂速度上限 rad/s</label><input id=max_arm_speed type=number step=0.05 value=0.90></div>
    <div><label>手臂加速度上限 rad/s²</label><input id=max_arm_accel type=number step=0.5 value=4.0></div>
   </div>
   <div class=row2>
    <div><label>腰速度上限 rad/s</label><input id=max_waist_speed type=number step=0.05 value=0.50></div>
    <div><label>腰加速度上限 rad/s²</label><input id=max_waist_accel type=number step=0.5 value=2.5></div>
   </div>
   <div class=hint>手臂速度 0.9 是任务段时长的主要约束：调到 1.2 可明显缩短。
   首次实机建议先用默认值，确认无跟踪中止后再提速。</div>
   <button id=bGen>③ 采集 + 生成 100% 动作</button>
   <div class="summary" id=genWhy style="display:none"></div>
   <div class=hint>生成时机器人保持正常站立高度、遥控器回中、无其他节点改变站高/腰姿。
   生成器只读反馈写文件, 不发任何控制指令。</div>
  </div>
  <div class=card>
   <div class=card-title><span class=ticon></span>④ 预检 → 执行动作</div>
   <label>动作(历史)</label><select id=runsel></select>
   <div class=summary id=runInfo>—</div>
   <button id=bPre>预检 · 只校验不发布</button>
   <label class=chk><input type=checkbox id=confirm>
    已确认: 周围净空 / 实体急停有效且在手边 / 现场有人监护 / 喷料已关闭</label>
   <button id=bExec>执行站立 100% 动作</button>
   <div class=hint>播放器只发 /hric/robot/stand_cmd + /arm/cmd; 不控制喷枪(CSV 的
   spray_on 仅供参考)。电机错误码 / 反馈超时 / 跟踪超差会自动中止。<b>页面【中止】
   只停指令流, 不是物理急停。</b></div>
  </div>
  <div class="card span2">
   <div class=card-title><span class=ticon></span>日志</div>
   <div id=loglog></div>
  </div>
  <div class="card span2">
   <div class=card-title><span class=ticon></span>规划图</div>
   <div id=figEmpty class=hint>规划完成后在这里显示墙面走线图 / 机器人轨迹图；
   点图可放大(滚轮缩放 · 拖动平移 · ×/Esc 关闭)。</div>
   <div class=figgrid id=figgrid style="display:none">
    <div class=figcell onclick="showLb($('figWall').src)"><img id=figWall alt="墙面之字形">
     <div class=figcap>墙面之字形</div></div>
    <div class=figcell onclick="showLb($('figRobot').src)"><img id=figRobot alt="腕心轨迹与指向">
     <div class=figcap>腕心轨迹与指向</div></div>
   </div>
  </div>
  <div class="card span2">
   <div class=card-title><span class=ticon></span>动作历史</div>
   <div id=runs></div>
  </div>
 </section>
</main>
<script src="/static/three.min.js"></script>
<script src="/static/STLLoader.js"></script>
<script src="/static/URDFLoader.min.js"></script>
<script src="/static/OrbitControls.js"></script>
<script>
const $=id=>document.getElementById(id);
let INIT=null,ST=null,selTraj=null,selRun=null,selCloud=null,initBusy=false,planInitDone=false;
const STATE={idle:['待机','warn'],planning:['规划中','run'],
 planned:['轨迹就绪·待生成动作','warn'],
 generating:['生成中','run'],generated:['动作就绪·待预检','warn'],
 preflight:['预检中','run'],ready:['预检通过·可执行','ok'],executing:['执行中','run'],
 done:['执行完成','ok'],aborted:['已中止','bad'],error:['出错','bad']};
const PHASE={initial_hold:'初始保持',approach:'过渡进入',task:'喷涂任务',
 task_end_hold:'任务结束保持',return:'过渡返回',final_hold:'最终保持'};
async function api(p,body){const r=await fetch(p,{method:'POST',
 headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
 const j=await r.json().catch(()=>({err:'响应解析失败'}));
 if(!r.ok)toast(j.err||('HTTP '+r.status),1);return {ok:r.ok,j};}
function toast(m,e){const t=document.createElement('div');
 t.style.cssText='position:fixed;left:50%;bottom:26px;transform:translateX(-50%);z-index:200;'+
 'padding:10px 18px;border-radius:10px;font-size:13px;max-width:80vw;'+
 (e?'background:#5b1414;color:#ffb3b6;border:1px solid #a33':
    'background:#0e2a1e;color:#8df0c0;border:1px solid #2b8');
 t.textContent=m;document.body.appendChild(t);setTimeout(()=>t.remove(),e?5200:2600);}
function badge(el,ok,txt,title){el.className='badge '+(ok===null?'warn':ok?'ok':'bad');
 el.textContent=txt;el.title=title||'';}
function renderInit(){
 $('bVendor').textContent='部署包 '+(INIT.vendor||'').replace('tiangong_stand_waist3axis_hardware_deploy_','');
 const h=INIT.health||{};
 badge($('bRos'),h.ros?h.ros.ok:null,'ROS 环境 '+(h.ros?(h.ros.ok?'✔':'✘'):'…'),
  h.ros?((h.ros.ok?'rclpy + ros2_bridge_msgs 可用: ':'不可用: ')+(h.ros.detail||'')
   +'\\npy='+INIT.py+'\\nsetup='+INIT.ros_setup):'探测中…');
 $('bRos').onclick=()=>{api('/api/health');toast('环境探测已触发')};
 badge($('bPlanEnv'),h.plan?h.plan.ok:null,'规划环境 '+(h.plan?(h.plan.ok?'✔':'✘'):'…'),
  h.plan?((h.plan.ok?'numpy/scipy/matplotlib 可用: ':'不可用: ')+(h.plan.detail||'')
   +'\\npy='+INIT.plan_py):'探测中…');
 $('bPlanEnv').onclick=()=>{api('/api/health');toast('环境探测已触发')};
 badge($('bVerify'),h.verify?h.verify.ok:null,'转换器自检 '+(h.verify?(h.verify.ok?'✔':'✘'):'…'),
  h.verify?(h.verify.detail||''):'探测中…');
 // 规划参数默认值/档位(只在首次加载时写, 避免规划完成后刷新把用户改的值冲掉)
 if(!planInitDone){
  const pp=INIT.plan_params||{}, pc=INIT.plan_choices||{};
  $('p_waist').innerHTML=(pc.waist||[5,10,15,20]).map(v=>
   `<option value="${v}"${v==pp.waist_rp?' selected':''}>±${v}°</option>`).join('');
  $('p_yaw').innerHTML=(pc.yaw||[15,30,45]).map(v=>
   `<option value="${v}"${v==pp.waist_yaw?' selected':''}>±${v}°</option>`).join('');
  if(pp.dist!=null)$('p_dist').value=pp.dist;
  if(pp.pitch!=null)$('p_pitch').value=pp.pitch;
  if(pp.width!=null)$('p_width').value=pp.width;
  if(pp.h_top!=null)$('p_htop').value=pp.h_top;
  if(pp.angled!=null)$('p_angled').value=pp.angled?1:0;
  if(pp.gun_yaw!=null)$('p_gunyaw').value=pp.gun_yaw;
  if(pp.angle_schedule!=null)$('p_angsched').value=pp.angle_schedule;
  if(pp.spray_angles!=null)$('p_angles').value=pp.spray_angles;
  if(pp.joint_safe_deg!=null)$('p_jsafe').value=pp.joint_safe_deg;
  planInitDone=true;
 }
 const keep=selTraj; $('traj').innerHTML=(INIT.trajectories||[]).map(t=>
  `<option value="${t.name}"${t.name===keep?' selected':''}>${t.name}${t.err?' ⚠坏':''}</option>`).join('');
 const p=INIT.params||{};
 for(const k of ['stand_height','approach_s','return_s','task_ramp_s','max_total_s','max_arm_speed','max_arm_accel','max_waist_speed','max_waist_accel'])
  if(p[k]!=null)$(k).value=p[k];
 trajInfo();
 // G1 工作站链接: 同主机 8090
 $('g1link').href=location.protocol+'//'+location.hostname+':8090';
}
function trajInfo(){const t=(INIT.trajectories||[]).find(x=>x.name===$('traj').value);
 selTraj=t?t.name:null;
 $('trajInfo').textContent=t?(t.err?('⚠ 无法解析: '+t.err):
  `${t.rows} 点 · ${t.duration_s}s · ${t.size_kb}KB\n腰 yaw ${t.waist_yaw} / roll ${t.waist_roll} / pitch ${t.waist_pitch}\n右臂范围 ${t.arm}`):'—';}
function renderRuns(){const rs=ST.runs||[];
 $('runsel').innerHTML=rs.map(r=>{const s=r.dir.replace('gen_','');
  return `<option value="${r.dir}"${r.dir===selRun?' selected':''}>${s}${r.source_csv?' · '+r.source_csv:''}${r.duration_s?' · '+r.duration_s+'s':''}</option>`}).join('');
 $('runs').innerHTML=rs.map(r=>{const ex=r.executions||[];
  const tag=!r.has_action?'<span class=tag>无动作</span>':
   ex.length?`<span class="tag ${ex[ex.length-1].ok?'ok':'bad'}">${ex[ex.length-1].ok?'已执行':'中止/失败'}</span>`:
   r.preflight&&r.preflight.ok?'<span class="tag run">预检过</span>':'<span class=tag>未预检</span>';
  return `<div class="runrow${r.dir===selRun?' sel':''}" data-d="${r.dir}">
   <div><div>${r.dir.replace('gen_','')}</div>
   <div class=meta>${r.source_csv||'?'}${r.duration_s?' · '+r.duration_s+'s · '+r.step_count+'步':''}</div></div>${tag}</div>`}).join('')
  ||'<div class=meta style="color:var(--text3);font-size:12px">尚无生成记录</div>';
 document.querySelectorAll('.runrow').forEach(el=>el.onclick=async()=>{
  const {ok}=await api('/api/select_run',{dir:el.dataset.d});if(ok)refreshInit();});
 const r=(ST.runs||[]).find(x=>x.dir===selRun);
 $('runInfo').textContent=r?(r.has_action?
  `${r.dir}\n来源: ${r.source_csv||'?'} · 时长 ${r.duration_s??'?'}s · ${r.step_count??'?'}步 @50Hz`:
  r.dir+' — 无动作文件'):'—';}
function renderPlan(){
 const p=ST&&ST.plan;
 if(!p){$('planInfo').textContent='尚未规划 —— 调好参数后点【① 规划天工3 之字轨迹】';
  $('figgrid').style.display='none';$('figEmpty').style.display='block';return;}
 const s=p.summary||{}, q=p.params||{}, rows=s.row_heights||[];
 const rowTxt=rows.length?` ${Math.min(...rows).toFixed(2)}~${Math.max(...rows).toFixed(2)}m`:'';
 const ah=s.row_angle_hist||{};
 const ahTxt=Object.keys(ah).length?Object.entries(ah).map(([k,v])=>`${k}×${v}`).join(' / '):'';
 $('planInfo').textContent=
  `带宽 ${s.band_width_m??'?'}m · ${rows.length} 行${rowTxt} · ${s.points??'?'} 点 · ${s.duration_s??'?'}s\n`+
  `站位 ${q.dist??'?'}m · 腰 rp ±${q.waist_rp??'?'}° / yaw ±${q.waist_yaw??'?'}° · `+
  `行距 ${q.pitch??'?'}m · 请求带宽 ${q.width??'?'}m\n`+
  `枪轴倾角 max ${s.tilt_max_deg==null?'?':(+s.tilt_max_deg).toFixed(1)}°`+
  (ahTxt?` · 行角 ${ahTxt}`:'')+
  (q.angled?` · 斜喷 90°优先(偏航 ${q.gun_yaw??'?'}°, ${q.angle_schedule??'?'})`:' · 纯垂直')+
  (s.joint_safe_rad>0?` · 关节安全裕量 ${(s.joint_safe_rad*180/Math.PI).toFixed(1)}°`:'')+
  (s.ik_fail!=null?` · IK 未收敛 ${s.ik_fail}/${s.points??'?'}`:'')+
  (s.ik_fail>0?' ⚠ 执行时可能触发跟踪守卫':'')+
  (s.joint_limit_points>0?` · 贴限位 ${s.joint_limit_points}/${s.points??'?'} ⚠`:'')+
  (s.q_jumps_gt06>0?` · 关节跳变 ${s.q_jumps_gt06} 处 ⚠`:'');
 if(s.cloud){
  const c=s.cloud, su=c.stroke_u||[];
  $('planInfo').textContent+=`\n点云: 墙距 ${(+c.distance).toFixed(2)}m · 喷涂带 `
   +`[${(+su[0]).toFixed(2)},${(+su[1]).toFixed(2)}]m · 最高行 ${(+c.h_top).toFixed(2)}m `
   +`· 障碍 ${(c.obstacles||[]).length} 项`;
 }
 // 刷新页面后从最近一次规划恢复点云选择, 避免 ① 显示"未上传"而 ② 实际用了点云
 if(q.cloud&&!selCloud){selCloud=q.cloud;
  $('cloudInfo').textContent=`最近规划使用点云: ${q.cloud}`;}
 if(s.joint_margin_min!=null){
  const _lim=s.joint_limit_points??0, _np=s.points??0;
  $('planInfo').textContent+=`\n关节裕量 min ${(+s.joint_margin_min).toFixed(3)} rad`
   +` · 贴限位(<0.01rad) ${_lim}/${_np} 点`
   +(_lim > 0.3*_np ? ' ⚠ 多关节贴限位, 建议 rp25/收窄带宽' : '');
 }
 const d=(p.dir||'').split('/').pop();
 if(d){const base='/plan/'+d+'/',v='?v='+(p.at||Date.now());
  $('figWall').src=base+'fig_wall_path_2d.png'+v;
  $('figRobot').src=base+'fig_robot_path_2d.png'+v;
  $('figgrid').style.display='grid';$('figEmpty').style.display='none';}
}
let lastPlanAt=null;
function syncPlanSel(){
 const p=ST&&ST.plan; if(!p||!p.at||p.at===lastPlanAt)return;
 lastPlanAt=p.at;
 const csv=p.csv; if(!csv)return;
 const sel=$('traj');
 if([...sel.options].some(o=>o.value===csv)){sel.value=csv;selTraj=csv;trajInfo();}
 else if(!initBusy){initBusy=true;refreshInit().then(()=>{initBusy=false;
  const s2=$('traj');
  if([...s2.options].some(o=>o.value===csv)){s2.value=csv;selTraj=csv;trajInfo();}
  renderStatus();});}
}
function renderStatus(){
 const s=ST.state,[txt,cls]=STATE[s]||[s,'warn'];
 const el=$('state');el.textContent=txt;el.className=cls;
 $('procBadge').textContent=ST.proc?('进程: '+ST.proc):'无进程';
 $('procBadge').className='badge '+(ST.proc?'run':'');
 const _cur=ST.run&&ST.run.dir?ST.run.dir.split('/').pop():null;
 if(_cur)selRun=_cur;
 if(_cur&&!$('runsel').querySelector(`option[value="${_cur}"]`)&&!initBusy){
  initBusy=true;refreshInit().then(()=>initBusy=false);}
 renderRuns();renderPlan();syncPlanSel();
 // 步骤条: ① 点云 → ② 轨迹 → ③ 动作 → ④ 执行
 const hasTraj=!!selTraj,hasRun=!!ST.run,pf=ST.preflight;
 setStep(1,!!selCloud);
 setStep(2,hasTraj||s==='planned'||hasRun);
 setStep(3,hasRun);
 setStep(4,s==='done');
 // 进度
 const g=ST.progress;
 if(g&&g.n){const pct=Math.min(100,g.i/g.n*100);
  $('pfill').style.width=pct+'%';
  const dur=(ST.run&&ST.run.manifest&&ST.run.manifest.duration_s)||null;
  const eta=dur?Math.max(0,dur*(1-g.i/g.n)):null;
  $('ptext').textContent=`${pct.toFixed(1)}% · ${g.i}/${g.n} · ${PHASE[g.phase]||g.phase||''}`
   +(eta!=null?` · 剩余≈${eta.toFixed(0)}s`:'');}
 else if(s==='executing'||s==='preflight'||s==='planning'){
  $('ptext').textContent=s==='planning'?'规划中(03 之字轨迹 + 转换)…':'运行中…';}
 else if(s!=='executing'){$('pfill').style.width='0%';$('ptext').textContent='—';}
 // 错误框
 if(ST.error){$('errBox').style.display='block';$('errBox').textContent='⚠ '+ST.error;}
 else $('errBox').style.display='none';
 // 日志(追加式)
 const box=$('loglog');const want=(ST.log||[]).length;
 if(box.dataset.n!=String(want)){box.textContent=(ST.log||[]).join('\\n');
  box.dataset.n=String(want);box.scrollTop=box.scrollHeight;}
 // 按钮门控
 const busy=!!ST.proc,ros=INIT&&INIT.health&&INIT.health.ros&&INIT.health.ros.ok;
 const planOk=INIT&&INIT.health&&INIT.health.plan&&INIT.health.plan.ok;
 $('bPlan').disabled=busy||!planOk;
 document.querySelectorAll('#p_dist,#p_pitch,#p_waist,#p_yaw,#p_width,#p_htop')
  .forEach(el=>el.disabled=busy||!planOk);
 $('bGen').disabled=busy||!selTraj||!ros;
 // 生成动作按钮为什么灰: 轨迹已选但 ROS 不可用时, 直接把原因写在按钮下面
 const _gw=$('genWhy');
 if(_gw){
  if(selTraj && !ros){
   const _rd=((INIT&&INIT.health&&INIT.health.ros&&INIT.health.ros.detail)||'');
   const _miss=(_rd.match(/No module named '([^']+)'/)||[])[1];
   _gw.style.display='block';
   _gw.textContent='⚠ 生成动作需要 ROS 环境（rclpy + 同事的 ros2_bridge_msgs）。'
    +( _miss? ('当前缺少: '+_miss+'。') : '当前探测不可用。')
    +' 请到天工3 算力主机上运行，并先 source 机器人 ~/xos/setup.bash'
    +'（ros2_bridge_msgs 在官方 SDK 的 xos 工作空间里）。';
  }else _gw.style.display='none';
 }
 $('bPre').disabled=busy||!ST.run||!ros;
 $('bExec').disabled=busy||s!=='ready'||!$('confirm').checked||!ros;
 $('abort').disabled=!busy;
}
function setStep(i,done){const ACT={1:[],2:['planning'],3:['generating'],
 4:['preflight','executing']}[i]||[];
 const el=$('st'+i);el.className='step'+(done?' done':(ACT.includes(ST.state)?' active':''));}
$('traj').onchange=()=>{selTraj=$('traj').value;trajInfo();renderStatus();};
$('runsel').onchange=async()=>{selRun=$('runsel').value;
 const {ok}=await api('/api/select_run',{dir:selRun});if(ok)refreshInit();};
$('cloudfile').onchange=async e=>{const f=e.target.files[0];if(!f)return;
 const fd=new FormData();fd.append('file',f);
 const r=await fetch('/api/upload_cloud',{method:'POST',body:fd});
 const j=await r.json().catch(()=>({err:'点云上传失败'}));
 if(!r.ok)return toast(j.err||'点云上传失败',1);
 selCloud=j.name;
 $('cloudInfo').textContent=`点云: ${j.name}\n${j.size_kb} KB —— 生成轨迹时先跑 11 解析`;
 toast('点云已上传: '+j.name);renderStatus();};
$('trajfile').onchange=async e=>{const f=e.target.files[0];if(!f)return;
 const fd=new FormData();fd.append('file',f);
 const r=await fetch('/api/upload',{method:'POST',body:fd});
 const j=await r.json().catch(()=>({err:'上传失败'}));
 if(!r.ok)return toast(j.err||'上传失败',1);
 toast('已上传: '+j.name);e.target.value='';
 await refreshInit();
 $('traj').value=j.name;selTraj=j.name;trajInfo();renderStatus();};
function _preset(width,htop,jsafe,label){
 $('p_width').value=width; $('p_waist').value=25; $('p_yaw').value=90; $('p_jsafe').value=jsafe;
 $('p_htop').value=htop; $('p_angled').value=1; $('p_angsched').value='ramp';
 $('p_angles').value='90,80,70,60';
 toast(label);}
$('bNatural').onclick=()=>_preset(0.90,1.95,5.7,
 '上臂最自然: 请求带宽0.90m(实际约0.54m) / 腰rp±25° / yaw±90° / 关节裕量5.7° / 最高1.95m');
$('bSmall').onclick=()=>_preset(0.48,1.65,8,
 '小范围: 请求带宽0.48m(实际约0.40m) / 腰rp±25° / yaw±90° / 关节裕量8° / 最高1.65m');
$('bPlan').onclick=async()=>{const {ok}=await api('/api/plan_traj',{
 dist:+$('p_dist').value,pitch:+$('p_pitch').value,
 waist_rp:+$('p_waist').value,waist_yaw:+$('p_yaw').value,
 width:+$('p_width').value,h_top:+$('p_htop').value,cloud:selCloud,
 angled:+$('p_angled').value,gun_yaw:+$('p_gunyaw').value,
 angle_schedule:$('p_angsched').value,spray_angles:$('p_angles').value,
 joint_safe_deg:+$('p_jsafe').value});
 if(ok)toast('规划已启动 —— 日志区看 11/02/03/21 进度');};
$('bGen').onclick=async()=>{const {ok}=await api('/api/generate',{
 trajectory:selTraj,stand_height:+$('stand_height').value,approach_s:+$('approach_s').value,
 return_s:+$('return_s').value,task_ramp_s:+$('task_ramp_s').value,
 max_total_s:+$('max_total_s').value,
 max_arm_speed:+$('max_arm_speed').value,max_arm_accel:+$('max_arm_accel').value,
 max_waist_speed:+$('max_waist_speed').value,max_waist_accel:+$('max_waist_accel').value});
 if(ok){$('confirm').checked=false;refreshInit();}};
$('bPre').onclick=async()=>{await api('/api/preflight');};
$('bExec').onclick=async()=>{if(!$('confirm').checked)return toast('请先勾选安全确认',1);
 const {ok}=await api('/api/execute',{confirm:true});if(ok)$('confirm').checked=false;};
$('confirm').onchange=()=>renderStatus();   // 勾选即时解禁执行键, 不等下轮轮询
$('abort').onclick=async()=>{await api('/api/abort');};

// ---- 图片灯箱: 滚轮缩放 / 拖动平移 / ×·Esc·点背景关闭(旧版新标签只能缩放不能关) ----
let LB_S=1,LB_X=0,LB_Y=0,LB_DRAG=null;
function _lbApply(){const im=document.getElementById('lbImg');
 if(im)im.style.transform=`translate(${LB_X}px,${LB_Y}px) scale(${LB_S})`;}
function closeLb(){const lb=document.getElementById('lightbox');
 if(lb){lb.style.display='none';const im=document.getElementById('lbImg');if(im)im.src='';}}
function showLb(src){if(!src)return;
 let lb=document.getElementById('lightbox');
 if(!lb){lb=document.createElement('div');lb.id='lightbox';
  lb.innerHTML='<button id=lbClose title="关闭 (Esc)">×</button>'+
   '<div id=lbHint>滚轮缩放 · 拖动平移 · 点背景/×/Esc 关闭</div>'+
   '<img id=lbImg alt="放大查看">';
  document.body.appendChild(lb);
  lb.addEventListener('click',e=>{if(e.target===lb)closeLb();});
  lb.querySelector('#lbClose').onclick=closeLb;
  const im=lb.querySelector('#lbImg');
  im.addEventListener('wheel',e=>{e.preventDefault();
   LB_S=Math.min(8,Math.max(.35,LB_S*Math.exp(-e.deltaY*.0012)));_lbApply();},{passive:false});
  im.addEventListener('pointerdown',e=>{e.preventDefault();LB_DRAG={x:e.clientX,y:e.clientY,tx:LB_X,ty:LB_Y};
   im.setPointerCapture(e.pointerId);im.style.cursor='grabbing';});
  im.addEventListener('pointermove',e=>{if(!LB_DRAG)return;
   LB_X=LB_DRAG.tx+(e.clientX-LB_DRAG.x);LB_Y=LB_DRAG.ty+(e.clientY-LB_DRAG.y);_lbApply();});
  const end=()=>{LB_DRAG=null;im.style.cursor='grab';};
  im.addEventListener('pointerup',end);im.addEventListener('pointercancel',end);
  document.addEventListener('keydown',e=>{if(e.key==='Escape')closeLb();});
 }
 const im=document.getElementById('lbImg');
 im.src=src;LB_S=1;LB_X=0;LB_Y=0;_lbApply();
 document.getElementById('lightbox').style.display='flex';
}

// ---- 左侧 3D 模型(URDF, 与 G1 页同一套 three.js) ----
function setModelView(mode){
 const M=window.MODEL; if(!M)return;
 if($('vWhole'))$('vWhole').classList.toggle('on',mode!=='arm');
 if($('vArm'))$('vArm').classList.toggle('on',mode==='arm');
 if(mode==='arm'){
  const w=M.robot.getObjectByName('right_tcp_link')||M.robot.getObjectByName('wrist_roll_r_link');
  if(!w)return;
  const p=w.getWorldPosition(new THREE.Vector3());
  M.ctr.target.copy(p);
  M.cam.position.set(p.x+0.50,p.y+0.14,p.z+0.50);
 }else{
  M.ctr.target.copy(M.home.tgt);
  M.cam.position.copy(M.home.pos);
 }
 M.cam.updateProjectionMatrix();M.ctr.update();
}
function initModel(){
 const cv=document.getElementById('rcanvas'),hint=document.getElementById('rhint');
 if(!cv||!hint)return;
 if(!window.THREE||!window.URDFLoader){hint.textContent='3D 组件未加载(检查 /static 路由)';return;}
 const rd=new THREE.WebGLRenderer({canvas:cv,antialias:true,alpha:true});
 rd.setPixelRatio(Math.min(devicePixelRatio,2));
 const sc=new THREE.Scene();
 sc.add(new THREE.HemisphereLight(0xffffff,0x223344,1.15));
 const dl=new THREE.DirectionalLight(0xffffff,0.95);dl.position.set(2,3,2);sc.add(dl);
 const cam=new THREE.PerspectiveCamera(40,1,0.05,50);cam.position.set(1.6,1.1,1.8);
 const ctr=new THREE.OrbitControls(cam,cv);ctr.target.set(0,0.85,0);
 ctr.enableDamping=true;
 const url=(INIT&&INIT.model_url)||'/model/tiangong3_hand.urdf';
 hint.textContent='加载模型中…';
 new URDFLoader().load(url,robot=>{
  robot.rotation.x=-Math.PI/2;                 // URDF z-up -> three y-up
  sc.add(robot);
  // URDF 的 mesh 是异步加载的: onLoad 时 bbox 可能还是空的. 等网格到齐
  // 再居中/定相机, 否则模型会停在原点、只露出半身.
  function settle(tries){
   const box=new THREE.Box3().setFromObject(robot);
   const s=box.getSize(new THREE.Vector3());
   let nMesh=0;robot.traverse(o=>{if(o.isMesh)nMesh++;});
   // 39 个 link 各一份 mesh; 少于 32 或高度不足 1m 说明网格还没到齐.
   if((nMesh<32 || s.y<1.0) && tries>0){
    hint.textContent='加载网格中… ('+nMesh+')';setTimeout(()=>settle(tries-1),250);return;}
   const c=box.getCenter(new THREE.Vector3());
   robot.position.set(-c.x,-c.y,-c.z);
   const d=Math.max(s.x,s.y,s.z)||1.7;
   ctr.target.set(0,0,0);
   cam.position.set(d*0.95,d*0.28,d*1.15);
   cam.near=0.02;cam.far=50;cam.updateProjectionMatrix();
   hint.textContent='天工3（手中心）· 拖动旋转 / 滚轮缩放';
   window.MODEL={robot:robot,cam:cam,ctr:ctr,sc:sc,
    home:{pos:cam.position.clone(),tgt:new THREE.Vector3(0,0,0)}};
   if($('vWhole'))$('vWhole').onclick=()=>setModelView('whole');
   if($('vArm'))$('vArm').onclick=()=>setModelView('arm');
   let inited=false;
   function fit(){const w=cv.clientWidth,h=cv.clientHeight;
    rd.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix();
    if(!inited){inited=true;(function loop(){requestAnimationFrame(loop);ctr.update();rd.render(sc,cam);})();}}
   fit();window.addEventListener('resize',fit);
  }
  settle(160);
 },undefined,err=>{hint.textContent='模型加载失败: '+(err&&err.message||err);});
}
async function refreshInit(){INIT=await (await fetch('/api/init')).json();
 INIT.health=INIT.health||{};renderInit();renderStatus();
 if(!window._modelInit){window._modelInit=true;initModel();}}
async function tick(){try{ST=await (await fetch('/api/status')).json();renderStatus();}
 catch(e){}setTimeout(tick,1000);}
refreshInit();tick();
</script></body></html>
"""


# ---------------------------------------------------------------- 退出清理
def _on_exit(signum, frame):
    p = PROC["p"]
    if p and p.poll() is None:
        try:
            p.send_signal(signal.SIGINT)      # 播放器 KeyboardInterrupt 路径停指令流
        except Exception:
            pass
    sys.exit(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--host", default="127.0.0.1",
                    help="HTTP 绑定地址, 默认 127.0.0.1(仅本机); 机上远访需 0.0.0.0")
    a = ap.parse_args()
    signal.signal(signal.SIGINT, _on_exit)
    signal.signal(signal.SIGTERM, _on_exit)
    _default_traj_seed()
    log(f"天工3 站姿喷涂控制台启动: http://{a.host}:{a.port}")
    log(f"部署包: {VENDOR_TAG}(vendor 原样) · 解释器: {T3_PY}")
    log(f"规划: 我们的 03 天工3 之字轨迹 → 同事包 CSV · 规划解释器: {T3_PLAN_PY}")
    threading.Thread(target=_probe, args=(True,), daemon=True).start()
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
