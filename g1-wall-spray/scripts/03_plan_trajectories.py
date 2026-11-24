# -*- coding: utf-8 -*-
"""步骤3: 生成墙面之字形喷涂轨迹 + 机器人(G1)之字形轨迹, 并逐点IK验证.

设计(站姿单一 + 等宽完整之字形 + 腕心水平线 + 离散角度, 用户定稿):
  1. 只保留站姿(骨盆 0.77~0.79m, 腰roll/pitch ±0.0873(±5°) 与步骤2一致), 无蹲/站分区
  2. 行高序列: 行距0.10m; 最低行 = (z_bot - 0.40*tan30°) 向上取到 k*PITCH+PITCH/2 网格;
     最高行 1.45m; hs_seq 从低到高
  3. 等宽 + 离散行角 + 腕心水平线 联合求解(核心):
       - 行角 θ 只取 {90,80,70,60}° 之一, 每行为行常数, 可行前提下取最大
       - 腕心每行走严格水平直线: z_w = h + dir*0.40*tan(90°-θ) 为行常数,
         dir=+1 腕在墙点上方(枪下倾,用tiltd网格), dir=-1 腕在下方(枪上倾,用tiltu网格),
         θ=90 时 z_w=h(perp网格); y_r=u-u_robot 与墙面行同区间同步扫描(腕/墙同宽);
         指向恒为纯俯仰(左右分量=0)
       - 可行性: 候选水平线段 [u_lo,u_hi](两端内收0.02) 上每0.01m 的 (y_r,z_w)
         都落在对应网格(站姿 right_stand_y60_perp/tiltd/tiltu)内
       - 统一宽度 W 从0.70起以0.01递减, 中心u_c=0.36(区间clip到[0.005,0.715]),
         取首个使每一行 h 都存在至少一个可行(θ,dir) 的 W; 每行再取其可行档中最大θ
  4. 腕心轨迹 = 干净标准之字形: 行内水平直线(z_w常数), 行端竖直U型连接段
     (y停行端, z_w(i)->z_w(i+1)线性, 对应墙点同u竖直移动, 连接段角度在两行角之间
     线性插值, 仍纯俯仰, 倾角≤30°); 禁止任何逐点网格投影/边界跟踪
  5. 工作区域保证: 站位离墙 0.70~0.78m(定位误差) -> 三腕平面(0.30/0.34/0.38)保证区(步骤2);
     每个轨迹点再用批量阻尼最小二乘IK(腰3+臂7+骨盆高)验证(MC种子+热启动波次+容差档)
  6. 解序列连续性整流: 全部收敛后逐点顺序重解(前解作种子, 差<0.35rad才替换, 2遍),
     仍>0.6rad的相邻对用线性插值构型作种子再试; FK夹角不达标回退整流前解
"""
import numpy as np
import os, json, csv
from scipy import ndimage
from scipy.spatial import cKDTree
from nn_ik_hook import nn_ik

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("G1W_OUT", os.path.join(BASE, "output"))
_WRP = float(os.environ.get("G1W_WAIST_RP", "0"))
IN = os.environ.get("G1W_IN", OUT)      # 只读静态输入(工作区网格/舱室场景); 缺省=主output

# ---------------- 参数 ----------------
X_FACE = 212.292          # 墙内面 (m, 世界坐标)
FLOOR_Z = 57.563          # 地面 (m)
U0 = 7.789                # 段起点世界y (m)  (7789mm)
D_ROBOT = 0.74            # 机器人离墙标称距离(腰锁定后保证带 0.70~0.78m)
D_WRIST = 0.40            # 腕心距墙 (末端前一关节)
PITCH = 0.10              # 之字形行距
POINT_SPACING = 0.02      # 轨迹点间距
STROKE_U = (0.005, 0.715) # 喷涂横向扫描范围 (最右止于加强筋左侧面0.720前)
H_TOP = 1.45              # 最高行 (m)
TILT_MAX = 30.0           # 倾角上限: 行角离散{90,80,70,60}°=>倾角≤30°(与墙面夹角≥60°), 连接段插值亦不超
Z_MIN_ROBOT = 0.15        # 机器人轨迹最低安全高度
GUN_LEN = 0.12            # 喷枪长度(腕心->喷嘴)
ARM = "right"; YAW = 60

# 喷涂带宽度下限 (2026-10-21 用户定稿: 规划工位和需要喷涂的区域, 宽度最低 0.2m)
# 等宽求解的收窄循环以前能一路收到 W=0.05, 内窗 (uhi-ulo) 会收成负数(带倒挂,
# 2026-10-20 实测出图 "统一u区间[0.36,0.35]" 宽 0.01m) —— 这种带喷不出东西,
# 也不能拿去规划工位。收到下限就明确报错, 不再退化成窄带。
MIN_BAND_W = 0.20

# 等宽求解的横向平移候选(见 solve_band): 逐行可及区常不以请求带中心对称,
# 居中等宽解不出来时整带平移再判行. 2cm 步长到 ±16cm, 覆盖天工3/G1 的不对称度.
_W_SHIFTS = (0.0, -0.02, 0.02, -0.04, 0.04, -0.06, 0.06, -0.08, 0.08,
             -0.10, 0.10, -0.12, 0.12, -0.14, 0.14, -0.16, 0.16)
_W_SHIFT_MAX = 0.62       # 只在带宽 <= 0.62m 时做平移搜索(宽墙阶段无可平移余量)

# V5 逐站贴合(2026-10-21): 等宽带左缘钉在请求带左端, 宽度收窄只从右侧收 ——
# 多工位逐站规划用(工作站每站以"当前边界-0.035"为请求带左端), 保证本站实喷带
# 左缘严格贴住上一站的右缘(无缝链式推进)。缺省对称收缩(单/双工位/整墙探测)。
_ANCHOR_LEFT = os.environ.get("G1W_BAND_ANCHOR", "") == "left"

# ---- 工作站配置注入 (10_station_app.py / 11_cloud_scan.py 产出; 缺省=舱室默认) ----
# G1W_CFG json 可覆盖: d_robot, wall_x, floor_z, u0, stroke_u, h_top, pitch, posture
_cfgp = os.environ.get("G1W_CFG", "")
_POSTURE = "stand"
_CROUCH_TOP = None
_MULTI = False          # 多工位模式; 无 cfg 时保持 False(否则 main() 里引用未定义名)
if _cfgp and os.path.exists(_cfgp):
    _c = json.load(open(_cfgp, encoding="utf8"))
    if "wall_x" not in _c:
        # cfg 存在却缺 wall_x: 墙面x会被静默替换成站位距离(世界坐标全错), 直接报错退出
        raise SystemExit(f"[配置] 错误: G1W_CFG({_cfgp}) 缺 wall_x 键(点云机器人系墙距), "
                         f"拒绝回退默认值; 请检查工作站/云扫描产出的 cfg")
    D_ROBOT = float(_c.get("d_robot", D_ROBOT))
    X_FACE = float(_c["wall_x"])                    # 点云机器人系: 墙距=wall_x
    FLOOR_Z = float(_c.get("floor_z", 0.0))
    U0 = float(_c.get("u0", 0.0))
    if _c.get("stroke_u"):
        STROKE_U = tuple(float(v) for v in _c["stroke_u"])
    if _c.get("h_top") is not None:
        H_TOP = float(_c["h_top"])
    if _c.get("pitch") is not None:
        PITCH = float(_c["pitch"])
    _POSTURE = str(_c.get("posture", "stand"))
    if _c.get("crouch_top"):
        _CROUCH_TOP = float(_c["crouch_top"])
    # 多工位模式(工作站 stations="auto"): 本次 03 只规划首站条带(cfg.stroke_u 已被
    # 14 划分为首站带), 出图口径/视野都要按"首站"表达, 整墙全景由 14 的规划图承担
    _MULTI = (_c.get("stations") == "auto")
    print(f"[配置] 工作站配置已加载 {_cfgp}: d_robot={D_ROBOT}, wall_x={X_FACE}, "
          f"stroke_u=({STROKE_U[0]:.3f},{STROKE_U[1]:.3f}), h_top={H_TOP}, pitch={PITCH}, "
          f"posture={_POSTURE}")

# V2 双姿态(2026-10): 缺省 stand = v5 站姿单一模式, 行为零改动;
# dual = 站姿先喷上半(0.55~H_TOP) -> 回零位过渡 -> 蹲姿喷下半(物理下限~0.45), 用户定稿顺序.
# 环境变量 G1W_POSTURE 优先于 G1W_CFG 的 posture 键.
POSTURE = os.environ.get("G1W_POSTURE", "") or _POSTURE
if POSTURE not in ("stand", "dual"):
    raise SystemExit(f"[配置] posture 只支持 stand/dual, 收到 {POSTURE!r}")
# V2 蹲姿带上边界(用户定稿 2026-10-10: 0.55/0.65 两行归蹲姿, 站姿带只喷 0.75~H_TOP,
# 减少姿态切换且站姿带底缘不再依赖极限俯仰档); None=自动(站姿最低可行行以下归蹲姿, 首版行为)
CROUCH_TOP = float(os.environ.get("G1W_CROUCH_TOP", "0") or 0) or _CROUCH_TOP or None
# V3 走线方向(用户定稿 2026-10-12): vertical=竖直列 —— 喷涂线平行于"机器人-墙面法向"
# 的垂面(枪臂恒在该垂面内, 俯仰±30°, 60/70/80/90 离散角被认可, 横向分量恒0);
# 横向只在列间跳转(kind=hop 非喷涂)。horizontal=旧水平行(回退用)。
STROKE_DIR = (os.environ.get("G1W_STROKE_DIR", "horizontal") or "horizontal").strip().lower()
COL_PITCH_MAX = 0.15        # 列距上限(喷幅横向覆盖)

# 腕平面 x 越界检查(启动时): 02 工作区网格只覆盖三腕平面(0.30/0.34/0.38)保证带,
# x=D_ROBOT-D_WRIST 超出 [0.30,0.38]±0.03 时网格可能不覆盖该平面, 打警告(不退出)
_ROBOT_ID = os.environ.get("G1W_ROBOT", "g1")
_ROBOT_LABEL = "天工3" if _ROBOT_ID == "tiangong3" else "G1"
if _ROBOT_ID == "tiangong3":
    D_WRIST = 0.40                      # 腕心离墙(喷涂质量约束, 与 02b 同口径)
    _PLANE_BAND = (0.46, 0.54)          # 天工工作区三腕平面保证带(02b)
else:
    _PLANE_BAND = (0.30, 0.38)
_wx_chk = D_ROBOT - D_WRIST
# 天工3 的腕平面随站位变化(0.65~0.94m), 02 工作区按 G1W_D_ROBOT 生成对应三平面,
# 这里不再用固定带告警(旧固定 (0.46,0.54) 只在 d=0.90 时成立)。G1 保持原检查。
if _ROBOT_ID != "tiangong3" and not (
        _PLANE_BAND[0] - 0.03 <= _wx_chk <= _PLANE_BAND[1] + 0.03):
    print(f"[警告] 腕平面 x=D_ROBOT-D_WRIST={_wx_chk:.3f}m 超出保证带 "
          f"{_PLANE_BAND}±0.03 (d_robot={D_ROBOT}); 工作区网格可能不覆盖该平面, 可行区判定或失真")

# ---------------- G1 FK (与步骤2一致, 官方 URDF g1_29dof_nohand) ----------------
# 腰部三自由度: yaw放开(±150°), roll/pitch 收紧至 ±5°=±0.0873(与步骤2一致)
WAIST = [
    ((0.0, 0.0, 0.0), (0, 0, 0), 'z', -2.618, 2.618),
    ((-0.0039635, 0, 0.035), (0, 0, 0), 'x',
     -(_WRP if _WRP > 0 else 0.0872665), (_WRP if _WRP > 0 else 0.0872665)),
    ((0.0, 0.0, 0.019), (0, 0, 0), 'y',
     -(_WRP if _WRP > 0 else 0.0872665), (_WRP if _WRP > 0 else 0.0872665)),
]
ARM_R = [
    ((0.0039563, -0.10021, 0.23778), (-0.27931, 5.4949e-05, 0.00019159), 'y', -3.0892, 2.6704),
    ((0.0, -0.038, -0.013831), (0.27925, 0, 0), 'x', -2.2515, 1.5882),
    ((0.0, -0.00624, -0.1032), (0, 0, 0), 'z', -2.618, 2.618),
    ((0.015783, 0, -0.080518), (0, 0, 0), 'y', -1.0472, 2.0944),
    ((0.100, -0.00188791, -0.010), (0, 0, 0), 'x', -1.9722, 1.9722),
    ((0.038, 0, 0), (0, 0, 0), 'y', -1.6144, 1.6144),
    ((0.046, 0, 0), (0, 0, 0), 'z', -1.6144, 1.6144),
]
CHAIN = WAIST + ARM_R
if _ROBOT_ID == "tiangong3":             # 天工3: URDF 程序化提取链(逻辑同构复用)
    import tiangong3_kinematics as T3
    WAIST, ARM_R = T3.WAIST, T3.ARM_R
    CHAIN = WAIST + ARM_R
    # t3 双姿态(0-2m KPI): 站姿带 0.75 起(实测 h0.75 站带可行), 以下归深蹲带
    if POSTURE == "dual" and CROUCH_TOP is None:
        CROUCH_TOP = 0.80   # 扫描定优(2026-10-14): 站带底缘0.75行是等宽瓶颈, 归蹲后 W 0.39->0.55
JLO = np.array([j[3] for j in CHAIN]); JHI = np.array([j[4] for j in CHAIN])# 喷雾轴(2026-10-29): G1 的喷枪沿末端 x 轴; 天工3 的喷雾轴在 wrist_roll 的
# **-z** 方向. 右手摆设手已删除, 改为 right_nozzle_joint "0 0.10 0" 的 10cm
# 固定喷嘴; 喷嘴点 = 腕系 +y 10cm, 喷雾轴 = 腕 -z. 本脚本仍规划**腕心**;
# 喷嘴点目标与零空间基线见 24_nozzle_nullspace.py
# (J_n = J_w - skew(R_w o_n) Jω, o_n=(0,0.10,0)).
_TOOL_COL = 2 if _ROBOT_ID == "tiangong3" else 0
_TOOL_SIGN = -1.0 if _ROBOT_ID == "tiangong3" else 1.0
# 纯垂直(用户 2026-10-22 定稿): 天工3 缺省仍只允许枪轴沿墙法向。
# 2026-10-26 斜喷扩展(用户: 站立喷涂 60/70/80° + 俯仰/偏航 10°):
#   G1W_T3_ANGLED=1 打开天工3 斜喷, 行角取 G1W_SPRAY_ANGLES(默认 60,70,80),
#   G1W_GUN_YAW 为绕墙面法向的偏航角(默认 10°); 该偏航绕 z 轴旋转,
#   不改变"枪轴与墙面夹角=行角"的口径, 只把腕心横移 D_WRIST*tan(yaw).
#   不设该环境变量时, 天工3 行为与纯垂直版本完全一致。
_T3_ANGLED = (_ROBOT_ID == "tiangong3"
              and os.environ.get("G1W_T3_ANGLED", "0").strip().lower()
              not in ("", "0", "false", "no", "off"))
_T3_SPRAY_ANGLES = (90, 80, 70, 60)
_T3_GUN_YAW = 0.0
_ANGLE_MARGIN = 0.0
if _T3_ANGLED:
    _raw_ang = os.environ.get("G1W_SPRAY_ANGLES", "90,80,70,60")
    try:
        _T3_SPRAY_ANGLES = tuple(sorted({int(float(v)) for v in _raw_ang.split(",")
                                         if v.strip()}, reverse=True))
    except ValueError:
        raise SystemExit(f"[配置] G1W_SPRAY_ANGLES 解析失败: {_raw_ang!r} (示例 60,70,80)")
    _bad_ang = [a for a in _T3_SPRAY_ANGLES if a not in (60, 70, 80, 90)]
    if _bad_ang:
        raise SystemExit(f"[配置] 天工3 斜喷行角只支持 60/70/80/90, 收到 {_bad_ang}")
    _T3_GUN_YAW = float(os.environ.get("G1W_GUN_YAW", "10") or 0.0)
    # 90° 优先, 只有关节裕量不足(手部姿态别扭/接近奇异/需大幅换支)才降到 80/70/60
    _ANGLE_MARGIN = float(os.environ.get("G1W_ANGLE_MARGIN", "0.03") or 0.0)
    # 90° 的"偏好加成"(rad): 90° 裕量比斜角差得不多时仍用 90°; 差超过这个量
    # 才让 80/70/60 接管(用户 2026-10-26: 90 最佳, 手部姿态别扭/近奇异才降角).
    _ANGLE_BIAS = float(os.environ.get("G1W_ANGLE_BIAS", "0.03") or 0.0)
    if abs(_T3_GUN_YAW) > 30.0:
        raise SystemExit(f"[配置] G1W_GUN_YAW={_T3_GUN_YAW}° 超出 ±30°(腕心横移过大)")
    TILT_MAX = 30.0        # 斜喷恢复 {60,70,80,90} 的 30° 倾角上限
if _ROBOT_ID == "tiangong3" and not _T3_ANGLED:
    TILT_MAX = 0.0
_PER_CHECK_DEG = 2.0       # 纯垂直方案 FK 实测允许的最大偏离(度)
# V3 稳定性(2026-10-12 实测教训): 腰yaw URDF 全限位 ±150° 会让 IK 冗余解持续拧腰
# (实测爬到 +150°, 躯干拧转把底座拖转 +130°, 落点/覆盖全毁). 工作区网格本按
# ±30/60° 腰yaw档建立, 冗余该由手臂消化 —— 腰yaw硬限 ±35°(档位+裕量).
_WYAW_MAX = np.deg2rad(float(os.environ.get("G1W_WAIST_YAW_MAX", "45")))
JLO[0] = -_WYAW_MAX; JHI[0] = _WYAW_MAX
if _ROBOT_ID == "tiangong3":
    # 工作区网格档位: 腰 yaw >65° 用 y90 网格(同事 0.8m 覆盖用到了 ~84° yaw),
    # 否则用 y60。02_tiangong_workspace 生成 y30/y60/y90 三档。
    YAW = 90 if _WYAW_MAX > np.deg2rad(65) else 60

# 关节安全裕量(2026-10-26 用户): 机器人文档限位未重新标定, 不要让轨迹贴着
# 限位走. 斜喷模式默认从每个关节的两端各收 0.10 rad(≈5.7°); 窄关节按行程
# 的 35% 封顶, 避免把可用行程收没. 关节解仍限制在收窄后的 JLO/JHI 内,
# 21/05 导出端用原始 URDF 限位校验(安全解必然通过).
_JOINT_SAFE = float(os.environ.get(
    "G1W_JOINT_SAFE", "0.10" if _T3_ANGLED else "0") or 0.0)
if _JOINT_SAFE > 0:
    _safe = np.minimum(_JOINT_SAFE, 0.35 * (JHI - JLO))
    if _T3_ANGLED:
        # 腰 roll/pitch 是用户人为收紧的"人类自然姿态"限位(如 ±8°). 这个限位
        # 本身已远离文档 ±25°, 不能再叠 8° 安全裕量(会收成 0°); 其他关节仍叠加.
        for _j in (1, 2):
            if 0.5 * (float(JHI[_j]) - float(JLO[_j])) <= np.deg2rad(10.0) + 1e-9:
                _safe[_j] = 0.0
    JLO = JLO + _safe
    JHI = JHI - _safe
    print(f"[关节安全裕量] 收窄 {np.degrees(_safe).min():.1f}~"
          f"{np.degrees(_safe).max():.1f}° (标称 {np.degrees(_JOINT_SAFE):.1f}°): "
          f"规划轨迹不贴文档限位")

# 关节限位裕量(rad): 锚点候选优先选离限位更远的解, 避免整条轨迹骑在限位上
# (2026-10-22 实机 249 点里 202 点至少一个关节距限位<0.01, 造成大幅拧转/跟踪中止)。
_MARGIN_MIN = float(os.environ.get("G1W_JOINT_MARGIN", "0") or 0)
if _T3_ANGLED and _MARGIN_MIN <= 0:
    # 与点级门的角度降级判据同源: 优先选离限位远的解, 避免 90° 硬解造成
    # "手部姿态别扭/换支大幅动"; 显式 G1W_JOINT_MARGIN 可覆盖。
    _MARGIN_MIN = _ANGLE_MARGIN
# 首锚点种子(腰3+右臂7, 逗号分隔): 由 20 控制台填入机器人最近一次采集的
# 初始姿态; 让 IK 优先选"从起始姿态出发最近的分支", 而不是 MC 随机分支。
_SEED_Q = None
_sq_env = os.environ.get("G1W_SEED_Q", "").strip()
if _sq_env:
    try:
        _v = np.array([float(x) for x in _sq_env.replace(';', ',').split(',')
                       if x.strip() != ''], float)
        if _v.size == 10 and np.isfinite(_v).all():
            _SEED_Q = np.clip(_v, JLO, JHI)
    except Exception:
        _SEED_Q = None
PELVIS_RANGE = {"stand": (T3.PELVIS_STAND_LO, T3.PELVIS_STAND_TOP)
                if _ROBOT_ID == "tiangong3"
                else (0.77, 0.79)}       # 站姿(G1 v5 口径; 天工站姿带由腿几何上限推导
                                       # (tiangong3_kinematics), 下限0.96=轻屈膝够到
                                       # 底部60°下倾行, 实测pz 0.969~0.99)
if _ROBOT_ID == "tiangong3":             # V3 t3 双姿态(0-2m KPI): 蹲姿地板=腿FK几何下限
    _CLO_T3 = float(os.environ.get("G1W_CROUCH_LO", "0")) or 0.53   # 平面腿模型膝限位地板
    # (02b全链P2=0.426靠hip非平面自由度; 05真机下发是平面解, 膝限位2.531→地板≈0.529)
    PELVIS_RANGE.update({"crouch": (_CLO_T3, 0.70),   # 深蹲带: h0.2~0.7 行(实验 pz 0.43 可行)
                         "trans": (_CLO_T3, T3.PELVIS_STAND_TOP)})  # 站<->蹲过渡(骨盆自由穿越至直腿)
else:
    PELVIS_RANGE.update({                            # V2 双姿态增补:
        "crouch": (float(os.environ.get("G1W_CROUCH_LO", "0")) or 0.60, 0.70),  # 蹲姿地板=02 同源(实测可稳到0.29)
        "trans": (float(os.environ.get("G1W_CROUCH_LO", "0")) or 0.60, 0.79)})  # 站<->蹲过渡段(骨盆自由穿越)
# 固定骨盆高(用户 2026-10-28): G1W_PELVIS_FIX=0.99, 全程不再上下浮动
_PELVIS_FIX = float(os.environ.get("G1W_PELVIS_FIX", "0") or 0.0)
if _PELVIS_FIX > 0:
    for _k in list(PELVIS_RANGE):
        PELVIS_RANGE[_k] = (_PELVIS_FIX, _PELVIS_FIX)
    print(f"[骨盆] 固定 {_PELVIS_FIX:.3f}m (IK 骨盆自由度锁死)")
# 固定腕 roll 关节(rad, 用户 2026-10-28): 手部不再绕前臂滚转, 避免喷枪扫偏
_WRF = os.environ.get("G1W_WRIST_ROLL_FIX", "").strip()
if _WRF:
    _wrf = float(_WRF)
    JLO[9] = _wrf; JHI[9] = _wrf
    print(f"[手部] 腕 roll 固定 {np.degrees(_wrf):+.1f}° (关节9锁死)")
_PZ_SEED = float(sum(PELVIS_RANGE["stand"]) / 2)   # 站姿带中点(g1 0.78 / t3 ~0.974): NN种子骨盆初值


def rotx(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    R[:, 0, 0] = 1; R[:, 1, 1] = c; R[:, 1, 2] = -s
    R[:, 2, 1] = s; R[:, 2, 2] = c
    return R


def roty(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    R[:, 0, 0] = c; R[:, 0, 2] = s; R[:, 1, 1] = 1
    R[:, 2, 0] = -s; R[:, 2, 2] = c
    return R


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c; R[:, 2, 2] = 1
    return R


AXF = {'x': rotx, 'y': roty, 'z': rotz}

# 链上每关节的**静态**旋转 R0=rotx(rpy0)@roty(rpy1)@rotz(rpy2) 预计算成一对 3x3.
# 旧版每次 FK 都把 R0 按 (N,3,3) 重建(np.full + 3 次 rot + 2 次 @), 且用 einsum
# 做 3x3 乘法 —— 10 关节链每次 FK ~60 次 einsum/数组分配, 是 IK 与 IK 门的热点
# (2026-10-21 计时: 单站 03 等宽求解 18.2s + 走线 IK 8.7s, 绝大部分耗在链式 FK).
# 预计算常量 + 用 @ 代替 einsum, 数值等价(同一批乘法, 只换了算子).
_CHAIN_PRE = []
for _xyz, _rpy, _ax, _lo, _hi in CHAIN:
    _R0 = (rotx(np.array([_rpy[0]]))[0] @ roty(np.array([_rpy[1]]))[0]
           @ rotz(np.array([_rpy[2]]))[0])
    _CHAIN_PRE.append((np.asarray(_xyz, float), _R0, _ax))


def fk_wrist(q, pz):
    """q:(N,10), pz:(N,) -> 腕心位置(N,3), 枪轴(N,3)  (机器人基座系, x朝墙)
    枪轴按机型取: G1=末端+x / 天工3=末端-z(见 _TOOL_COL)."""
    N = q.shape[0]
    R = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
    p = np.zeros((N, 3))
    p[:, 2] = pz
    for i, (xyz, R0, ax) in enumerate(_CHAIN_PRE):
        p = p + R @ xyz                                  # (N,3,3)@(3,)
        R = (R @ R0) @ AXF[ax](q[:, i])
    return p, R[:, :, _TOOL_COL] * _TOOL_SIGN


def fk_jac(q, pz):
    """一次FK同时返回 腕心(N,3), 枪轴(N,3), 位置雅可比(N,3,10), 轴雅可比(N,3,10).
    解析式: d p/dq_i = a_i x (p_end - o_i);  d axis/dq_i = a_i x axis
    其中 a_i = 第i关节轴向量(基系), o_i = 第i关节原点."""
    N = q.shape[0]
    R = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
    p = np.zeros((N, 3))
    p[:, 2] = pz
    e_ax = {'x': np.array([1., 0., 0.]), 'y': np.array([0., 1., 0.]),
            'z': np.array([0., 0., 1.])}
    orgs = np.empty((N, 10, 3)); axv = np.empty((N, 10, 3))
    for i, (xyz, R0, ax) in enumerate(_CHAIN_PRE):
        p = p + R @ xyz
        Rr = R @ R0
        axv[:, i] = Rr @ e_ax[ax]
        orgs[:, i] = p
        R = Rr @ AXF[ax](q[:, i])
    axis = R[:, :, _TOOL_COL] * _TOOL_SIGN
    rel = p[:, None, :] - orgs                       # (N,10,3)
    Jp = np.cross(axv, rel)                          # (N,10,3)
    Ja = np.cross(axv, axis[:, None, :])
    return p, axis, Jp.transpose(0, 2, 1), Ja.transpose(0, 2, 1)


# ---------------- 批量 DLS IK ----------------
# 姿态偏好(零空间软目标): 只在不影响腕心/枪轴任务的前提下把冗余关节拉向
# "人拿喷枪"的自然姿态. w=0 时完全等价旧行为; 由 main() 按 G1W_POSTURE_W 打开.
_BIK_POST = {"w": 0.0, "q": None}


def batch_ik(q0, pz0, p_star, d_star, mode, iters=500, pos_tol=0.004, ax_tol=0.03, pb=None,
             post=None):
    """阻尼最小二乘: 腕心->p_star, 枪轴->d_star. 变量 = q(10)+骨盆高(1).
    纯DLS(无零空间种子拉力: 拉力会在误差大时把解拖离目标并冻结).
    pb=(N,2) 每点骨盆界限(V2 双姿态按点分 stand/crouch/trans); None=按 mode 标量界限(legacy).
    返回 (q, pz, pos_err, axis_err, converged)"""
    N = len(q0)
    X = np.column_stack([q0, pz0]).astype(float)
    if pb is not None:
        pba = np.asarray(pb, float)                     # (N,2) 每点骨盆下/上限
        lo2 = np.column_stack([np.tile(JLO, (N, 1)), pba[:, 0:1]])   # (N,11)
        hi2 = np.column_stack([np.tile(JHI, (N, 1)), pba[:, 1:2]])
    else:
        plo, phi = PELVIS_RANGE[mode]
        lo1 = np.append(JLO, plo); hi1 = np.append(JHI, phi)
    lam = 0.08
    done = np.zeros(N, bool)
    for it in range(iters):
        act = np.where(~done)[0]
        if len(act) == 0:
            break
        Xa = X[act]
        p_cur, ax_cur, Jp, Ja = fk_jac(Xa[:, :10], Xa[:, 10])
        e = np.concatenate([p_star[act] - p_cur, d_star[act] - ax_cur], 1)   # (na,6)
        J = np.empty((len(act), 6, 11))
        J[:, :3, :10] = Jp
        J[:, 3:, :10] = Ja
        J[:, :, 10] = 0.0
        J[:, 2, 10] = 1.0                          # 骨盆高度仅平移 z
        _post_on = ((_BIK_POST["w"] > 0.0 and _BIK_POST["q"] is not None)
                    if post is None else
                    bool(post and _BIK_POST["q"] is not None))
        JJt = np.einsum('nij,nkj->nik', J, J)
        A = JJt + (lam ** 2) * np.eye(J.shape[1])[None]
        y = np.linalg.solve(A, e[..., None])[..., 0]        # (na,6)
        dq = np.einsum('nij,ni->nj', J, y)                  # J^T y = DLS 步
        # 姿态软目标走**任务零空间**: 不改变腕心/枪轴的一阶任务, 只把冗余
        # 关节往自然姿态拉. post=False 时(点级带宽门)完全跳过.
        if _post_on:
            _w = float(_BIK_POST["w"])
            _qp = np.asarray(_BIK_POST["q"], float).reshape(10)
            _na = len(act)
            if pb is not None:
                _pzref = 0.5 * (pba[act, 0] + pba[act, 1])
            else:
                _pzref = np.full(_na, 0.5 * (plo + phi))
            _Ainv = np.linalg.inv(A)
            _Jpinv = np.einsum('nij,njk->nik', J.transpose(0, 2, 1), _Ainv)
            _N = np.eye(11)[None] - np.einsum('nij,njk->nik', _Jpinv, J)
            _post = np.column_stack([
                np.repeat(_qp[None, :], _na, 0) - Xa[:, :10],
                0.5 * (_pzref - Xa[:, 10])])
            dq = dq + _w * np.einsum('nij,nj->ni', _N, _post)
        if pb is not None:
            X[act] = np.clip(Xa + dq, lo2[act], hi2[act])
        else:
            X[act] = np.clip(Xa + dq, lo1[None, :], hi1[None, :])
        p_cur, ax_cur = fk_wrist(X[act, :10], X[act, 10])
        pe = np.linalg.norm(p_star[act] - p_cur, axis=1)
        ae = np.linalg.norm(d_star[act] - ax_cur, axis=1)
        ok = (pe < pos_tol) & (ae < ax_tol)
        done[act[ok]] = True
        lam = max(0.01, lam * 0.99)
    p_fin, ax_fin = fk_wrist(X[:, :10], X[:, 10])
    pe = np.linalg.norm(p_star - p_fin, axis=1)
    ae = np.linalg.norm(d_star - ax_fin, axis=1)
    conv = (pe < pos_tol) & (ae < ax_tol)
    return X[:, :10], X[:, 10], pe, ae, conv


# ---------------- 主流程 ----------------
def main():
    from common import setup_cn_font
    setup_cn_font()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import time as _t; _T0=_t.time()
    def _ph(name):
        nonlocal _T0
        _n=_t.time(); print(f'[耗时] {name}: {_n-_T0:.2f}s', flush=True); _T0=_n
    # 人拿喷枪的自然姿态软目标(腰略转、肘保持弯曲、腕不拧死). 只作为冗余
    # 自由度的偏好, 腕心/枪轴任务优先; G1W_POSTURE_W 可调, 0=关闭.
    _POST_W = float(os.environ.get(
        "G1W_POSTURE_W", "0") or 0.0)
    _POST_Q = np.array([0.55, 0.0, -0.05, -0.30, -0.55, 0.35,
                        -1.45, 0.25, 0.10, 0.35], float)
    _qenv = os.environ.get("G1W_POSTURE_Q", "").strip()
    if _qenv:
        try:
            _v = np.array([float(x) for x in _qenv.replace(";", ",").split(",")
                           if x.strip()], float)
            if _v.size == 10:
                _POST_Q = _v
        except ValueError:
            pass
    _BIK_POST["w"], _BIK_POST["q"] = _POST_W, _POST_Q
    if _POST_W > 0:
        print(f"[姿态偏好] w={_POST_W:.3f} q_pref(deg)="
              + " ".join(f"{v:+.1f}" for v in np.degrees(_POST_Q))
              + " (腰可放宽, 优先让肘/腕自然)")
    meta = json.load(open(os.path.join(IN, "wall_section_meta.json"), encoding="utf8"))
    _ph('读场景meta')
    ws = np.load(os.path.join(IN, "tiangong_workspace.npz" if _ROBOT_ID == "tiangong3"
                            else "g1_workspace.npz"))
    ys_g, zs_g = ws["ys"], ws["zs"]
    _ph('工作区加载')

    # ---------------- 站姿单一模式: 网格与IK种子 ----------------
    DUAL = POSTURE == "dual"
    g_perp = ws[f"{ARM}_stand_y{YAW}_perp"]          # 垂直指向(<=2°)保证区 (θ=90档)
    if _ROBOT_ID == "tiangong3":
        # 纯垂直样本在 10 维关节空间均匀采样下很稀疏(4M 样本 ~1k 个, 2cm 网格有洞)。
        # 对 perp 网格做 2 格(4cm)膨胀, 让等宽求解有连续的候选区; 是否真的可达
        # 由 03 的点级 IK 与最终夹角终检裁决(膨胀造成的假可行会被打回)。
        from scipy.ndimage import binary_dilation
        g_perp = binary_dilation(g_perp, iterations=2)
    g_td = ws[f"{ARM}_stand_y{YAW}_tiltd"]           # 下倾(<=30°)可达 (dir=+1档)
    g_tu = ws[f"{ARM}_stand_y{YAW}_tiltu"]           # 上倾(<=30°)可达 (dir=-1档)
    qsub = ws[f"{ARM}_stand_y{YAW}_qsub"].astype(float)      # (N,11) 末列=骨盆高
    esub = ws[f"{ARM}_stand_y{YAW}_endsub"].astype(float)
    tree_stand = cKDTree(esub[:, :3])
    tree_all = tree_stand                            # 兜底树(仅站姿, 与stand一致)
    qsub_all = qsub
    if DUAL:                                         # V2: 蹲姿网格与种子(02 已算好 *_crouch_* 键)
        g_perp_c = ws[f"{ARM}_crouch_y{YAW}_perp"]
        g_td_c = ws[f"{ARM}_crouch_y{YAW}_tiltd"]
        g_tu_c = ws[f"{ARM}_crouch_y{YAW}_tiltu"]
        qsub_c = ws[f"{ARM}_crouch_y{YAW}_qsub"].astype(float)
        esub_c = ws[f"{ARM}_crouch_y{YAW}_endsub"].astype(float)
        tree_all = cKDTree(np.vstack([esub[:, :3], esub_c[:, :3]]))
        qsub_all = np.vstack([qsub, qsub_c])
        print("[V2双姿态] 蹲姿网格/IK种子已加载(骨盆 0.60~0.70), 执行序: "
              "站姿喷上半 -> 回零位过渡 -> 蹲姿喷下半")

    # 保证区 y 范围(站姿)
    if _ROBOT_ID == "tiangong3":
        if _T3_ANGLED:
            # 斜喷: 下倾/上倾网格的并集才是可用横向范围(perp 网格在 y90 几乎为空)
            _rows = np.where((g_td | g_tu).any(1))[0]
            Y_LO, Y_HI = (float(ys_g[_rows.min()]), float(ys_g[_rows.max()])) \
                if len(_rows) else (-0.60, 0.60)
        else:
            # 纯垂直的 2° 样本在网格里可能整列为空(y90 实测 0 格), 不能用 g_perp 定
            # 横向边界. 用工作区 qsub 中腕平面附近的样本 y 范围作边界(所有姿态),
            # 真正的可行性由 solve_band 的点级 IK 门裁决.
            _ep = esub[:, :3]
            _m = np.abs(_ep[:, 0] - (D_ROBOT - D_WRIST)) < 0.05
            if _m.sum() < 10:      # 极端情况下放宽到全部样本
                _m = np.ones(len(_ep), bool)
            Y_LO, Y_HI = float(_ep[_m, 1].min()), float(_ep[_m, 1].max())
    else:
        yrows = np.where(g_perp.any(1))[0]
        Y_LO, Y_HI = float(ys_g[yrows.min()]), float(ys_g[yrows.max()])
    # 下倾(<=30°)可达的最低腕心高度 -> 可喷下限
    # 天工3 纯垂直: 只能用 perp 网格(不能借下倾把腕心压更低), 下限由法向可达决定
    if _ROBOT_ID == "tiangong3":
        if _T3_ANGLED:
            _zcols = np.where(g_td.any(0))[0]
            z_bot_grid = float(zs_g[_zcols.min()]) if len(_zcols) else 0.30
        else:
            _zcols = np.where(g_perp.any(0))[0]
            z_bot_grid = float(zs_g[_zcols.min()]) if len(_zcols) else 0.70
    else:
        _zcols = np.where(g_td.any(0))[0]
        z_bot_grid = float(zs_g[_zcols.min()]) if len(_zcols) else 0.30
    Z_BOT = max(Z_MIN_ROBOT, z_bot_grid)
    H_MIN_SPRAY = Z_BOT - D_WRIST * np.tan(np.deg2rad(TILT_MAX))
    # 行高序列: 最低行向上取到 k*PITCH + PITCH/2 网格, 最高行 H_TOP, 从低到高
    k_min = int(np.ceil((H_MIN_SPRAY - PITCH / 2) / PITCH - 1e-9))
    k_min = max(k_min, 1)          # 下限钳位: 可喷下限过低时防负行高(轨迹入地)
    H_MIN_ROW = k_min * PITCH + PITCH / 2
    # 天工3 纯垂直: 最低行的"窄带可达"会把整条矩形等宽带拖窄(0.75m 行只有 ~0.2m
    # 横向可行, 却让上面 0.9m 可达的行陪它收窄)。G1W_STAND_HMIN 可抬站姿最低行,
    # 与同事实测范围(世界 0.855~1.605m)对齐。G1 不设则行为不变。
    _shmin = float(os.environ.get("G1W_STAND_HMIN", "0") or 0)
    if _shmin > 0:
        H_MIN_ROW = max(H_MIN_ROW, _shmin)
    hs_seq = list(np.arange(H_MIN_ROW, H_TOP + 1e-9, PITCH))
    if not hs_seq:
        raise RuntimeError(f"行高序列为空: 最低行 {H_MIN_ROW:.2f}m > 最高行 {H_TOP:.2f}m "
                           f"(H_MIN_SPRAY={H_MIN_SPRAY:.3f}, 请检查 Z_BOT/H_TOP 配置)")
    _stand_all = list(hs_seq)                        # 未切分前的完整站姿行表
    if DUAL and CROUCH_TOP:
        hs_seq = [h for h in hs_seq if h > CROUCH_TOP + 1e-9]
        if not hs_seq:
            raise RuntimeError(f"crouch_top={CROUCH_TOP} 过高: 站姿带无剩余行")
        moved = [f"{h:.2f}" for h in _stand_all if h <= CROUCH_TOP + 1e-9]
        print(f"[V2双姿态] 蹲姿上边界 {CROUCH_TOP:.2f}m(用户定稿): 站姿带底缘 {moved} "
              f"归入蹲姿带 -> 站姿 {min(hs_seq):.2f}~{H_TOP:.2f}m 共{len(hs_seq)}行")
    zone_rows = ["stand"] * len(hs_seq)             # 执行序=高度升序(v5 口径)
    H_MIN_SPRAY_MIN = H_MIN_SPRAY
    Z_BOT_C = H_MIN_SPRAY_C = None
    crouch_cands = []
    if DUAL:
        # V2: 蹲姿带下倾最低腕心 -> 理论可喷下限; 行候选=站姿最低行以下全部网格行,
        # 真正保留哪些行由求解段的网格探测决定(理论下限只作参考口径)
        td_cols_c = np.where(g_td_c.any(0))[0]
        z_bot_c = float(zs_g[td_cols_c.min()]) if len(td_cols_c) else np.nan
        Z_BOT_C = max(Z_MIN_ROBOT, z_bot_c)
        H_MIN_SPRAY_C = Z_BOT_C - D_WRIST * np.tan(np.deg2rad(TILT_MAX))
        crouch_cands = sorted(set(
            [round(k * PITCH + PITCH / 2, 2) for k in range(1, k_min)]
            + ([round(h, 2) for h in _stand_all if h <= CROUCH_TOP + 1e-9]
               if CROUCH_TOP else [])))
        # G1W_HMIN_FLOOR: 蹲姿行地板(多工位模式用它钳住深度换带宽 —— 深蹲行
        # 全宽能力弱, 会把等宽带拖窄; 多工位要的是墙宽覆盖, 深度是加分项)
        _hf = float(os.environ.get("G1W_HMIN_FLOOR", "0") or 0)
        if _hf > 0:
            crouch_cands = [h for h in crouch_cands if h >= _hf - 1e-9]
            print(f"[蹲姿地板] G1W_HMIN_FLOOR={_hf:.2f} -> 蹲姿行候选钳到 "
                  f"{crouch_cands}")
        print(f"[V2双姿态] 蹲姿下倾最低腕心z={z_bot_c:.3f} -> 理论可喷下限 {H_MIN_SPRAY_C:.3f}m "
              f"(=Z_BOT_C {Z_BOT_C:.3f} - 0.40*tan30°); 行候选 {crouch_cands}(以网格探测为准)")
    if _ROBOT_ID == "tiangong3":
        if _T3_ANGLED:
            print(f"[保证区] 斜喷(枪轴与墙面夹角 {sorted(_T3_SPRAY_ANGLES, reverse=True)}°, "
                  f"偏航 {_T3_GUN_YAW:+.1f}°) 站姿 y[{Y_LO:+.2f},{Y_HI:+.2f}], "
                  f"最低腕心z={z_bot_grid:.3f} -> Z_BOT={Z_BOT:.3f}")
            print(f"[喷涂质量] 斜喷: FK 墙面夹角须>=60°(倾角<=30°); "
                  f"站姿可喷下限 h>={H_MIN_SPRAY:.3f}m")
        else:
            print(f"[保证区] 纯垂直(枪轴 -z) 站姿 y[{Y_LO:+.2f},{Y_HI:+.2f}], "
                  f"最低腕心z={z_bot_grid:.3f} -> Z_BOT={Z_BOT:.3f}")
            print(f"[喷涂质量] 纯垂直: FK 墙面夹角须>=88°(2° 容差), 行角仅 90°; "
                  f"站姿可喷下限 h>={H_MIN_SPRAY:.3f}m")
    else:
        print(f"[保证区] 站姿 y[{Y_LO:+.2f},{Y_HI:+.2f}], 下倾(<=30°)最低腕心z={z_bot_grid:.3f} "
              f"-> Z_BOT={Z_BOT:.3f}")
        print(f"[喷涂质量] 末端指向与墙面夹角须>=60°(倾角<=30°): 站姿可喷下限 h>={H_MIN_SPRAY:.3f}m "
              f"(= Z_BOT {Z_BOT:.3f} - 0.40*tan30°)")
    print(f"[行高] 站姿最低行 H_MIN_ROW={H_MIN_ROW:.2f}m (=可喷下限向上取到 k*{PITCH}+{PITCH/2} 网格), "
          f"最高行 {H_TOP:.2f}m, 行距 {PITCH}m, 站姿带 {len(hs_seq)} 行: "
          + " ".join(f"{h:.2f}" for h in hs_seq))

    # 机器人横向站位: 工作区中心对准喷涂带中心
    u_center = 0.5 * (STROKE_U[0] + STROKE_U[1])
    u_robot = u_center - 0.5 * (Y_LO + Y_HI)
    print(f"[站位] 机器人横向 u_robot={u_robot:.3f}m (世界y={U0 + u_robot:.3f}m), "
          f"离墙 {D_ROBOT}m (允许范围 {D_ROBOT - 0.04:.2f}~{D_ROBOT + 0.04:.2f})")

    # ---------------- D: 等宽 + 离散行角 + 腕心水平线 联合求解 ----------------
    # 行角θ∈{90,80,70,60}°(行常数, 可行前提下取最大); 腕心每行走严格水平线:
    #   z_w = h + dir*0.40*tan(90°-θ)/cos(yaw) 为行常数; dir=+1 腕在墙点上方
    #   (枪下倾,tiltd网格), dir=-1 腕在下方(枪上倾,tiltu网格); θ=90 时 z_w=h。
    # 天工3 缺省纯垂直(用户 2026-10-22 定稿): 只有 90° 一档, 枪轴全程沿墙法向。
    # 天工3 斜喷(G1W_T3_ANGLED=1): 行角取 _T3_SPRAY_ANGLES, 再叠加绕墙法向的
    # 偏航 _T3_GUN_YAW(绕 z 轴旋转, 不改变"枪轴-墙面夹角=θ"的口径)。
    if _ROBOT_ID == "tiangong3":
        ANG_OPTS = ([(90, +1)] if not _T3_ANGLED else
                    [o for o in [(90, +1),
                                 (80, +1), (80, -1),
                                 (70, +1), (70, -1),
                                 (60, +1), (60, -1)]
                     if o[0] in _T3_SPRAY_ANGLES])
    else:
        ANG_OPTS = [(90, +1), (80, +1), (80, -1), (70, +1), (70, -1),
                    (60, +1), (60, -1)]
    # 指令倾角上限钳 29.5°(非30°): 60°档是最低档, IK 指向容差(~1.7°)内解出 59.6°
    # 会穿 60° 质量线; 目标预留 0.5° 余量后容差内解仍 >=60°, 落点几何差 ~4mm 无感
    _TILT_CMD_MAX = np.deg2rad(29.5)
    _YAW_RAD = np.deg2rad(_T3_GUN_YAW)

    def _phi_of(theta, dirn):
        return -dirn * min(np.deg2rad(90.0 - theta), _TILT_CMD_MAX)

    def _dir_of(theta, dirn):
        """枪轴单位向量(机器人基座系, x朝墙).
        θ=枪轴与墙面夹角 -> |d_x|=sinθ; 偏航 ψ 把"偏离法向的竖直分量"
        绕法向(x轴)转 ψ, 因此 3D 夹角仍严格等于 θ:
            d = (cosα, sinα·sinψ, -dir·sinα·cosψ), α=90°-θ
        ψ=0 时退化为纯俯仰 (cosα, 0, -dir·sinα).
        """
        a = min(np.deg2rad(90.0 - theta), _TILT_CMD_MAX)
        cy, sy = np.cos(_YAW_RAD), np.sin(_YAW_RAD)
        return np.array([np.cos(a), np.sin(a) * sy, -dirn * np.sin(a) * cy])

    def _yoff_of(theta, dirn):
        """腕心相对墙点的横向偏移: target - wrist = t*d, t=D_WRIST/d_x
        -> wrist_y - target_y = -D_WRIST*tanα*sin(偏航), α=90°-θ."""
        a = min(np.deg2rad(90.0 - theta), _TILT_CMD_MAX)
        return -D_WRIST * np.tan(a) * np.sin(_YAW_RAD)

    def _yoff_phi(phi):
        """由带符号俯仰角(phi, 连接段插值值)算同一横移."""
        return -D_WRIST * np.tan(abs(phi)) * np.sin(_YAW_RAD)

    def grid_for(theta, dirn, zmode="stand"):
        if zmode == "crouch":                       # V2: 蹲姿网格
            if theta == 90:
                return g_perp_c
            return g_td_c if dirn > 0 else g_tu_c
        if theta == 90:
            return g_perp
        return g_td if dirn > 0 else g_tu

    def zw_of(h, theta, dirn):
        return h + dirn * D_WRIST * np.tan(np.deg2rad(90.0 - theta)) * np.cos(_YAW_RAD)

    def iy_arr(y_vals):
        # 返回未夹紧的网格索引; 越界由 seg_feasible 判不可行(夹到边缘格会把网格外
        # 坐标误判成可行)
        y_vals = np.asarray(y_vals, float)
        return np.round((y_vals - ys_g[0]) / (ys_g[1] - ys_g[0])).astype(int)

    def iz_of(z_val):
        iz = int(np.round((z_val - zs_g[0]) / (zs_g[1] - zs_g[0])))
        return int(np.clip(iz, 0, len(zs_g) - 1))

    def seg_feasible(h, theta, dirn, a, b, zmode="stand"):
        """水平线段 y_r=u-u_robot (u∈[a,b] 步0.01) 的每个 (y_r,z_w) 都落在对应网格内?
        斜喷时网格是按纯俯仰生成的, 只作乐观判据; 真实可达由点级 IK 门裁决."""
        us = np.arange(a, b + 1e-9, 0.01)
        g = grid_for(theta, dirn, zmode)
        iy = iy_arr(us - u_robot + _yoff_of(theta, dirn))
        if (iy < 0).any() or (iy >= len(ys_g)).any():
            return False                       # 网格外直接不可行(不夹边缘格)
        return bool(g[iy, iz_of(zw_of(h, theta, dirn))].all())

    # ---- 点级真实IK全宽门(用户定稿 2026-10-15: 必须完全等宽, 禁止截断行) ----
    # seg_feasible 的工作区网格是近似: 低蹲行边缘曾"网格判可行、点级IK失败"
    # -> 失败点被丢掉, 行被截断破坏等宽(底部两角漏喷)。本门与主管线同口径:
    # NN-IK 模型种子(锚点同款) -> batch_ik -> 残余点邻居热链救援, 要求 [a,b]
    # 全程 0.02 步采样每点收敛; 已通过的区间记档, 更窄子集直接放行(联合收窄
    # 重解时站姿行不重复检查)。
    _gate_res = {}
    _gate_margin = {}

    def _ik_span_ok(h, theta, dirn, a, b, zmode):
        key = (round(float(h), 3), theta, dirn, zmode)
        for pa, pb_ in _gate_res.get(key, []):
            if pa <= a + 1e-9 and b <= pb_ + 1e-9:
                return True                      # 更宽区间已全过, 子集必过
        # 天工3 纯垂直: 单一最近邻种子太保守(实测 0.8m 跨度被判死, 但独立多种子
        # 测试 48 个种子里常有 20~48 个收敛)。改用 4 邻域种子 + 4cm 粗采样,
        # 只负责"选带宽"; 全点 2cm 的严格校验仍由主管线 IK + 夹角终检负责。
        if _ROBOT_ID == "tiangong3":
            us = np.arange(a, b + 1e-9, 0.04)
            if len(us) < 2:
                us = np.array([a, b])
            zw = zw_of(h, theta, dirn)
            ps = np.column_stack([np.full(len(us), D_ROBOT - D_WRIST),
                                  us - u_robot + _yoff_of(theta, dirn), np.full(len(us), zw)])
            d = np.tile(_dir_of(theta, dirn), (len(us), 1))
            lo, hi = PELVIS_RANGE[zmode]
            pzm = round(0.5 * (lo + hi), 3)
            # NN 种子作首列 + 3 近邻兜底: 保留 0.85m 底行(9 行/0.8m 高)；
            # K=2 虽快 0.3s 但会丢底行(8 行/0.7m)，默认取 4。
            K = max(2, int(os.environ.get("G1W_GATE_K", "4") or 4))
            _, _jj = tree_all.query(ps, k=K)
            q0 = qsub_all[_jj][..., :10].astype(float).reshape(-1, 10)
            pz0 = qsub_all[_jj][..., 10].astype(float).reshape(-1)
            # 第一列种子换成修正轴后重训的 NN 预测(60it 收敛率 57% vs MC 33%，
            # 见 12_train_nn_ik --robot tiangong3 --waist-deg 25)；其余 3 列保留
            # 工作区近邻种子做兜底。
            for _i in range(len(us)):
                _qn = nn_ik(ps[_i], d[_i], robot=_ROBOT_ID, pelvis=pzm,
                            rp=(_WRP if _WRP > 0 else 0.0872665),
                            prefer="angled")
                if _qn is not None:
                    q0[_i * K] = np.asarray(_qn, float)
                    pz0[_i * K] = pzm
            ps_r = np.repeat(ps, K, axis=0)
            d_r = np.repeat(d, K, axis=0)
            # 门必须按 zmode 的骨盆域判(dual 蹲姿带不能拿站姿 0.96~0.99 去解)
            pb_r = np.tile(np.array([lo, hi], float), (len(ps_r), 1))
            qf, pf, pe, ae, cv = batch_ik(q0, pz0, ps_r, d_r, zmode,
                                          iters=450, pos_tol=0.004, ax_tol=0.03,
                                          pb=pb_r, post=False)
            cv2 = cv.reshape(len(us), K)
            cv_any = cv2.any(1)
            # 关节裕量只作"角度偏好", 不作硬拒绝: 90° 裕量差时让 80/70/60 排前面;
            # 若所有档都差, 仍按 θ 降序解(否则整带会被踢空, 见 2026-10-26 实测).
            jm = np.minimum(qf - JLO[None, :], JHI[None, :] - qf).min(1)
            jm = jm.reshape(len(us), K)
            jm_best = np.where(cv2, jm, -np.inf).max(1)
            _gate_margin[key] = float(jm_best.min())
            ok = bool(cv_any.all())
            if ok:
                _gate_res.setdefault(key, []).append((a, b))
            elif os.environ.get("G1W_GATE_DBG"):
                print(f"[门诊断·t3] h={h:.2f} {theta}° [{a:.3f},{b:.3f}] {zmode}: "
                      f"conv {int(cv_any.sum())}/{len(us)} "
                      f"margin min {jm_best.min():.3f} (阈值 {_ANGLE_MARGIN:.3f}) "
                      f"失败u={[round(float(us[i]),3) for i in np.where(~cv_any)[0][:6]]}")
            return ok
        us = np.arange(a, b + 1e-9, 0.02)       # 与点生成同步长
        zw = zw_of(h, theta, dirn)
        ps = np.column_stack([np.full(len(us), D_ROBOT - D_WRIST),
                              us - u_robot + _yoff_of(theta, dirn), np.full(len(us), zw)])
        d = np.tile(_dir_of(theta, dirn), (len(us), 1))
        lo, hi = PELVIS_RANGE[zmode]
        pzm = round(0.5 * (lo + hi), 3)
        pb = np.column_stack([np.full(len(us), lo), np.full(len(us), hi)])
        # 种子: NN 模型逐点(主管线锚点 tier1 同款); 模型缺席的点回退 MC 最近邻
        q0 = np.zeros((len(us), 10))
        _j = tree_all.query(ps)[1]
        mc = qsub_all[_j][:, :10].astype(float)
        pz_mc = qsub_all[_j][:, 10].astype(float)
        n_nn = 0
        for i in range(len(us)):
            # 天工3 的 NN 模型是按旧 +x 枪轴训练的, 纯垂直(-z)目标下种子会把解带偏;
            # 直接用工作区最近邻 q 作种子(位置分布正确, 姿态交给 DLS 收敛)。
            qn = (None if _ROBOT_ID == "tiangong3" else
                  nn_ik(ps[i], d[i], robot=_ROBOT_ID, pelvis=pzm,
                        rp=(_WRP if _WRP > 0 else 0.0872665)))
            if qn is not None:
                q0[i] = np.asarray(qn, float)
                n_nn += 1
            else:
                q0[i] = mc[i]
        pz0 = np.full(len(us), pzm)
        # 注意: 门求解强度必须**不超过主管线**(NN种子+300it+热链), 否则会放行
        # 主管线解不动的带宽 -> 生成端出现不可达点(实测: 加强版门放行 0.596
        # 后主管线 15 点未收敛)。门的职责是"选主管线舒服的带宽", 不是炫技。
        qf, pf, pe, ae, cv = batch_ik(q0.copy(), pz0, ps, d, "stand",
                                      iters=300, pb=pb, post=False)
        # 残余点热链救援(样条插值在主管线里的角色): 从已收敛邻居种子逐点外推
        for _sweep in range(2):
            still = np.where(~cv)[0]
            if not len(still) or len(still) > max(3, len(us) // 4):
                break
            for i in still:
                nbs = [k for k in (i - 1, i + 1) if 0 <= k < len(us) and cv[k]]
                if not nbs:
                    continue
                k = nbs[0]
                q2, p2, _, _, c2 = batch_ik(qf[k][None].copy(),
                                            np.array([pf[k]]), ps[i:i + 1],
                                            d[i:i + 1], "stand", iters=400,
                                            pb=pb[i:i + 1], post=False)
                if c2[0]:
                    qf[i], pf[i], cv[i] = q2[0], p2[0], True
        ok = bool(cv.all())
        if ok:
            _gate_res.setdefault(key, []).append((a, b))
        elif os.environ.get("G1W_GATE_DBG"):
            print(f"[门诊断] h={h:.2f} {theta}° dir={dirn:+d} [{a:.3f},{b:.3f}] {zmode}: "
                  f"conv {int(cv.sum())}/{len(us)} NN种子 {n_nn} pe_max {pe.max():.4f} "
                  f"ae_max {ae.max():.4f} 失败点u={[round(float(us[i]),3) for i in np.where(~cv)[0][:6]]}")
        return ok

    U_C = 0.5 * (STROKE_U[0] + STROKE_U[1])             # 统一区间中心(默认(0.005,0.715)->0.36)

    def solve_band(rows_h, zmode, tag, fixed=None, ik_gate=True, w0=0.70,
                   feas="grid"):
        """单姿态带等宽求解: 带内统一u区间(中心U_C, clip到STROKE_U, 两端内收0.02m),
        z_w 随行高严格递增(数值保护间隔0.005m), 行角θ取可行最大档(回溯).
        V2: 蹲姿带以站姿带区间为准(fixed) —— 两带带宽不一致墙面覆盖对不齐(用户定稿),
        站姿带是窄的一方, 对齐只收窄蹲姿带. 返回 (W, u_lo, u_hi, assign).
        ik_gate: 网格可行后还须点级真实IK全宽(2026-10-15 用户定稿: 完全等宽,
        禁止"网格过/点级败"的截断行); w0: 联合重解时的起点宽度(逐步收窄用).
        feas="ik": 行可行性判据直接用点级IK门(网格过或IK门过都算) —— 蹲姿低行
        网格保守判不可行, 但点级IK(骨盆全域)实际可达, 必须以真实可达为准,
        否则低行会被甩给"底部延伸窄条"破坏等宽."""
        _row_feas = ((lambda h, t, d, a, b:
                      seg_feasible(h, t, d, a, b, zmode) or _ik_span_ok(h, t, d, a, b, zmode))
                     if feas == "ik" else
                     (lambda h, t, d, a, b: seg_feasible(h, t, d, a, b, zmode)))
        W = w0
        while True:
            if fixed is not None:
                ulo, uhi = fixed[0], fixed[1]
            elif _ANCHOR_LEFT:
                # V5 逐站贴合: 左缘钉在请求带左端(内收 0.04 后), 宽度只从右收 ——
                # 收窄/收紧重解都不动左缘, 站间衔接严格无缝
                _lo_pin = STROKE_U[0] + 0.04
                ulo, uhi = _lo_pin, min(STROKE_U[1] - 0.04, _lo_pin + W - 0.08)
            else:
                raw_lo = max(STROKE_U[0], U_C - W / 2)  # 区间clip到[0.005,0.715]
                raw_hi = min(STROKE_U[1], U_C + W / 2)
                ulo, uhi = raw_lo + 0.04, raw_hi - 0.04  # 两端各内收0.04m(腰yaw限位后极缘点需更多余量)
            if fixed is None and not _ANCHOR_LEFT:
                # 逐行可及区常不以请求带中心对称 —— 天工3 实测: 站姿逐行可行区
                # 中心比全局保证区中心偏 ~13cm, 请求带又比可及带宽(1m 墙给到
                # 0.94m), 于是"以 U_C 为中心往两侧缩"永远缩不出可行带: 越缩越
                # 窄(0.86 -> 0.19 <0.2m 下限直接报错)。居中等宽不可行时, 允许
                # **整带左右平移**再判行(只加不取代: 居中可行时行为与旧版一致)。
                # 平移量按 2cm 步长到 ±16cm, 足以覆盖天工3/G1 的保证区不对称度。
                if W <= _W_SHIFT_MAX and (uhi - ulo) >= MIN_BAND_W - 1e-6:
                    _cw = uhi - ulo
                    _ok0 = all(any(_row_feas(h, t, d, ulo, uhi) for t, d in ANG_OPTS)
                               for h in rows_h)
                    if not _ok0:
                        for _sh in _W_SHIFTS:
                            _l2 = ulo + _sh
                            _h2 = _l2 + _cw
                            if _l2 < STROKE_U[0] + 0.04 - 1e-9 or \
                                    _h2 > STROKE_U[1] - 0.04 + 1e-9:
                                continue
                            if all(any(_row_feas(h, t, d, _l2, _h2)
                                       for t, d in ANG_OPTS) for h in rows_h):
                                if os.environ.get("G1W_SOLVE_DBG"):
                                    print(f"[求解·平移] {tag} 带整体平移 "
                                          f"{_sh:+.2f}m -> [{_l2:.3f},{_h2:.3f}]")
                                ulo, uhi = _l2, _h2
                                break
            if fixed is None and (uhi - ulo) < MIN_BAND_W - 1e-6:
                # 宽度下限(用户定稿 0.2m): 收窄只会更窄, 到下限即停并报错 ——
                # 以前能一路收到 W=0.05 收出倒挂带(宽 0.01m), 既喷不出东西
                # 也不能拿去规划工位。
                _req_w = (STROKE_U[1] - 0.04) - (STROKE_U[0] + 0.04)
                _why = (f"请求带本身宽 {_req_w:.3f}m 就低于下限"
                        if _req_w < MIN_BAND_W - 1e-6
                        else f"收窄到 {uhi - ulo:.3f}m 仍不可行")
                raise RuntimeError(
                    f"喷涂带宽度下限 {MIN_BAND_W:.2f}m: {tag} 段 [{ulo:.3f},{uhi:.3f}]"
                    f"(宽 {uhi - ulo:.3f}m) —— {_why} —— "
                    f"请放宽腰限/调整站位/降低 h_top, 或换更宽的墙")
            if os.environ.get("G1W_SOLVE_DBG"):
                print(f"[求解·迭代] {tag} W={W:.2f} ulo={ulo!r} uhi={uhi!r} "
                      f"宽={uhi-ulo!r} rows={[round(float(h),2) for h in rows_h]}")
            feas_rows = []                               # 每行可行(θ,dir)列表(ANG_OPTS已θ降序)
            ok = True
            for h in rows_h:
                opts = [(t, d) for t, d in ANG_OPTS if _row_feas(h, t, d, ulo, uhi)]
                if not opts:
                    ok = False
                    break
                _pref = _ANGLE_FOR_ROW.get(round(float(h), 2))

                def _opt_key(o, _h=h, _zm=zmode, _pf=_pref):
                    _m = _gate_margin.get((round(float(_h), 3), o[0], o[1], _zm), -1.0)
                    _good = 0 if (_ANGLE_MARGIN <= 0 or _m >= _ANGLE_MARGIN) else 1
                    _score = (max(0.0, _m) + _ANGLE_BIAS * (o[0] / 90.0)
                              if _m > -0.5 else _ANGLE_BIAS * (o[0] / 90.0))
                    return (0 if (_pf is None or o[0] == _pf) else 1,
                            _good, -_score, -o[0])

                if _pref is not None or _ROBOT_ID == "tiangong3":
                    opts.sort(key=_opt_key)
                feas_rows.append(opts)
            assign = None
            if ok:
                # 叠层单调(用户定稿): 带内 z_w 随行高严格递增, θ尽量大 -> 回溯分配
                n_r = len(feas_rows)
                assign = [None] * n_r

                def bt(i, z_prev):
                    if i == n_r:
                        return True
                    for theta, dirn in feas_rows[i]:
                        z = zw_of(rows_h[i], theta, dirn)
                        # 竖直列模式不要求 z_w 递增: 那是水平行叠层防碰的约束; 列内
                        # 沿高度连续扫过整段, 顶段上仰时腕心自然回落(wrist上限), 无害
                        # 天工3 斜喷: 下倾段(wrist高于墙点)接上倾段(wrist低于墙点)
                        # 时 z_w 必然回落, 这是 60° 档扩到顶行的必要形态; 连接段
                        # 方向在两行之间插值, 腕心连续, 不再强制叠层递增.
                        if i == 0 or STROKE_DIR == "vertical" or _T3_ANGLED \
                                or z > z_prev + 0.005 - 1e-9:
                            assign[i] = (theta, dirn)
                            if bt(i + 1, z):
                                return True
                            assign[i] = None
                    return False

                if bt(0, -9.9):
                    if not ik_gate:
                        break
                    _bad = [h for h, (_t, _d) in zip(rows_h, assign)
                            if not _ik_span_ok(h, _t, _d, ulo, uhi, zmode)]
                    if not _bad:
                        break
                    print(f"[等宽·IK门] W={W:.2f} {tag} 行 "
                          + " ".join(f"{_h:.2f}" for _h in _bad)
                          + " 点级IK不全宽 -> 该带宽不承认, 继续收窄")
                    assign = None
            if fixed is not None:
                for h in rows_h:
                    opts = [(t, d, round(zw_of(h, t, d), 3)) for t, d in ANG_OPTS
                            if seg_feasible(h, t, d, max(STROKE_U[0], U_C - 0.1),
                                            min(STROKE_U[1], U_C + 0.1), zmode)]
                    print(f"[诊断] h={h:.2f}({zmode}) 可行档(W~0.2): {opts}")
                raise RuntimeError(f"等宽求解失败({tag}): 固定区间[{fixed[0]:.3f},{fixed[1]:.3f}]"
                                   f"下存在无可行(θ,dir)或z_w不递增的行!")
            W -= 0.01
            if W < 0.05:
                for h in rows_h:
                    opts = [(t, d, round(zw_of(h, t, d), 3)) for t, d in ANG_OPTS
                            if seg_feasible(h, t, d, max(STROKE_U[0], U_C - 0.1),
                                            min(STROKE_U[1], U_C + 0.1), zmode)]
                    print(f"[诊断] h={h:.2f}({zmode}) 可行档(W~0.2): {opts}")
                raise RuntimeError(f"等宽联合求解失败({tag}): "
                                   f"无W使每行存在可行(θ,dir)且z_w严格递增!")
        return round(uhi - ulo + 0.04, 2), round(ulo, 3), round(uhi, 3), list(assign)

    if STROKE_DIR == "vertical":
        # V3 竖直列: 阶梯加密 0.05m; 站姿底从 0.70 起探(低端不可行逐档抬高),
        # 蹲姿顶=站姿底+2cm(两带重叠防水平漏带: 列内连续, 带间是水平缝必须重叠)
        PV = 0.05
        _a = max(STROKE_U[0], U_C - 0.1); _b = min(STROKE_U[1], U_C + 0.1)
        def _probe(h, zm):
            return any(seg_feasible(h, t, d, _a, _b, zm) for t, d in ANG_OPTS)
        _vs = [round(float(h), 2) for h in np.arange(0.70, H_TOP + 1e-9, PV)]
        while _vs and not _probe(_vs[0], "stand"):
            _vs.pop(0)
        hs_seq = _vs
        zone_rows = ["stand"] * len(hs_seq)
        if DUAL:
            _ct = round(hs_seq[0] + 0.06, 2)
            _vc = [round(float(h), 2) for h in np.arange(0.25, _ct + 1e-9, PV)]
            while _vc and not _probe(_vc[-1], "crouch"):
                _vc.pop()
            crouch_cands = _vc
        print(f"[V3竖直列] 阶梯pitch {PV}m: 站姿 {hs_seq[0]:.2f}~{hs_seq[-1]:.2f}"
              + (f" / 蹲姿 {crouch_cands[0]:.2f}~{crouch_cands[-1]:.2f}"
                 f"(带重叠 {crouch_cands[-1] - hs_seq[0]:.2f}m 防漏带)" if DUAL else ""))
    # 顶部主行保护(t3 0-2m KPI): 顶行在宽区间全档不可行(如 h=1.95 上仰超站姿直腿极限)
    # 会把 solve_band 的 W 一路拖垮 -> 从顶逐行踢出, 踢出的行交给顶部延伸带窄条补喷
    _top_ext_cands = []

    def _row_wide_ok(h):
        # 探测区间 = 以 U_C 为中心的实际求解窗口(STROKE_U 两端内收 0.04), 宽度
        # 上限 0.54(旧"主带目标带宽"口径, 宽带/整墙探测时保持旧语义)。
        # 2026-10-21 多工位 2m 墙实测: 条带 0.48(实际窗口 0.49)时, 旧固定 ±0.54
        # 探测把跨得满 0.49 窗口的顶行 h=1.45 误杀踢出主带 —— G1 无顶延伸带,
        # 顶部 10cm 直接漏喷。探测就该测"这行能不能跨满本带", 而不是与带宽
        # 无关的常数; 但也不能只取左缘窗口(整墙阶段A 时 U_C 在墙心, 窗口须
        # 跟着 U_C 走, 否则全行误杀, 12:00 实测踩中)。
        # V5 左钉模式: 窗口本来就左钉, 探测同款。
        if _ANCHOR_LEFT:
            _a = STROKE_U[0] + 0.04
            _b = min(STROKE_U[1] - 0.04, _a + 0.54)
        else:
            _a = max(STROKE_U[0] + 0.04, U_C - 0.27)
            _b = min(STROKE_U[1] - 0.04, U_C + 0.27, _a + 0.54)
        if _ROBOT_ID == "tiangong3":
            # 纯垂直的网格样本太稀疏, 用点级 IK 门判"这行能不能跨满探测窗口";
            # 斜喷模式逐档试(60°上仰能把顶行腕心压更低, 是扩高的主力)
            if _T3_ANGLED:
                return any(_ik_span_ok(h, t, d, _a, _b, "stand")
                           for t, d in ANG_OPTS)
            return _ik_span_ok(h, 90, +1, _a, _b, "stand")
        return any(seg_feasible(h, t, d, _a, _b, "stand") for t, d in ANG_OPTS)
    while hs_seq and not _row_wide_ok(hs_seq[-1]):
        _top_ext_cands.insert(0, hs_seq.pop())
    if _top_ext_cands:
        print(f"[顶保护] 顶行 {['%.2f' % h for h in _top_ext_cands]} 宽区间不可行, "
              f"移出主带(交顶部延伸带探宽); "
              + (f"主带顶行 {hs_seq[-1]:.2f}m" if hs_seq else "主带已空(全行交延伸带)"))
    # 底部行保护(与顶保护对称, 2026-10-21 天工3 实测): 最低行横向够不到一个
    # 有效带宽时(天工3 站姿 0.9m 站位下 h=0.65 的腕心要压到骨盆下 32cm, 横向
    # 只剩 0.04m), 它会把整个等宽 W 拖垮 —— 0.86 -> 0.19 <0.2m 下限直接报错。
    # 判据用"该行任取档的横向可行区最长段 < MIN_BAND_W", 不误伤 G1 底部
    # 0.35/0.45(那两行有 ~0.36m 延伸窄带, 走延伸带机制, 不进主带)。
    def _row_span(h, zmode="stand"):
        if _ROBOT_ID == "tiangong3":
            # 纯垂直: 网格太稀疏, 以点级 IK 判该行能否跨出最小带宽(0.2m);
            # 斜喷: 90° 不行时允许 80/70/60 接管(底部 0.55~0.75m 靠 60/70)
            _a = max(STROKE_U[0] + 0.04, U_C - 0.10)
            if _T3_ANGLED:
                return (MIN_BAND_W
                        if any(_ik_span_ok(h, t, d, _a, _a + MIN_BAND_W, zmode)
                               for t, d in ANG_OPTS) else 0.0)
            return (MIN_BAND_W if _ik_span_ok(h, 90, +1, _a, _a + MIN_BAND_W,
                                              zmode) else 0.0)
        ok = np.zeros(len(ys_g), bool)
        for _t, _d in ANG_OPTS:
            ok |= grid_for(_t, _d, zmode)[:, iz_of(zw_of(h, _t, _d))]
        best = cur = 0
        for _v in ok:
            cur = cur + 1 if _v else 0
            best = max(best, cur)
        return best * float(ys_g[1] - ys_g[0])
    _bot_dropped = []
    while len(hs_seq) > 1 and _row_span(hs_seq[0]) < MIN_BAND_W - 1e-9:
        _bot_dropped.append(hs_seq.pop(0))
    if _bot_dropped:
        print(f"[底保护] 底行 {['%.2f' % h for h in _bot_dropped]} 横向可行区不足 "
              f"{MIN_BAND_W:.2f}m, 移出主带(该高度不喷, 要覆盖用蹲姿/更近站位); "
              f"主带底行 {hs_seq[0]:.2f}m")
    # ---- 联合等宽求解(用户定稿 2026-10-15: 必须完全等宽) ----
    # 站姿带定区间后, 蹲姿带必须在同一区间"点级IK全宽"; 不满足则联合带宽整体
    # 收窄重解 —— 替代旧行为的"低行边缘点丢弃/截断"(底部两角漏喷)。
    # 带宽下限 _W_JOINT_MIN: 收到下限仍有行不达标 -> 踢掉最深的蹲姿行(交底部
    # 延伸带窄条补喷, 与 t3 顶部延伸同哲学), 带宽重置重解 —— 防止个别深蹲行
    # 把整带拖到不可用的窄带(2026-10-15 t3 实测: 深行 0.11m 可达会拖垮全带)。
    _W_JOINT_MIN = 0.42   # W 口径(区间≈W-0.05): 下限之下宁可踢深蹲行(延伸窄条),
                          # 不把整带拖到不可用的窄带(t3 实测 0.36 会收到区间 0.27)
    # G1W_WMAX: 联合带宽上限(外层闭环重解用 —— 站点发现走线点有 IK 失败时,
    # 按上次带宽逐步收紧重跑本脚本, 直到主管线全点收敛 = 完全等宽的最终裁决)
    _env_cap = float(os.environ.get("G1W_WMAX", "0") or 0)
    _w_cap = _env_cap or 0.70
    # 天工3 的请求墙带可以 >0.70(同事 0.8m 覆盖): 不能再用 G1 的 0.70 硬上限,
    # 否则 solver 从 W=0.70 起收, 内窗最多 0.62 —— 2026-10-22 实测卡在这里。
    # 但外层闭环显式传 G1W_WMAX(收紧重解)时必须**优先用它**: 旧写法 max(env, 墙宽)
    # 会把 0.83 的 cap 又抬回 0.90, 重试 6 次全在同一带宽原地打转(右端 3 点永远
    # 切不掉, 21 拒绝导出)。G1 保持原 0.70 上限。
    if _ROBOT_ID == "tiangong3" and not _env_cap:
        _w_cap = max(_w_cap, STROKE_U[1] - STROKE_U[0])
    # IK 门准入仅 G1(用户等宽场景): t3 深蹲行主管线蹲姿骨盆域解不动, 放进主带
    # 反而把带宽拖垮 —— t3 维持网格准入+底部延伸窄条(2026-10-14 已接受形态)
    _ik_admit = (_ROBOT_ID == "g1")
    _w_start = (min(0.70, _w_cap) if _ROBOT_ID != "tiangong3" else _w_cap)
    _w0, _kicked = _w_start, []
    hs_crouch = None
    Wc = u_lo_c = u_hi_c = assign_c = None
    if not hs_seq:
        raise RuntimeError(
            "主带为空: 顶/底保护把所有行都移出了(点级 IK 门判不可行). "
            "检查腰限/关节安全裕量/带宽/站位, 或降低 h_top; "
            "若刚打开姿态偏好, 先确认点级门未叠姿态(本版已 post=False).")
    # ---- 斜喷角度排布(用户 2026-10-26: 60/70/80 逐点可辨) ----
    # auto  = 每行取可行最大角(旧行为, 实测 0.70m 站位下全是 80°)
    # bands = 按行高从下到上均分: 60°(下) -> 70°(中) -> 80°(上)
    # cycle = 从下到上循环 60/70/80
    # fixed:NN = 全部固定 NN 度
    _ANGLE_SCHEDULE = (os.environ.get("G1W_ANGLE_SCHEDULE", "auto") or "auto").strip().lower()
    _ANGLE_FOR_ROW = {}
    if _T3_ANGLED and _ANGLE_SCHEDULE != "auto":
        _rows_s = sorted(hs_seq)
        if _ANGLE_SCHEDULE.startswith("fixed"):
            try:
                _fa = int(float(_ANGLE_SCHEDULE.split(":", 1)[1]))
            except (IndexError, ValueError):
                raise SystemExit(f"[配置] G1W_ANGLE_SCHEDULE={_ANGLE_SCHEDULE!r} 需写成 fixed:60")
            if _fa not in _T3_SPRAY_ANGLES:
                raise SystemExit(f"[配置] fixed:{_fa} 不在 G1W_SPRAY_ANGLES={_T3_SPRAY_ANGLES}")
            _ANGLE_FOR_ROW = {round(float(h), 2): _fa for h in _rows_s}
        else:
            _asc = sorted(_T3_SPRAY_ANGLES)
            if _ANGLE_SCHEDULE == "bands":
                _n = len(_rows_s); _k = len(_asc)
                for _i, _h in enumerate(_rows_s):
                    _ANGLE_FOR_ROW[round(float(_h), 2)] = _asc[min(_k - 1, _i * _k // max(1, _n))]
            elif _ANGLE_SCHEDULE == "cycle":
                for _i, _h in enumerate(_rows_s):
                    _ANGLE_FOR_ROW[round(float(_h), 2)] = _asc[_i % len(_asc)]
            elif _ANGLE_SCHEDULE == "ramp":
                # 从最低行向上每行升一档: 60/70/80/90, 之后固定 90.
                # 用户 2026-10-26: 90° 最佳; 低行 90° 够不到/姿态别扭才用斜角,
                # 且相邻行最多差一档, 避免 70->90 一次 20° 换支.
                _base_h = float(min(_rows_s))
                for _h in _rows_s:
                    _k = int(round((float(_h) - _base_h) / max(PITCH, 1e-9)))
                    _ANGLE_FOR_ROW[round(float(_h), 2)] = _asc[min(len(_asc) - 1, max(0, _k))]
            else:
                raise SystemExit(f"[配置] 未知 G1W_ANGLE_SCHEDULE={_ANGLE_SCHEDULE!r} "
                                 "(auto/bands/cycle/fixed:NN)")
        print("[斜喷排布] " + " ".join(f"{h:.2f}m->{_ANGLE_FOR_ROW[round(float(h),2)]}°"
                                     for h in _rows_s))
    # 控制台闭环降档: 上一轮某行出现 >0.6rad 换支时, 该行角度降一档重解
    # (90->80->70->60). 这是"用角度避开奇异点"的反馈通道; 降到底仍有跳变
    # 再由控制台收紧带宽.
    _DEG_ROWS_ENV = os.environ.get("G1W_DOWNGRADE_ROWS", "").strip()
    if _T3_ANGLED and _DEG_ROWS_ENV:
        _asc = sorted(_T3_SPRAY_ANGLES)
        _chg = []
        for _tok in _DEG_ROWS_ENV.split(","):
            if not _tok.strip():
                continue
            try:
                _h = round(float(_tok), 2)
            except ValueError:
                continue
            _cur = _ANGLE_FOR_ROW.get(_h, 90)
            _idx = _asc.index(_cur) if _cur in _asc else 0
            _new = _asc[max(0, _idx - 1)]
            if _new != _cur:
                _ANGLE_FOR_ROW[_h] = _new
                _chg.append(f"{_h:.2f}m:{_cur}->{_new}")
        if _chg:
            print("[斜喷降档] " + " ".join(_chg) + " (避开换支/奇异点)")
    # 控制台显式指定某行角度(闭环降档用): "1.05:70,0.95:80"
    _FORCE_ENV = os.environ.get("G1W_ANGLE_FORCE", "").strip()
    if _T3_ANGLED and _FORCE_ENV:
        _fchg = []
        for _tok in _FORCE_ENV.split(","):
            if ":" not in _tok:
                continue
            _hs, _as = _tok.split(":", 1)
            try:
                _h = round(float(_hs), 2); _a = int(float(_as))
            except ValueError:
                continue
            if _a in _T3_SPRAY_ANGLES:
                _ANGLE_FOR_ROW[_h] = _a
                _fchg.append(f"{_h:.2f}m->{_a}°")
        if _fchg:
            print("[斜喷强制角] " + " ".join(_fchg) + " (控制台闭环)")
    while True:
        # 站姿带: G1 用网格判据(历次运行站姿行均全宽, 无截断问题); 天工3 纯垂直
        # 的 2° 样本在 10 维关节空间太稀疏(4M 样本网格有洞), 改用点级 IK 门直接
        # 判全宽可行(feas="ik" + ik_gate), 由真实 IK 决定带宽。
        _t3 = (_ROBOT_ID == "tiangong3")
        W, u_lo, u_hi, assign_s = solve_band(
            hs_seq, "stand", "站姿带", w0=_w0,
            ik_gate=_t3, feas=("ik" if _t3 else "grid"))
        if not DUAL:
            break
        cand = [h for h in crouch_cands if h not in _kicked]
        hs_crouch = [h for h in cand
                     if any(seg_feasible(h, t, d, u_lo, u_hi, "crouch")
                            or (_ik_admit and
                                _ik_span_ok(h, t, d, u_lo, u_hi, "crouch"))
                            for t, d in ANG_OPTS)]
        if not hs_crouch:
            raise RuntimeError(f"V2双姿态: 蹲姿在站姿区间[{u_lo:.3f},{u_hi:.3f}]下无可行行, "
                               "请检查 02 蹲姿工作区/站位配置")
        try:
            Wc, u_lo_c, u_hi_c, assign_c = solve_band(
                hs_crouch, "crouch", "蹲姿带", fixed=(u_lo, u_hi),
                feas=("ik" if _ik_admit else "grid"))
            break
        except RuntimeError:
            if W - 0.01 >= _W_JOINT_MIN:
                _w0 = W - 0.01
                print(f"[等宽重试] 蹲姿带在站姿区间[{u_lo:.3f},{u_hi:.3f}]无法点级全宽"
                      f" -> 联合带宽收窄到 W={_w0:.2f} 重解")
                continue
            _kick = min(cand)          # 最深蹲姿行踢出主带(底部延伸带窄条接管)
            _kicked.append(_kick)
            _w0 = _w_start
            print(f"[等宽·踢行] 带宽已到下限 {_W_JOINT_MIN:.2f}m, 深蹲行 h={_kick:.2f}"
                  f"仍无法全宽 -> 踢出主带(交底部延伸带), 重解")
    row_params = []
    for h, (theta, dirn) in zip(hs_seq, assign_s):
        row_params.append(dict(h=float(h), z_w=float(zw_of(h, theta, dirn)),
                               angle_deg=int(theta), dir=int(dirn), zone="stand",
                               u_lo=u_lo, u_hi=u_hi))
    # ---- 顶部延伸带(t3 0-2m KPI 2026-10-14): 主带顶行以上, 60°上仰+站姿直腿 ----
    # 逐行 IK 探宽(先宽后窄), 以自身可行窄宽补喷(窄于主带, 顶部只喷可达窄条;
    # 实测 1.90 行 ~0.10m, 1.95 物理不可行) —— 顶到 min(H_TOP, 运动学极限)
    # 延伸候选 = 被踢网格行 ∪ 主带顶以上的半步距(0.05)行 —— 网格是 k*0.1+0.05,
    # 1.90 这类可达高度不在网格上, 半步补行让顶部覆盖尽量贴近 H_TOP
    _top_cands = sorted(set(
        [round(float(_h), 2) for _h in _top_ext_cands]
        + [round(float(_h), 2)
           for _h in np.arange(hs_seq[-1] + 0.05, H_TOP + 1e-9, 0.05)]
           ) if hs_seq else sorted({round(float(_h), 2) for _h in _top_ext_cands}))
    if _ROBOT_ID == "tiangong3" and _top_cands:
        from scipy.spatial import cKDTree as _cKDTree_t
        _ws_t = np.load(os.environ.get(
            "G1W_WS", os.path.join(IN, "tiangong_workspace.npz" if _ROBOT_ID == "tiangong3"
                                   else "g1_workspace.npz")), allow_pickle=True)
        _qsub_t = np.vstack([_ws_t[f"right_{_m}_y{YAW}_qsub"].astype(float)
                             for _m in ("stand", "crouch")])
        _tree_t = _cKDTree_t(np.vstack([_ws_t[f"right_{_m}_y{YAW}_endsub"]
                                        .astype(float)[:, :3] for _m in ("stand", "crouch")]))
        _d_top = np.array([np.cos(_phi_of(90, +1)), 0.0, np.sin(_phi_of(90, +1))])
        _ext_top = []
        for _h in _top_cands:
            _got = None
            for _theta, _dirn in ANG_OPTS:                 # 斜喷: 60°上仰优先补顶
                if _got is not None:
                    break
                _zw = float(zw_of(_h, _theta, _dirn))
                _d = _dir_of(_theta, _dirn)
                for _W in (0.40, 0.30, 0.20, 0.15, 0.10):  # 先宽后窄
                    if _got is not None:
                        break
                    _a = max(STROKE_U[0], U_C - _W / 2) + 0.02
                    _b = min(STROKE_U[1], U_C + _W / 2) - 0.02
                    if _b - _a < _W - 0.05:
                        continue
                    _us = np.arange(_a, _b + 1e-9, 0.02)
                    _ps = np.column_stack([np.full(len(_us), D_ROBOT - D_WRIST),
                                           _us - u_robot + _yoff_of(_theta, _dirn),
                                           np.full(len(_us), _zw)])
                    _j = _tree_t.query(_ps)[1]
                    _sq = _qsub_t[_j][:, :10].copy()
                    for _pz in (0.985, 0.975, 0.96):       # 站姿带内骨盆档
                        _pb = np.column_stack([np.full(len(_us), _pz - 0.012),
                                               np.full(len(_us), _pz + 0.012)])
                        _, _, _, _, _cv = batch_ik(_sq.copy(), np.full(len(_us), _pz),
                                                   _ps, np.tile(_d, (len(_us), 1)),
                                                   "stand", iters=600, pb=_pb)
                        if _cv.all():
                            _got = dict(h=round(float(_h), 2), z_w=_zw,
                                        angle_deg=int(_theta), dir=int(_dirn),
                                        zone="stand", u_lo=round(_a, 3), u_hi=round(_b, 3),
                                        pz_band=(_pz - 0.012, _pz + 0.012))
                            break
            if _got is not None:
                _ext_top.append(_got)
                print(f"[顶延伸] h={_h:.2f}m {_got['angle_deg']}°"
                      f"{'下倾' if _got['dir'] > 0 else '上倾'} 窄条宽 "
                      f"{(_got['u_hi']-_got['u_lo']):.2f}m "
                      f"u[{_got['u_lo']:.3f},{_got['u_hi']:.3f}] pz~{_got['pz_band'][0]+0.012:.3f}")
            else:
                print(f"[顶延伸] h={_h:.2f}m 不可达(腕z={_zw:.3f} 超站姿极限), 跳过 — "
                      f"覆盖上限为主带顶行 {hs_seq[-1]:.2f}+0.05m")
        row_params.extend(_ext_top)      # 执行序: 站带主行(升序)后接顶延伸(更高, 自然收尾)
    if DUAL:
        # V2(用户定稿): 蹲姿带行候选按站姿区间探测, 直接取站姿区间对齐求解
        # (带宽不一致墙面覆盖对不齐; 蹲姿网格更宽, 对齐只收窄蹲姿带, 站姿带不变)
        # —— 求解本体已上移进联合等宽重试环; 此处只组装行参数。
        for h, (theta, dirn) in zip(hs_crouch, assign_c):
            row_params.append(dict(h=float(h), z_w=float(zw_of(h, theta, dirn)),
                                   angle_deg=int(theta), dir=int(dirn), zone="crouch",
                                   u_lo=u_lo_c, u_hi=u_hi_c))
        # ---- 底部延伸带(2026-10-12 用户: "骨盆都到0.35了怎么还喷不到下面") ----
        # 直接 IK 探测表明 60°下倾 + 骨盆0.30 时落点可到 ~0.10m; 旧蹲姿网格的
        # 下倾腕心下限(Z_BOT_C~0.58)把行地板保守卡在0.35. 延伸行绕开网格、
        # 逐行 IK 探宽(底部两侧不可达 -> 延伸行比主带窄, 主带结构不动).
        _EXT_FLOOR = float(os.environ.get("G1W_EXT_FLOOR", "0.35"))  # 默认关(=蹲姿地板): 弯腰延伸行有分支翻转, 用户定稿先不喷最下面
        if _EXT_FLOOR < min(hs_crouch) - 1e-9 and _ROBOT_ID != "tiangong3":
            _pz_ext = 0.30                       # 延伸行骨盆(策略 height_cmd 下限带内)
            from scipy.spatial import cKDTree as _cKDTree
            _ws_npz = np.load(os.environ.get(
    "G1W_WS", os.path.join(IN, "tiangong_workspace.npz" if _ROBOT_ID == "tiangong3"
                           else "g1_workspace.npz")),
                              allow_pickle=True)
            _qsub_ext = np.vstack([_ws_npz[f"right_{_m}_y{YAW}_qsub"].astype(float)
                                   for _m in ("stand", "crouch")])
            _tree_ext = _cKDTree(np.vstack([
                _ws_npz[f"right_{_m}_y{YAW}_endsub"].astype(float)[:, :3]
                for _m in ("stand", "crouch")]))
            # 延伸行骨盆 0.30 < G1W_CROUCH_LO: 放宽蹲姿带下界(点级 pb 用)
            PELVIS_RANGE["crouch"] = (min(0.30, PELVIS_RANGE["crouch"][0]),
                                      PELVIS_RANGE["crouch"][1])
            _ext_rows = []
            for _h in np.arange(_EXT_FLOOR, min(hs_crouch) - 1e-9, PITCH):
                _h = round(float(_h), 2)
                _zw = _h + D_WRIST * np.tan(np.deg2rad(TILT_MAX))   # 60°下倾
                _got = None
                for _W in (0.40, 0.35, 0.30, 0.25, 0.20, 0.15):     # 先宽后窄
                    if _got is not None:
                        break
                    _a = max(STROKE_U[0], U_C - _W / 2) + 0.02   # 与主带同款两端内收
                    _b = min(STROKE_U[1], U_C + _W / 2) - 0.02
                    if _b - _a < _W - 0.05:
                        continue
                    _us = np.arange(_a, _b + 1e-9, 0.02)
                    _ps = np.column_stack([np.full(len(_us), D_ROBOT - D_WRIST),
                                           _us - u_robot, np.full(len(_us), _zw)])
                    _d = np.tile(np.array([np.cos(np.deg2rad(-TILT_MAX)), 0.0,
                                           np.sin(np.deg2rad(-TILT_MAX))]),
                                 (len(_us), 1))
                    _j = _tree_ext.query(_ps)[1]
                    _sq = np.vstack([_qsub_ext[_k][:10] for _k in _j])
                    for _pz in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55,
                                0.60):                        # 逐行试骨盆档(弯腰档:骨盆可高)
                        _pb = np.column_stack([np.full(len(_us), _pz - 0.012),
                                               np.full(len(_us), _pz + 0.012)])
                        _, _, _, _, _cv = batch_ik(_sq.copy(), np.full(len(_us), _pz),
                                                   _ps, _d, "stand", iters=600, pb=_pb)
                        if _cv.all():
                            _got = dict(h=_h, z_w=float(_zw), angle_deg=60, dir=1,
                                        zone="crouch", u_lo=round(_a, 3),
                                        u_hi=round(_b, 3), pz=_pz)
                            break
                if _got is not None:
                    _got["pz_band"] = (_got["pz"] - 0.05, _got["pz"] + 0.05)
                    _ext_rows.append(_got)
            if _ext_rows:
                print(f"[底部延伸] {len(_ext_rows)} 行 " +
                      " ".join(f"{r['h']:.2f}(宽{r['u_hi']-r['u_lo']:.2f})"
                               for r in _ext_rows))
                # 插到蹲姿行之前(z_w 升序执行: 深蹲先喷最底, 沿伸行上行接主带)
                _n_st = sum(1 for r in row_params if r["zone"] == "stand")
                row_params[_n_st:_n_st] = _ext_rows
                hs_crouch = [r["h"] for r in _ext_rows] + hs_crouch
        hs_seq = hs_seq + hs_crouch
        zone_rows = zone_rows + ["crouch"] * len(hs_crouch)
        H_MIN_SPRAY_MIN = min(H_MIN_SPRAY, H_MIN_SPRAY_C)
        print(f"[联合求解·蹲姿带] 与站姿带同区间[{u_lo_c:.3f},{u_hi_c:.3f}](两带对齐, 用户定稿); "
              f"蹲姿行 " + " ".join(f"{h:.2f}" for h in hs_crouch))
    if STROKE_DIR != "vertical" and not _T3_ANGLED:
        assert all(b["z_w"] - a["z_w"] >= 0.005 - 1e-6
                   for a, b in zip(row_params, row_params[1:])
                   if b["zone"] == a["zone"]), \
            "同姿态带内 z_w 未严格递增!"
    print(f"[联合求解·站姿带] 统一宽度 W={W:.2f}m (中心u_c={U_C}, clip{STROKE_U}, 两端内收0.02m) "
          f"-> 统一区间 [{u_lo:.3f},{u_hi:.3f}] (宽 {u_hi - u_lo:.3f}m; "
          + ("z_w 允许下倾接上倾回落)" if _T3_ANGLED else "z_w叠层严格递增)"))
    _ph('行集+联合等宽求解')
    for rp in row_params:
        tag = "垂直" if rp["angle_deg"] == 90 else ("枪下倾" if rp["dir"] > 0 else "枪上倾")
        print(f"[行参数] h={rp['h']:.2f}m({rp['zone'][0]}) z_w={rp['z_w']:.3f}m "
              f"θ={rp['angle_deg']:2d}° dir={rp['dir']:+d} ({tag}) u[{rp['u_lo']:.3f},{rp['u_hi']:.3f}]")

    # ---------------- 障碍物(红色穿越区) ----------------
    # 点云模式: cfg 提供障碍(window 开口 + 凸出物箱) -> 覆盖舱内硬编码几何
    cloud_obst = None
    if _cfgp and os.path.exists(_cfgp):
        cloud_obst = json.load(open(_cfgp, encoding="utf8")).get("obstacles")
    sec = np.load(os.path.join(IN, "wall_section.npz"))
    pts, lab = sec["points"].astype(float), sec["label"]
    LBL = meta["labels"]
    obstacles = []
    if cloud_obst is not None:
        win_c = next((o for o in cloud_obst if o["kind"].startswith("window")), None)
        win_box = ([win_c["u"][0] - 0.03, win_c["u"][1] + 0.03],
                   [win_c["h"][0] - 0.03, win_c["h"][1] + 0.03]) if win_c \
            else ([-1, -1], [-1, -1])                     # 无开口检测 -> 不设窗区
        obstacles.append(dict(name="window", u=win_box[0], h=win_box[1]))
        NU, NH = 100, 200
        pipe_occ = np.zeros((NH, NU), bool)
        for o in cloud_obst:
            if o["depth"] <= 0.05 and not o["kind"].startswith("window"):
                continue            # 窗口开口(depth=0)也标穿越; 浅凸出忽略
            i0 = np.clip((o["u"][0] - 0.03) / 0.01, 0, NU - 1).astype(int)
            i1 = np.clip((o["u"][1] + 0.03) / 0.01, 0, NU - 1).astype(int)
            h0 = np.clip((o["h"][0] - 0.03) / 0.01, 0, NH - 1).astype(int)
            h1 = np.clip((o["h"][1] + 0.03) / 0.01, 0, NH - 1).astype(int)
            pipe_occ[h0:h1 + 1, i0:i1 + 1] = True
        print(f"[障碍区] 点云模式: {len(cloud_obst)} 项 -> "
              f"穿越区 {int(pipe_occ.sum())} 格 (~{pipe_occ.sum()*1e-4:.3f} m²)")
    else:
        wb = meta["window"]
        win_box = [wb["u"][0] - 0.03, wb["u"][1] + 0.03], [wb["h"][0] - 0.03, wb["h"][1] + 0.03]
        obstacles.append(dict(name="window", u=win_box[0], h=win_box[1]))
        # 管道/凸出物(other, 离墙 d>2cm): 占据栅格 1cm + 膨胀3cm -> 点级红色判定
        om = (lab == LBL["other"]) & (pts[:, 2] > 0.04) & (pts[:, 2] < 0.30)
        P = pts[om][:, :2]
        pipe_occ = None
        if len(P) > 50:
            NU, NH = 100, 200          # u 0~1.0m, h 0~2.0m, 1cm
            gi = np.clip((P[:, 0] / 0.01).astype(int), 0, NU - 1)
            gh = np.clip((P[:, 1] / 0.01).astype(int), 0, NH - 1)
            occ = np.zeros((NH, NU), bool)
            occ[gh, gi] = True
            occ = ndimage.binary_opening(occ, structure=np.ones((3, 3), bool))  # 去孤立噪点
            pipe_occ = ndimage.binary_dilation(occ, structure=np.ones((7, 7), bool))  # ~3cm
            n_cells = int(pipe_occ.sum())
            print(f"[障碍区] window u{win_box[0]} h{win_box[1]}")
            print(f"[障碍区] 管道占据栅格膨胀后 {n_cells} 格 (~{n_cells*1e-4:.3f} m²)")

    def in_obstacle(u, h):
        if win_box[0][0] <= u <= win_box[0][1] and win_box[1][0] <= h <= win_box[1][1]:
            return True
        if pipe_occ is not None:
            iu = int(round(u / 0.01)); ih = int(round(h / 0.01))
            if 0 <= ih < pipe_occ.shape[0] and 0 <= iu < pipe_occ.shape[1]:
                return bool(pipe_occ[ih, iu])
        return False

    # ---- 点云模式: 背景散点换成用户点云(u,h), 画图障碍框用点云检出 ----
    CLOUD_PLOT = cloud_obst is not None
    plot_boxes = cloud_obst if CLOUD_PLOT else obstacles
    if CLOUD_PLOT:
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location(
            "cloud_scan", os.path.join(BASE, "scripts", "11_cloud_scan.py"))
        _cs = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_cs)
        _cp = _cs.load_cloud(json.load(open(_cfgp, encoding="utf8"))["cloud"])
        if len(_cp) > 80000:
            _cp = _cp[np.random.default_rng(0).choice(len(_cp), 80000, replace=False)]
        pts = np.column_stack([_cp[:, 1], _cp[:, 2]])      # (u,h)
        lab = np.zeros(len(pts), int)

    # ---------------- E: 腕心干净标准之字形(行内水平线 + 行端竖直U型连接) ----------------
    # 行内: 墙点u扫描, 腕心 y_r=u-u_robot 同步扫描, z_w 行常数 -> 严格水平直线;
    # 连接段: u=行端常数(墙点竖直移动), y_r 停行端, z_w(i)->z_w(i+1) 线性,
    #         指向俯仰角在两行之间线性插值(仍纯俯仰, |φ|≤30° 由构造保证)。
    # 无任何逐点网格投影/边界跟踪。

    def n_samples(a, b):
        return max(2, int(np.ceil(abs(b - a) / POINT_SPACING)) + 1)

    rows = []      # (u, h, kind, cls, y_r, z_r, phi, zone)  phi=带符号俯仰角(rad), 纯俯仰指向
    u_prev_end = None                                 # 上一行末端u(V2接缝过渡的u线性起点)
    if STROKE_DIR == "vertical":
        # V3 竖直列(用户定稿 2026-10-12): 喷涂线=竖直线, 平行于"机器人-墙面法向"垂面;
        # 枪臂恒在该垂面内(纯俯仰φ, 横向分量=0), 60/70/80/90 档沿高度阶梯取角并插值;
        # 横向只在列间跳转(kind=hop, 非喷涂黄段); 列距<=0.15m(喷幅横向覆盖)。
        _lad = {(rp["zone"], round(rp["h"], 2)): rp for rp in row_params}

        def lad_at(zn_, h_):
            """阶梯插值: 返回该高度处的 (phi, z_w) —— 相邻档线性, 横向分量恒0."""
            _hs = sorted(k[1] for k in _lad if k[0] == zn_)
            h_ = float(np.clip(h_, _hs[0], _hs[-1]))
            i = int(np.clip(np.searchsorted(_hs, h_), 1, len(_hs) - 1))
            h0, h1 = _hs[i - 1], _hs[i]
            t = 0.0 if h1 == h0 else (h_ - h0) / (h1 - h0)
            a0, a1 = _lad[(zn_, h0)], _lad[(zn_, h1)]
            f0 = _phi_of(a0["angle_deg"], a0["dir"])
            f1 = _phi_of(a1["angle_deg"], a1["dir"])
            return f0 + (f1 - f0) * t, a0["z_w"] + (a1["z_w"] - a0["z_w"]) * t

        _full_lo, _full_hi = u_lo - 0.02, u_hi + 0.02
        _K = max(2, int(np.ceil((_full_hi - _full_lo) / COL_PITCH_MAX)))
        _pc = (_full_hi - _full_lo) / _K
        cols_u = [round(_full_lo + _pc * (k + 0.5), 3) for k in range(_K)]
        zones_seq = ["stand"] + (["crouch"] if DUAL else [])
        for _zi, _zn in enumerate(zones_seq):
            _band = [rp for rp in row_params if rp["zone"] == _zn]
            _h_lo = min(rp["h"] for rp in _band)
            _h_hi = max(rp["h"] for rp in _band)
            for _k, _cu in enumerate(cols_u):
                _up = (_k % 2 == 0)
                _ha, _hb = (_h_lo, _h_hi) if _up else (_h_hi, _h_lo)
                if rows:                            # 列间跳转(非喷涂): 上一列末端 -> 本列首端
                    # hop 高度=本列起点高度(_ha): 与上一列末端同高(zigzag 交替保证),
                    # 修 bug: 旧代码误用终点高度 _hb, hop 与列首之间凭空多出整段竖直瞬移
                    _pu, _ph = rows[-1][0], rows[-1][1]
                    _ph_t = _ha
                    for _uq in np.linspace(_pu, _cu, n_samples(_pu, _cu))[1:-1]:
                        _fq, _zw = lad_at(_zn, _ph_t)
                        rows.append((float(_uq), float(_ph_t), "hop", "yellow",
                                     float(_uq) - u_robot + _yoff_phi(_fq), _zw, _fq, _zn))
                for _hq in np.linspace(_ha, _hb, n_samples(_ha, _hb)):
                    _hq = float(_hq)
                    _fq, _zw = lad_at(_zn, _hq)
                    rows.append((_cu, _hq, "stroke",
                                 "red" if in_obstacle(_cu, _hq) else "green",
                                 _cu - u_robot + _yoff_phi(_fq), _zw, _fq, _zn))
            if _zi == 0 and DUAL and rows:
                # 姿态翻转过渡(kind=transition): 05 在 zone 翻转处整段替换为回零位过渡
                _pu, _ph = rows[-1][0], rows[-1][1]
                _zn2 = zones_seq[1]
                _b2 = [rp for rp in row_params if rp["zone"] == _zn2]
                _h2 = min(rp["h"] for rp in _b2)    # 蹲姿第一列(k=0)自底起
                for _th, (_uq, _hq) in enumerate(zip(
                        np.linspace(_pu, cols_u[0], 12), np.linspace(_ph, _h2, 12))):
                    _zq = "stand" if 2 * (_th + 1) <= 12 else "crouch"
                    # 站/蹲阶梯值连续混合(w=smoothstep): 避免硬切换造成 zw/φ 阶跃
                    _w = (_th + 1) / 12.0
                    _w = _w * _w * (3.0 - 2.0 * _w)
                    _fs, _zs = lad_at("stand", float(_hq))
                    _fc, _zc = lad_at("crouch", float(_hq))
                    _fq = _fs + (_fc - _fs) * _w
                    _zw = _zs + (_zc - _zs) * _w
                    rows.append((float(_uq), float(_hq), "transition", "yellow",
                                 float(_uq) - u_robot + _yoff_phi(_fq), _zw, _fq, _zq))
        print(f"[V3竖直列] {_K} 列 u={['%.3f' % c for c in cols_u]} 列距{_pc:.3f}m; "
              f"带序 {'->'.join(zones_seq)}; 列内竖直走线+列间hop(非喷涂)"
              + ("; 带间回零位过渡(transition)" if DUAL else ""))
    else:
        for r, rp in enumerate(row_params):
            h, zw, theta, dirn = rp["h"], rp["z_w"], rp["angle_deg"], rp["dir"]
            phi = _phi_of(theta, dirn)                     # 行常数: 指向与墙面法向的带符号俯仰角
            u_a, u_b = (rp["u_lo"], rp["u_hi"]) if r % 2 == 0 else (rp["u_hi"], rp["u_lo"])
            us = np.linspace(u_a, u_b, n_samples(u_a, u_b))
            if r > 0:                                       # 行端竖直U型连接段
                rp0 = row_params[r - 1]
                phi0 = _phi_of(rp0["angle_deg"], rp0["dir"])
                uc = us[0]                                  # = 上一行u_b: 行端常数
                y_rc = uc - u_robot + _yoff_phi(phi)
                hh = np.linspace(rp0["h"], h, n_samples(rp0["h"], h))[1:]
                seam = rp["zone"] != rp0["zone"]            # V2 姿态接缝(stand->crouch)
                for k, hq in enumerate(hh):
                    t = (k + 1) / len(hh)
                    # V2 接缝段 kind="transition": 05 在 zone 翻转处整段替换为"收臂->零位停顿
                    # ->伸出+下蹲"回零位过渡(用户定稿); 两带u区间不同 -> u也线性过渡;
                    # zone 上半 stand/下半 crouch 供翻转检测, IK 骨盆界限取 trans(0.60~0.79)
                    zq = "stand" if 2 * (k + 1) <= len(hh) else "crouch"
                    uq = (float(u_prev_end + (uc - u_prev_end) * t) if seam else float(uc))
                    rows.append((uq, float(hq), "transition" if seam else "connector",
                                 "yellow",                 # 连接/过渡段强制标黄: 不做障碍红判定,
                                 uq - u_robot + _yoff_phi(phi0 + (phi - phi0) * t),  # 下游按非喷涂段处理(角度规范豁免)
                                 rp0["z_w"] + (zw - rp0["z_w"]) * t,     # z_w 线性
                                 phi0 + (phi - phi0) * t,               # 俯仰角线性插值
                                 (zq if seam else rp["zone"])))
            for u in us:                                    # 行内水平走线点
                rows.append((float(u), h, "stroke",
                             "red" if in_obstacle(u, h) else "green",
                             u - u_robot + _yoff_of(theta, dirn), zw, phi, rp["zone"]))
            u_prev_end = float(us[-1])
    _ph('之字形生成(角度分配)')
    print(f"[之字形] {len(hs_seq)} 行, 站姿带u区间[{u_lo:.3f},{u_hi:.3f}]"
          + (f", 蹲姿带u区间[{u_lo_c:.3f},{u_hi_c:.3f}](两带各自等宽, 共用中心)"
             if DUAL else "(统一u区间)")
          + ", 行方向交替, 行端竖直U型连接, 腕心行内水平(z_w行常数)"
          + (f"; V2执行序: 站姿带{row_params[0]['h']:.2f}~"
             f"{max(rp['h'] for rp in row_params if rp['zone'] == 'stand'):.2f}m -> "
             f"回零位过渡 -> 蹲姿带"
             f"{min(rp['h'] for rp in row_params if rp['zone'] == 'crouch'):.2f}~"
             f"{max(rp['h'] for rp in row_params if rp['zone'] == 'crouch'):.2f}m" if DUAL else ""))

    u_w = np.array([r_[0] for r_ in rows])
    h_w = np.array([r_[1] for r_ in rows])
    kind_w = np.array([r_[2] for r_ in rows])
    cls_w = np.array([r_[3] for r_ in rows])
    y_r = np.array([r_[4] for r_ in rows])
    z_r = np.array([r_[5] for r_ in rows])
    phi_w = np.array([r_[6] for r_ in rows])
    zone_w = np.array([r_[7] for r_ in rows])
    # V2 每点骨盆界限: 过渡段 trans(自由穿越), 其余按 zone; stand 模式 None(走 mode 标量, legacy)
    _EXT_PZ = {round(r["h"], 2): r["pz_band"] for r in row_params if "pz_band" in r}
    pt_pb = (np.array([
        PELVIS_RANGE["trans"] if k == "transition" else
        (_EXT_PZ.get(round(float(h), 2), PELVIS_RANGE[z])
         if (z == "crouch" and "pz_band" in {} or True) else PELVIS_RANGE[z])
        for k, z, h in zip(kind_w, zone_w, h_w)], float) if DUAL else None)

    # ---------------- 机器人轨迹映射: 腕心位置 + (俯仰+偏航)指向 ----------------
    # x: 腕平面 x_w = D_ROBOT - D_WRIST; 指向 d 由行角 θ 与偏航 ψ 合成:
    #   d = (cosα·cosψ, cosα·sinψ, -dir·sinα), α=90-θ
    # ψ=0 时退化为纯俯仰 (cosφ, 0, sinφ), 与旧版完全一致。
    wall_xyz = np.stack([np.full(len(u_w), X_FACE), U0 + u_w, FLOOR_Z + h_w], 1)
    wri_xyz = np.stack([np.full(len(u_w), X_FACE - D_WRIST),
                        U0 + u_robot + y_r, FLOOR_Z + z_r], 1)
    _cy, _sy = np.cos(_YAW_RAD), np.sin(_YAW_RAD)
    _dir_w = np.where(phi_w <= 0.0, 1, -1)         # +1 枪下倾(腕在墙点上方), -1 枪上倾
    d_star = np.stack([np.cos(phi_w),
                       -_dir_w * np.sin(phi_w) * _sy,
                       np.sin(phi_w) * _cy], 1)
    tilt_deg = np.degrees(np.abs(phi_w))           # 垂直面内倾角(与墙面法向夹角)
    spray_angle_w = 90.0 - tilt_deg                # 枪轴与墙面夹角(连接段为插值值)
    for rp in row_params:                          # 走线点回填行角原值(避免 60.5 这类钳制值)
        mrow = (kind_w == "stroke") & (np.abs(h_w - rp["h"]) < 1e-9)
        spray_angle_w[mrow] = float(rp["angle_deg"])
    pitch_deg_w = tilt_deg.copy()
    yaw_deg_w = np.full(len(u_w), float(_T3_GUN_YAW))
    assert tilt_deg.max() <= TILT_MAX + 1e-9, (
        f"指向倾角 {tilt_deg.max():.2f}° 超出 {TILT_MAX:.1f}°"
        "(离散行角/插值构造保证不超)")
    perp_ok = spray_angle_w >= 89.5                # 实际近垂直(90°)的点
    n_perp_cmd = int(((spray_angle_w >= 89.5) & (kind_w == "stroke")).sum())
    ang_rows = {}
    for rp in row_params:
        k = f"{rp['angle_deg']}°"
        ang_rows[k] = ang_rows.get(k, 0) + 1
    print(f"[映射] 走线点 {int((kind_w == 'stroke').sum())} (垂直指向行 "
          f"{sum(1 for q in row_params if q['angle_deg'] == 90)} 行, 共{n_perp_cmd}点), "
          f"连接段 {int((kind_w == 'connector').sum())}点; 行角分布 {ang_rows}, "
          f"偏航 {_T3_GUN_YAW:+.1f}°")
    print(f"[映射] 指令倾角 max {tilt_deg.max():.1f}° (行角离散+插值, 构造保证≤{TILT_MAX:.0f}°), "
          f"指向横向分量 max {np.abs(d_star[:, 1]).max():.3f} "
          f"(偏航 {_T3_GUN_YAW:+.1f}° 的构造值)")
    print(f"[机器人轨迹z] 最低 {z_r.min():.3f}m (安全要求>=0.15), 最高 {z_r.max():.3f}m")
    print(f"[映射] 墙面行高 {h_w.min():.2f}~{h_w.max():.2f}m, "
          f"腕心z {z_r.min():.3f}~{z_r.max():.3f}m (两张图标题同口径)")
    _ph('之字形映射')

    # ---------------- 快速IK: 锚点求解 + 样条插值 + 增量修正 (智能加速) ----------------
    # 逐点多种子IK+逐点整流(旧版~2min)替换为: ~90个锚点顺序热启动真IK(自然连续)
    # -> 全序列三次样条插值(连续性由构造保证) -> 全点FK校验驱动的增量修正(小步DLS).
    import time as _time
    _t0 = _time.time()
    p_star_rel = np.column_stack([np.full(len(u_w), D_ROBOT - D_WRIST), y_r, z_r])
    N = len(u_w)

    # 1) 锚点: 每条走线行均匀6个(含两端) + 每个连接段首尾
    anchor_set = set()
    for rp in row_params:
        mrow = np.where((kind_w == "stroke") & (np.abs(h_w - rp["h"]) < 1e-9))[0]
        if len(mrow):
            for k in np.linspace(0, len(mrow) - 1, 4).astype(int):
                anchor_set.add(int(mrow[k]))
    kd = np.where(kind_w == "connector")[0]
    for seg in (np.split(kd, np.where(np.diff(kd) > 1)[0] + 1) if len(kd) else []):
        anchor_set.add(int(seg[0])); anchor_set.add(int(seg[-1]))
    if _T3_ANGLED:
        # 斜喷的可行解支比纯垂直窄很多: 4 个稀疏锚点+样条会在行中段跨到不可行支
        # (2026-10-26 实测 308/403 未收敛). 全点锚 + 8 邻域种子 + 前点热启动,
        # 样条退化为恒等, 由后续修正/整流只做小幅收敛.
        anchor_set.update(range(N))
    anchor_idx = np.array(sorted(anchor_set), int)
    n_anchor = len(anchor_idx)

    # 2) 锚点顺序求解(热启动链; 收敛候选中取与上一锚点差最小者 => 锚点链连续)
    q_ik = np.zeros((N, 10)); pz_ik = np.zeros(N)
    rng_a = np.random.default_rng(11)
    _k_mc = 8 if _T3_ANGLED else 2
    _, j_mc = tree_all.query(p_star_rel[anchor_idx], k=_k_mc)
    if _k_mc == 2:
        j_mc = j_mc[:, None] if j_mc.ndim == 1 else j_mc
    prev_q = _SEED_Q.copy() if _SEED_Q is not None else None
    prev_pz = _PZ_SEED if _SEED_Q is not None else None
    n_anchor_ok = 0
    for r, i in enumerate(anchor_idx):
        # 种子分梯队批量并行: 一梯队(NN+热种子, 小iters快收敛) -> 二梯队(MC+噪声, 大iters)
        # NN-IK 条件输入(V2 通用大模型): 骨盆=该点姿态带中点, 腰限=当前档位
        # 锚点用 perp 旧模型(解支与旧版一致, 保住连续性); 斜喷模型只在点级门里
        # 用于角度可行性评估, 避免把锚点链带到另一支(2026-10-27 实测)。
        q_nn = nn_ik(p_star_rel[i], d_star[i], robot=_ROBOT_ID,
                     pelvis=(float(pt_pb[i].mean()) if DUAL else _PZ_SEED),
                     rp=(_WRP if _WRP > 0 else 0.0872665), prefer="perp")
        t1, t2 = [], []
        if q_nn is not None:
            t1.append((np.asarray(q_nn, float), _PZ_SEED))
        if prev_q is not None:
            t1.append((prev_q.copy(), prev_pz))
        for _kk in range(_k_mc):
            t2.append((qsub_all[j_mc[r, _kk]][:10].astype(float).copy(),
                       float(qsub_all[j_mc[r, _kk]][10])))
        if prev_q is not None:
            t2.append((prev_q + rng_a.uniform(-0.15, 0.15, 10), prev_pz))
        best = None
        for tier, it in ((t1, 180), (t2, (900 if _T3_ANGLED else 700))):
            if not tier:
                continue
            qs = np.array([sq for sq, _ in tier])
            pzs = np.array([sp for _, sp in tier])
            qf, pf, e1, e2, cv = batch_ik(qs.copy(), pzs,
                                          np.repeat(p_star_rel[i:i + 1], len(tier), 0),
                                          np.repeat(d_star[i:i + 1], len(tier), 0),
                                          "stand", iters=it,
                                          pb=(np.repeat(pt_pb[i][None], len(tier), 0)
                                              if DUAL else None))
            for k in np.where(cv)[0]:
                jump = float(np.abs(qf[k] - prev_q).max()) if prev_q is not None else 0.0
                _m = float(np.min(np.minimum(qf[k] - JLO, JHI - qf[k])))
                _pen = max(0.0, _MARGIN_MIN - _m)
                _cost = jump + 8.0 * _pen
                if best is None or _cost < best[0]:
                    best = (_cost, qf[k].copy(), float(pf[k]), jump)
            if best is not None and best[3] < 0.35:
                break
        if best is not None:
            prev_q, prev_pz = best[1], best[2]
            q_ik[i], pz_ik[i] = best[1], best[2]
            n_anchor_ok += 1
    print(f"[IK·锚点] {n_anchor_ok}/{n_anchor} 锚点收敛 ({_time.time() - _t0:.1f}s)", flush=True)

    # 3) 全序列三次样条插值(锚点含行端与连接段端点 => 跨行/连接段自然过渡)
    from scipy.interpolate import CubicSpline
    ok_a = anchor_idx[np.abs(q_ik[anchor_idx]).sum(1) > 0]
    if len(ok_a) < 2:
        raise RuntimeError(f"锚点IK成功数不足: {len(ok_a)}/{n_anchor} "
                           f"(失败锚点无法构成样条, 请检查工作区网格/站位配置)")
    _i0a, _i1a = int(ok_a[0]), int(ok_a[-1])
    _xa = np.arange(N)
    if _i0a > 0:        # 首锚点失败: 前段用线性插值+端点夹紧(样条外推会振荡)
        for k in range(10):
            q_ik[:_i0a, k] = np.interp(_xa[:_i0a], ok_a, q_ik[ok_a, k])
    if _i1a < N - 1:    # 末锚点失败: 尾段同样线性+夹紧
        for k in range(10):
            q_ik[_i1a + 1:, k] = np.interp(_xa[_i1a + 1:], ok_a, q_ik[ok_a, k])
    cs_q = CubicSpline(ok_a, q_ik[ok_a], axis=0)
    q_ik[_i0a:_i1a + 1] = cs_q(_xa[_i0a:_i1a + 1])    # 中段(锚点覆盖区)用样条
    pz_ik[:] = np.interp(_xa, ok_a, pz_ik[ok_a])
    qd_pre = np.abs(np.diff(q_ik, axis=0)).max(1)          # 修正前(样条)相邻差
    # 整流(坏对修复/支延续/偏置)只允许改善连续性; 2026-10-22 实测整流把
    # 0.433rad 的最大跳变弄成 1.237rad(多切了一次分支), 必须能回退。
    q_snap, pz_snap = q_ik.copy(), pz_ik.copy()

    # 4) 全点FK校验 + 增量修正(小步DLS): 位置>4mm / 轴差>0.03 / 走线点角度下限保护
    ang_cmd = 90.0 - np.degrees(np.abs(phi_w))              # 每点指令角
    stroke_m = kind_w == "stroke"
    n_corr_tot = 0
    for rd in range(3):
        p_c, ax_c = fk_wrist(q_ik, pz_ik)
        pe = np.linalg.norm(p_star_rel - p_c, axis=1)
        ae = np.linalg.norm(d_star - ax_c, axis=1)
        ang_c = 90.0 - np.degrees(np.arccos(np.clip(ax_c[:, 0], -1, 1)))
        need = (pe > 0.004) | (ae > 0.03) | (stroke_m & (ang_c < np.maximum(60.3, ang_cmd - 0.5)))
        idx = np.where(need)[0]
        if not len(idx):
            break
        qf, pf, e1, e2, cv = batch_ik(q_ik[idx], pz_ik[idx], p_star_rel[idx], d_star[idx],
                                      "stand", iters=150, pos_tol=0.004, ax_tol=0.03,
                                      pb=(pt_pb[idx] if DUAL else None))
        q_ik[idx], pz_ik[idx] = qf, pf
        n_corr_tot += len(idx)
        print(f"[IK·修正] 第{rd + 1}轮 增量修正 {len(idx)} 点 ({_time.time() - _t0:.1f}s)", flush=True)
    # 兜底: 3轮后仍未达标点全力重解; 种子=当前解邻域阶梯(保分支)优先, MC末位;
    # 逐点连续性守卫(与相邻解差<0.6rad才接受)
    p_c, ax_c = fk_wrist(q_ik, pz_ik)
    pe = np.linalg.norm(p_star_rel - p_c, axis=1)
    ae = np.linalg.norm(d_star - ax_c, axis=1)
    ang_c = 90.0 - np.degrees(np.arccos(np.clip(ax_c[:, 0], -1, 1)))
    bad = np.where((pe > 0.008) | (ae > 0.05) | (stroke_m & (ang_c < 60.0)))[0]
    rng_f = np.random.default_rng(23)
    if len(bad):
        d2, j2 = tree_all.query(p_star_rel[bad], k=2)
        n_resc = 0
        for si in range(5):
            p_now, ax_now = fk_wrist(q_ik, pz_ik)
            ang_now = 90.0 - np.degrees(np.arccos(np.clip(ax_now[bad, 0], -1, 1)))
            still = bad[(np.linalg.norm(p_star_rel[bad] - p_now[bad], axis=1) > 0.008)
                        | (stroke_m[bad] & (ang_now < 60.0))]
            if not len(still):
                break
            if si < 3:      # 热种子+噪声阶梯(同分支微扰)
                sig = 0.05 * (si + 1)
                q0 = np.clip(q_ik[still] + rng_f.normal(0, sig, (len(still), 10)), JLO, JHI)
                pz0 = pz_ik[still].copy()
            else:           # MC末位种子
                sel = np.isin(bad, still)
                q0 = qsub_all[j2[sel, si - 3]][:, :10].copy()
                pz0 = qsub_all[j2[sel, si - 3]][:, 10].copy()
            qf, pf, e1, e2, cv = batch_ik(q0, pz0, p_star_rel[still], d_star[still],
                                          "stand", iters=1200,
                                          pb=(pt_pb[still] if DUAL else None))
            _, ax_r = fk_wrist(qf, pf)
            ang_r = 90.0 - np.degrees(np.arccos(np.clip(ax_r[:, 0], -1, 1)))
            for r, i in enumerate(still):
                if not cv[r]:
                    continue
                if stroke_m[i] and ang_r[r] < 60.0 - 1e-9:
                    continue
                j_lo = float(np.abs(qf[r] - q_ik[i - 1]).max()) if i > 0 else 0.0
                j_hi = float(np.abs(q_ik[i + 1] - qf[r]).max()) if i + 1 < N else 0.0
                if max(j_lo, j_hi) < 0.6:
                    q_ik[i], pz_ik[i] = qf[r], float(pf[r])
                    n_resc += 1
        print(f"[IK·兜底] 顽固点 {len(bad)} 热种子重解接纳 {n_resc} "
              f"({_time.time() - _t0:.1f}s)", flush=True)

    def bias_pass():
        # 4.5) 60°行实现偏置兜底(函数化: 支延续后可再跑一轮): 实测<60.05°走线点, 目标轴朝垂直偏+0.6°小步重解;
        # 逐点连续性守卫(与当前相邻解差<0.6rad才接受), 多轮迭代逐步接纳
        n_bias = 0
        for _b in range(6):
            p_c, ax_c = fk_wrist(q_ik, pz_ik)
            ang_c = 90.0 - np.degrees(np.arccos(np.clip(ax_c[:, 0], -1, 1)))
            low60 = np.where(stroke_m & (ang_c < 60.05))[0]
            if not len(low60):
                break
            d_b = d_star[low60].copy()
            tb = np.deg2rad(1.0)
            d_b[:, 0] = np.cos(np.arccos(np.clip(d_star[low60, 0], -1, 1)) - tb)
            d_b[:, 2] = np.sign(d_star[low60, 2]) * np.sqrt(np.maximum(
                0.0, 1.0 - d_b[:, 0] ** 2))
            qf, pf, e1, e2, cv = batch_ik(q_ik[low60], pz_ik[low60], p_star_rel[low60],
                                          d_b, "stand", iters=90, pos_tol=0.004, ax_tol=0.02,
                                          pb=(pt_pb[low60] if DUAL else None))
            _, ax_b = fk_wrist(qf, pf)
            ang_b = 90.0 - np.degrees(np.arccos(np.clip(ax_b[:, 0], -1, 1)))
            acc = 0
            for r, i in enumerate(low60):
                if not (cv[r] and ang_b[r] >= 60.0 - 1e-9):
                    continue
                j_lo = float(np.abs(qf[r] - q_ik[i - 1]).max()) if i > 0 else 0.0
                j_hi = float(np.abs(q_ik[i + 1] - qf[r]).max()) if i + 1 < N else 0.0
                if max(j_lo, j_hi) < 0.6:
                    q_ik[i], pz_ik[i] = qf[r], float(pf[r])
                    acc += 1
            n_bias += acc
            if acc == 0:
                break
        print(f"[IK·偏置] 60°行压线点偏置重解累计接纳 {n_bias}", flush=True)
        return n_bias

    n_bias = bias_pass()

    # 5) 连续性核验(样条+小步修正 => 天然连续); 残余坏对用插值构型种子局部重解
    def pair_fix():
        n = 0
        for pp in range(N - 1):
            if np.abs(q_ik[pp + 1] - q_ik[pp]).max() <= 0.6:
                continue
            if DUAL and zone_w[pp] != zone_w[pp + 1]:
                continue            # V2 姿态接缝: 时间轴由05回零位过渡覆盖, 不修
            qm = 0.5 * (q_ik[pp] + q_ik[pp + 1]); pzm = 0.5 * (pz_ik[pp] + pz_ik[pp + 1])
            for tgt in (pp + 1, pp):
                q_pre = q_ik[tgt - 1] if tgt > 0 else qm
                qf, pf, e1, e2, cv = batch_ik(qm[None].copy(), np.array([pzm]),
                                              p_star_rel[tgt:tgt + 1], d_star[tgt:tgt + 1],
                                              "stand", iters=800,
                                              pb=(pt_pb[tgt:tgt + 1] if DUAL else None))
                if cv[0] and np.abs(qf[0] - q_pre).max() < 0.6:
                    q_ik[tgt], pz_ik[tgt] = qf[0], float(pf[0])
                    n += 1
                    break
        return n
    n_pairfix = pair_fix()

    # 支延续修复: 剩余>0.6rad跳变 => 以连续侧支为种子正向/反向重解整段,
    # 消除行内解流形支切换(±5°腰限下流形变窄时会出现), 失败则整段回退原解
    def branch_continue():
        n = 0
        for _ in range(3):
            qd = np.abs(np.diff(q_ik, axis=0)).max(1)
            bad = np.where(qd > 0.6)[0]
            if DUAL:      # V2: 姿态接缝跳变合法(骨盆/构型切换, 05回零位过渡覆盖), 排除
                bad = np.array([b for b in bad if zone_w[b] == zone_w[b + 1]], int)
            if not len(bad):
                break
            p = int(bad[0])
            snap = (q_ik.copy(), pz_ik.copy())
            done = False
            for k in range(p + 1, len(q_ik)):          # 正向: 低侧支延续到链尾
                qf, pf, e1, e2, cv = batch_ik(
                    q_ik[k - 1][None].copy(), np.array([pz_ik[k - 1]]),
                    p_star_rel[k:k + 1], d_star[k:k + 1], "stand", iters=400,
                    pb=(pt_pb[k:k + 1] if DUAL else None))
                if cv[0] and np.abs(qf[0] - q_ik[k - 1]).max() < 0.35:
                    q_ik[k], pz_ik[k] = qf[0], pf[0]; n += 1
                else:
                    break
            if np.abs(np.diff(q_ik, axis=0)).max() <= 0.6:
                done = True
            if not done:                                # 反向: 高侧支重解到链头
                q_ik[:], pz_ik[:] = snap
                for k in range(p, -1, -1):
                    qf, pf, e1, e2, cv = batch_ik(
                        q_ik[k + 1][None].copy(), np.array([pz_ik[k + 1]]),
                        p_star_rel[k:k + 1], d_star[k:k + 1], "stand", iters=400,
                        pb=(pt_pb[k:k + 1] if DUAL else None))
                    if cv[0] and np.abs(qf[0] - q_ik[k + 1]).max() < 0.35:
                        q_ik[k], pz_ik[k] = qf[0], pf[0]; n += 1
                    else:
                        break
                if np.abs(np.diff(q_ik, axis=0)).max() > 0.6:
                    q_ik[:], pz_ik[:] = snap            # 双向都失败: 回退
                    break
        return n

    n_branch = branch_continue()
    n_bias2 = bias_pass()          # 支延续可能覆盖压线偏置解 -> 再补一轮
    qd_post = np.abs(np.diff(q_ik, axis=0)).max(1)
    q_contig_max = float(qd_post.max())
    if q_contig_max > float(qd_pre.max()) + 0.05:
        _worse = q_contig_max
        q_ik[:], pz_ik[:] = q_snap, pz_snap
        qd_post = np.abs(np.diff(q_ik, axis=0)).max(1)
        q_contig_max = float(qd_post.max())
        print(f"[IK·整流回退] 整流后最大跳变 {_worse:.3f} > 整流前 "
              f"{qd_pre.max():.3f}+0.05, 已回退到整流前解", flush=True)
    runtime_ik = _time.time() - _t0
    print(f"[IK·连续] 坏对修复 {n_pairfix} 处, 支延续 {n_branch} 点, "
          f"相邻最大关节差 {q_contig_max:.3f} rad "
          f"({int((qd_post > 0.6).sum())} 处>0.6)")

    # ---- 斜喷连续性补修(2026-10-26): 全点锚仍然可能在换角/奇异点处换支,
    # 出现一次 >1rad 的相邻跳变. 对坏对的**后点**用"前点热启动 + 速度外推 +
    # 扰动"多种子重解, 只接受位置/轴向达标且跳变更小的解. 两遍传播.
    if _T3_ANGLED:
        _n_fix_c = 0
        for _sweep in range(2):
            _qd = np.abs(np.diff(q_ik, axis=0)).max(1)
            _bad = list(np.where(_qd > 0.5)[0])
            if not _bad:
                break
            for i in _bad:
                j = i + 1
                if j >= N:
                    continue
                _seeds = [q_ik[i].copy()]
                if i > 0:
                    _seeds.append(q_ik[i] + (q_ik[i] - q_ik[i - 1]))
                for _ in range(6):
                    _seeds.append(q_ik[i] + rng_a.normal(0, 0.18, 10))
                _seeds.append(q_ik[j].copy())
                _seeds = np.array(_seeds, float)
                qf, pf, pe, ae, cv = batch_ik(
                    _seeds, np.full(len(_seeds), pz_ik[i]),
                    np.repeat(p_star_rel[j:j + 1], len(_seeds), 0),
                    np.repeat(d_star[j:j + 1], len(_seeds), 0),
                    "stand", iters=1800, pos_tol=0.004, ax_tol=0.03,
                    pb=(np.repeat(pt_pb[j][None], len(_seeds), 0) if DUAL else None))
                _jump = np.abs(qf - q_ik[i][None, :]).max(1)
                _jump[~cv] = np.inf
                k = int(np.argmin(_jump))
                if np.isfinite(_jump[k]) and _jump[k] < _qd[i] - 1e-3:
                    q_ik[j], pz_ik[j] = qf[k], pf[k]
                    _n_fix_c += 1
        if _n_fix_c:
            qd_post = np.abs(np.diff(q_ik, axis=0)).max(1)
            q_contig_max = float(qd_post.max())
            print(f"[IK·连续补修] 斜喷换支点重解 {_n_fix_c} 处 -> "
                  f"相邻最大关节差 {q_contig_max:.3f} rad "
                  f"({int((qd_post > 0.6).sum())} 处>0.6)", flush=True)

    # 样条插值在锚点之间可能轻微超出关节限位(2026-10-22 天工3 实测 wrist_pitch
    # 1.350 > URDF 1.326, 超 24mrad): IK 各轮只以位置/轴向误差判收敛, 样条过冲
    # 不会被修正。统一钳回 URDF 限位并重算误差, 越限点若因此失真会落入未收敛
    # 统计, 由外层收紧带宽重解(21/05 导出端还有一道数值级钳制)。
    _q_over = int(np.count_nonzero((q_ik < JLO - 1e-9) | (q_ik > JHI + 1e-9)))
    if _q_over:
        q_ik = np.clip(q_ik, JLO, JHI)
        print(f"[IK·限位] {_q_over} 个关节值超 URDF 限位(样条过冲), 已钳制并重算误差")
    # 安全统计: 钳制后重算连续性; 并统计离限位裕量/贴限位点数(实机跟踪守卫
    # 最容易在"关节顶着限位"和"相邻大幅跳变"两种点中止)。
    _jm = np.minimum(q_ik - JLO, JHI - q_ik)
    _jm_min = float(_jm.min())
    _n_limit = int((_jm.min(1) < 0.01).sum())
    _qd2 = np.abs(np.diff(q_ik, axis=0)).max(1)
    q_contig_max = float(_qd2.max())
    _n_jump = int((_qd2 > 0.6).sum())
    _jump_rows = sorted({round(float(h_w[i]), 2) for i in np.where(_qd2 > 0.6)[0]}
                        | {round(float(h_w[i + 1]), 2)
                           for i in np.where(_qd2 > 0.6)[0]})
    print(f"[IK·安全] 关节裕量 min {_jm_min:.3f} rad, 贴限位(<0.01rad) "
          f"{_n_limit}/{N} 点, 相邻跳变>0.6rad {_n_jump} 处")
    # 收敛统计(口径: 位置<4mm且轴<0.03=严格档; <8mm=边缘档; 角度下限见终检)
    p_c, ax_c = fk_wrist(q_ik, pz_ik)
    pe = np.linalg.norm(p_star_rel - p_c, axis=1)
    ae = np.linalg.norm(d_star - ax_c, axis=1)
    conv_strict = (pe < 0.004) & (ae < 0.03)
    conv = (pe < 0.008) & (ae < 0.03)
    conv_loose = conv & ~conv_strict
    n_rect, n_interp, n_angfix = 0, n_pairfix, n_bias   # meta兼容(旧整流计数)
    revert_idx = np.array([], int)
    print(f"[IK] 锚点{n_anchor}/收敛{n_anchor_ok}, 增量修正{n_corr_tot}点, 严格档{int(conv_strict.sum())}, "
          f"边缘档{int(conv_loose.sum())}, 未收敛{int((~conv).sum())} / {N}; "
          f"IK总耗时 {runtime_ik:.1f}s (旧版逐点IK+整流约120s)")
    # ---------------- 喷涂质量终检: 对最终关节解FK实测枪轴与墙面夹角 ----------------
    _, ax_ach = fk_wrist(q_ik, pz_ik)
    ang_wall = 90.0 - np.degrees(np.arccos(np.clip(ax_ach[:, 0], -1, 1)))
    stroke_m2 = kind_w == "stroke"      # G1 角度规范只约束横向走线(连接段豁免, 用户定稿)
    # 天工3 纯垂直: 全部点(含连接段)都要求枪轴沿法向, 允许 IK 容差内的 2° 偏离;
    # 天工3 斜喷: 全部点要求与墙面夹角 >= 行角下限(60°), 连接段插值也须达标。
    _check_m = (np.ones(N, bool) if _ROBOT_ID == "tiangong3" else stroke_m2)
    _min_ang = ((90.0 - _PER_CHECK_DEG)
                if (_ROBOT_ID == "tiangong3" and not _T3_ANGLED) else 60.0)
    angle_rule_ok = bool((ang_wall[_check_m] >= _min_ang).all())
    ax_dot = np.clip(np.einsum('ij,ij->i', ax_ach, d_star), -1, 1)
    print(f"[喷涂质量终检] 关节解FK实测墙面夹角 [{ang_wall.min():.1f}, {ang_wall.max():.1f}]° "
          f"(要求>={_min_ang:.0f}°, {'全部满足' if angle_rule_ok else '存在违规!'}), "
          f"与目标指向偏差 max {np.degrees(np.arccos(ax_dot.min())):.2f}°")

    # ---------------- F: 自检 ----------------
    # (c)两模式共用: 指向横向分量。G1/天工3纯垂直恒=0; 天工3斜喷为偏航构造值。
    lat_cmd = float(np.abs(d_star[:, 1]).max())
    lat_fk = float(np.abs(ax_ach[:, 1]).max())
    _lat_ok = bool(_T3_ANGLED or lat_cmd == 0.0)
    _lat_req = ("构造值" if _T3_ANGLED else "0")
    if STROKE_DIR == "vertical":
        # V3 竖直列自检: (a)列内走线点u极差=0(严格竖直线) (b)列覆盖(高度极差与点数)
        uptp_cols, angvar_cols = [], []
        for cu in (cols_u if STROKE_DIR == "vertical" else []):
            mcol = (kind_w == "stroke") & (np.abs(u_w - cu) < 1e-6)
            if not mcol.any():
                continue
            uptp_cols.append(float(np.ptp(u_w[mcol])))
            angvar_cols.append(float(np.var(ang_wall[mcol])))
        uptp_max = max(uptp_cols) if uptp_cols else 9.9
        angvar_max_col = max(angvar_cols) if angvar_cols else 9.9
        wrist_horiz_ok = bool(uptp_max == 0.0 and _lat_ok)
        print(f"[自检a·V3] 各列走线点u极差 max={uptp_max:.1e} m (要求=0: 严格竖直线), "
              f"共 {len(uptp_cols)} 列")
        print(f"[自检b·V3] 各列实测墙面夹角方差 max={angvar_max_col:.2e} deg² "
              f"(列内沿高度阶梯变角, 仅作参考)")
        print(f"[自检c] 指向横向分量: 指令 max={lat_cmd:.4f} (要求={_lat_req}), "
              f"FK实测 max={lat_fk:.4f} (轴向容差0.03内)")
        if not wrist_horiz_ok:
            print("[自检] 竖直列/垂面内指向自检未通过!")
        zptp_max, zstd_max, angvar_max = uptp_max, 0.0, angvar_max_col
    else:
        # 水平行自检: (a)行内腕心水平 (b)行角一致
        zstd_rows, zptp_rows, angvar_rows = [], [], []
        for rp in row_params:
            mrow = (kind_w == "stroke") & (np.abs(h_w - rp["h"]) < 1e-9)
            zptp_rows.append(float(np.ptp(z_r[mrow])))          # (a) 走线点腕心z极差(max-min)
            zstd_rows.append(float(np.std(z_r[mrow])))          #     标准差(float均值舍入~1e-16)
            angvar_rows.append(float(np.var(ang_wall[mrow])))   # (b) 走线点实测夹角方差
        zptp_max = max(zptp_rows)
        zstd_max, angvar_max = max(zstd_rows), max(angvar_rows)
        wrist_horiz_ok = bool(zptp_max == 0.0 and angvar_max < 4.0 and _lat_ok)
        print(f"[自检a] 各行走线点腕心z极差(max-min) max={zptp_max:.1e} m (要求=0: 严格水平线), "
              f"标准差 max={zstd_max:.1e} m (np.mean浮点舍入量级)")
        print(f"[自检b] 各行实测墙面夹角方差 max={angvar_max:.2e} deg² (要求≈0: 行角一致, <4.0)")
        print(f"[自检c] 指向横向分量: 指令 max={lat_cmd:.4f} (要求={_lat_req}), "
              f"FK实测 max={lat_fk:.4f} (轴向容差0.03内)")
        if not wrist_horiz_ok:
            print("[自检] 腕心水平线/行角一致性自检未通过!")

    # ---------------- 保存 ----------------
    with open(os.path.join(OUT, "wall_path.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "zone", "kind", "class", "u_m", "h_m",
                    "world_x_m", "world_y_m", "world_z_m"])
        for i in range(len(u_w)):
            w.writerow([i, zone_w[i], kind_w[i], cls_w[i], f"{u_w[i]:.4f}", f"{h_w[i]:.4f}",
                        f"{wall_xyz[i,0]:.4f}", f"{wall_xyz[i,1]:.4f}", f"{wall_xyz[i,2]:.4f}"])
    with open(os.path.join(OUT, "robot_path.csv"), "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "zone", "kind", "class", "mode", "perp", "wall_u_m", "wall_h_m",
                    "wrist_x_m", "wrist_y_m", "wrist_z_m", "axis_dx", "axis_dy", "axis_dz",
                    "tilt_deg", "spray_angle_deg", "pitch_deg", "yaw_deg", "dir",
                    "ik_ok", "pelvis_z_m"] + [f"q{i+1}" for i in range(10)])
        for i in range(len(u_w)):
            w.writerow([i, zone_w[i], kind_w[i], cls_w[i], zone_w[i], int(perp_ok[i]),
                        f"{u_w[i]:.4f}", f"{h_w[i]:.4f}",
                        f"{wri_xyz[i,0]:.4f}", f"{wri_xyz[i,1]:.4f}", f"{wri_xyz[i,2]:.4f}",
                        f"{d_star[i,0]:.4f}", f"{d_star[i,1]:.4f}", f"{d_star[i,2]:.4f}",
                        f"{tilt_deg[i]:.2f}", f"{spray_angle_w[i]:.2f}",
                        f"{pitch_deg_w[i]:.2f}", f"{yaw_deg_w[i]:+.2f}",
                        int(_dir_w[i]), int(conv[i]), f"{pz_ik[i]:.3f}"] +
                       [f"{v:.4f}" for v in q_ik[i]])
    def write_traj_ply(path):
        n = len(u_w)
        rgb = {"green": (34, 170, 68), "red": (221, 34, 34), "yellow": (238, 187, 0)}
        hdr = ("ply\nformat binary_little_endian 1.0\n"
               f"element vertex {2 * n}\n"
               "property float x\nproperty float y\nproperty float z\n"
               "property uchar red\nproperty uchar green\nproperty uchar blue\n"
               "end_header\n")
        rows_out = []
        for i in range(n):
            rows_out.append((wall_xyz[i], rgb[cls_w[i]]))
            rows_out.append((wri_xyz[i], rgb[cls_w[i]]))
        out = np.empty(2 * n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("r", "u1"), ("g", "u1"), ("b", "u1")])
        for k, (p3, c3) in enumerate(rows_out):
            out[k] = (p3[0], p3[1], p3[2], c3[0], c3[1], c3[2])
        with open(path, "wb") as f:
            f.write(hdr.encode("latin1")); f.write(out.tobytes())
    write_traj_ply(os.path.join(OUT, "trajectory_points.ply"))

    np.savez_compressed(os.path.join(OUT, "trajectory.npz"),
                        wall_u=u_w, wall_h=h_w, wall_xyz=wall_xyz, kind=kind_w, cls=cls_w,
                        zone=zone_w, rob_xyz=wri_xyz, rob_y_r=y_r, rob_z=z_r, perp=perp_ok,
                        mode=zone_w, axis=d_star, tilt=tilt_deg,
                        spray_angle=spray_angle_w, pitch_deg=pitch_deg_w,
                        yaw_deg=yaw_deg_w, dir=_dir_w,
                        t3_angled=bool(_T3_ANGLED), gun_yaw_cmd_deg=float(_T3_GUN_YAW),
                        ik_ok=conv, ik_strict=conv_strict, q=q_ik,
                        pelvis=pz_ik, tilt_ach=90.0 - ang_wall, angle_wall=ang_wall,
                        wall_pts_sec=sec["points"], wall_lab=sec["label"],
                        u_robot=u_robot,
                        uniform_stroke_u=np.array([u_lo, u_hi]),
                        row_heights=np.array(hs_seq),
                        row_params=np.array(
                            [(rp["h"], rp["z_w"], rp["angle_deg"], rp["dir"],
                              rp["zone"], rp["u_lo"], rp["u_hi"])
                             for rp in row_params],
                            dtype=[("h", "f8"), ("z_w", "f8"),
                                   ("angle_deg", "i4"), ("dir", "i4"),
                                   ("zone", "U8"), ("u_lo", "f8"), ("u_hi", "f8")]))
    _pel_lo, _pel_hi = PELVIS_RANGE["stand"]
    # 天工3 的腕平面随站位变(0.70m -> 0.26/0.30/0.34), 不能写死 G1 的 0.46/0.50/0.54
    _pb_lo, _pb_hi = ((D_ROBOT - 0.44, D_ROBOT - 0.36)
                      if _ROBOT_ID == "tiangong3" else _PLANE_BAND)
    _plane_txt = f"{_pb_lo:.2f}/{0.5 * (_pb_lo + _pb_hi):.2f}/{_pb_hi:.2f}"
    _wrp_deg = float(np.degrees(_WRP if _WRP > 0 else 0.0872665))
    if _ROBOT_ID == "tiangong3":
        if _T3_ANGLED:
            _ang_set_txt = (f"{{{','.join(str(a) for a in _T3_SPRAY_ANGLES)}}}°"
                            f" + 偏航 {_T3_GUN_YAW:+.1f}°(绕墙面法向)")
            _min_ang_meta = 60.0
            _quality_head = ("天工3 斜喷: 行角 θ 为枪轴与墙面夹角, 偏航 ψ 绕墙面法向; "
                             "连接段角度线性插值; 关节解FK实测夹角")
        else:
            _ang_set_txt = "90°(纯垂直)"
            _min_ang_meta = 88.0
            _quality_head = "纯垂直: 连接段/走线点全程枪轴沿墙法向(FK 容差 2°); 关节解FK实测夹角"
    else:
        _ang_set_txt = "{90,80,70,60}°"
        _min_ang_meta = 60.0
        _quality_head = ("连接段角度在两行角之间线性插值(仍纯俯仰, ≤30°); "
                         "关节解FK实测夹角")
    _quality_ok_txt = (f"全部>={_min_ang_meta:.0f}°" if angle_rule_ok else "存在违规")
    _h_min_meta = (float(min(hs_seq)) if _ROBOT_ID == "tiangong3"
                   else float(H_MIN_SPRAY_MIN))
    traj_meta = dict(
        arm=ARM, waist_yaw_range_deg=float(np.degrees(_WYAW_MAX)),
        d_robot_nominal=D_ROBOT, d_wrist=D_WRIST,
        gun_len=GUN_LEN, u_robot=u_robot, pitch=PITCH, point_spacing=POINT_SPACING,
        stroke_u=list(STROKE_U),
        uniform_stroke_u=[float(u_lo), float(u_hi)],
        crouch_stroke_u=([float(u_lo_c), float(u_hi_c)] if DUAL else None),
        row_heights=[round(float(h), 2) for h in hs_seq],
        row_params=[dict(h=round(rp["h"], 2), z_w=round(rp["z_w"], 4),
                         angle_deg=rp["angle_deg"], dir=rp["dir"], zone=rp["zone"])
                    for rp in row_params],
        posture=POSTURE,
        stroke_dir=STROKE_DIR,
        t3_angled=bool(_T3_ANGLED),
        joint_safe_rad=float(_JOINT_SAFE),
        spray_angles_deg=(list(_T3_SPRAY_ANGLES) if _T3_ANGLED else [90]),
        gun_yaw_deg=float(_T3_GUN_YAW),
        per_point_angle=dict(spray_angle="spray_angle", pitch="pitch_deg",
                             yaw="yaw_deg", dir="dir", in_npz="trajectory.npz"),
        **({"columns": [round(c, 3) for c in cols_u],
            "col_pitch": round(float(_pc), 4)} if STROKE_DIR == "vertical" else {}),
        **({"crouch_top": float(CROUCH_TOP)} if CROUCH_TOP else {}),
        h_min_row=float(min(hs_seq)), h_top=float(H_TOP),
        z_bot=float(Z_BOT_C if DUAL else Z_BOT),
        h_min_sprayed=_h_min_meta,
        Y_LO=Y_LO, Y_HI=Y_HI,
        tilt_max_deg=TILT_MAX, tilt_max_actual=float(tilt_deg.max()),
        row_angle_hist=ang_rows,
        angle_rule_deg=[_min_ang_meta, 90.0],
        angle_achieved_deg=[float(ang_wall.min()), float(ang_wall.max())],
        angle_rule_ok=angle_rule_ok,
        stroke_geom_ok=bool(wrist_horiz_ok),          # 竖直:列u极差=0&横向分量0 / 水平:行z极差0
        n_perp_cmd=n_perp_cmd,
        z_min_robot_traj=float(z_r.min()), z_max_robot_traj=float(z_r.max()),
        obstacles=obstacles,
        ik_strict=int(conv_strict.sum()), ik_loose=int(conv_loose.sum()),
        ik_fail=int((~conv).sum()), n_points=len(u_w),
        # 走线点(喷涂行)IK失败数 —— 站点外层闭环据此收紧带宽重解(完全等宽裁决)
        stroke_ik_fail=int((~conv)[kind_w == "stroke"].sum()),
        band_width=round(float(u_hi - u_lo), 3) if u_hi else None,
        q_contig_max=q_contig_max,
        joint_margin_min=_jm_min,
        joint_margin_p05=float(np.percentile(_jm, 5)),
        joint_limit_points=_n_limit,
        q_jumps_gt06=_n_jump,
        jump_rows=_jump_rows,
        checks=dict(wrist_z_ptp_max=float(zptp_max), wrist_z_std_max=float(zstd_max),
                    row_angle_var_max=float(angvar_max),
                    cmd_lateral_max=float(lat_cmd), fk_lateral_max=float(lat_fk),
                    wrist_horiz_ok=wrist_horiz_ok),
        rectify=dict(before_max=float(qd_pre.max()), after_max=q_contig_max,
                     before_jumps_gt06=int((qd_pre > 0.6).sum()),
                     after_jumps_gt06=int((qd_post > 0.6).sum()),
                     n_seq_replaced=int(n_rect), n_interp_fixed=int(n_interp),
                     n_angle_sel_replaced=int(n_angfix),
                     n_angle_revert=int(len(revert_idx))),
        n_green=int((cls_w == "green").sum()), n_red=int((cls_w == "red").sum()),
        n_yellow=int((cls_w == "yellow").sum()),
        stations=dict(
            base=dict(x=X_FACE - D_ROBOT, y=U0 + u_robot),
            stand_pelvis=list(PELVIS_RANGE["stand"]),
            **(dict(crouch_pelvis=list(PELVIS_RANGE["crouch"]),
                    zone_split_h=float(H_MIN_ROW),
                    crouch_rows=int(sum(1 for z in zone_rows if z == "crouch")),
                    h_min_sprayed_stand=_h_min_meta)
               if DUAL else {})),
        notes=dict(
            保证区=(f"站姿单一模式(骨盆{_pel_lo:.2f}~{_pel_hi:.2f}m), "
                  f"腰roll/pitch±{_wrp_deg:.0f}°与步骤2一致; "
                  f"站位{D_ROBOT - 0.04:.2f}~{D_ROBOT + 0.04:.2f}m三腕平面"
                  f"({_plane_txt})保证区(perp/tiltd/tiltu)求交"),
            等宽之字形=f"等宽+离散行角+腕心水平线联合求解: 行角θ∈{_ang_set_txt}(行常数,取最大档), "
                      f"腕心每行走严格水平线 "
                      f"z_w=h+dir*{D_WRIST:.2f}*tan(90°-θ)*cos(偏航) "
                      f"(dir=+1枪下倾/tiltd, dir=-1枪上倾/tiltu, θ=90垂直/perp), "
                      f"y_r=u-u_robot-D_WRIST*tan(90°-θ)*sin(偏航) "
                      f"(偏航腕心横移) 腕/墙同宽同步扫描, "
                      f"指向=俯仰+偏航({_T3_GUN_YAW:+.1f}°); 统一宽度W从{_w0:.2f}递减0.01"
                      f"(中心u_c={U_C:.3f}, clip[{STROKE_U[0]:.3f},{STROKE_U[1]:.3f}], "
                      f"两端各内收0.04m), 首个使每行存在可行(θ,dir)的W="
                      f"{W:.2f}m -> 统一区间[{u_lo:.3f},{u_hi:.3f}]m; 行方向交替, 行端竖直U型连接",
            喷涂质量=(f"{_quality_head}"
                     f"[{ang_wall.min():.1f},{ang_wall.max():.1f}]°"
                     f"({_quality_ok_txt}); "
                     f"自检: 行内腕心z标准差max={zstd_max:.1e}(=0), "
                     f"行实测夹角方差max={angvar_max:.2e}deg²(≈0), "
                     f"指向横向分量max={lat_cmd:.4f}(偏航构造值); "
                     f"IK严格档{int(conv_strict.sum())}/边缘档{int(conv_loose.sum())}/"
                     f"失败{int((~conv).sum())}"),
            安全="机器人轨迹最低点>=0.15m"),
    )
    _ph('IK+映射+自检')
    json.dump(traj_meta, open(os.path.join(OUT, "trajectory_meta.json"), "w", encoding="utf8"),
              ensure_ascii=False, indent=2)

    # ---------------- 2D 图1: 墙面轨迹 ----------------
    SINGLE = "#1f7ac2"          # 统一走线颜色(用户: 不再区分绿黄红)
    colors = dict(green=SINGLE, red=SINGLE, yellow=SINGLE)
    lab_c = {0: "#c9c9c9", 1: "#d8efd8", 2: "#e3c2ee", 3: "#fff3b0", 4: "#bcd8f7", 5: "#f0f0f0"}
    lab_n = ({0: "你的点云"} if CLOUD_PLOT else
             {0: "地面", 1: "墙", 2: "门框", 3: "窗", 4: "加强筋", 5: "管道/其他"})
    fig, ax = plt.subplots(figsize=(8, 15) if _MULTI else (13, 15))
    for k in np.unique(lab):
        m = lab == k
        if m.any():
            ax.scatter(pts[m, 0], pts[m, 1], s=1.2,
                       c="#9fb8c8" if CLOUD_PLOT else lab_c[k],
                       label=lab_n.get(k, "点云"), zorder=1)
    if DUAL:
        # V2(用户定稿): 站/蹲走线分色 —— 蓝=站姿(上半), 绿=蹲姿(下半), 灰虚线=回零位过渡段
        # 高度分区按本次走线实测标注(旧硬编码 0.55~1.45/0.45 会随 crouch_top/蹲姿地板漂移失真)
        C_ST, C_CR, C_TR = "#1f7ac2", "#1e9e6a", "#8a8a8a"
        m_st = (kind_w != "transition") & (zone_w == "stand")
        m_cr = (kind_w != "transition") & (zone_w == "crouch")
        m_tr = kind_w == "transition"
        _st_h = h_w[(kind_w == "stroke") & (zone_w == "stand")]
        _cr_h = h_w[(kind_w == "stroke") & (zone_w == "crouch")]
        ax.plot(u_w[m_st], h_w[m_st], "-", color=C_ST, lw=2.2, zorder=3,
                solid_capstyle="round",
                label=(f"站姿喷涂走线(上半 {_st_h.min():.2f}~{_st_h.max():.2f}m)"
                       if _st_h.size else "站姿喷涂走线(上半)"))
        ax.plot(u_w[m_cr], h_w[m_cr], "-", color=C_CR, lw=2.2, zorder=3,
                solid_capstyle="round",
                label=(f"蹲姿喷涂走线(下半 {_cr_h.min():.2f}~{_cr_h.max():.2f}m)"
                       if _cr_h.size else "蹲姿喷涂走线(下半)"))
        ax.plot(u_w[m_tr], h_w[m_tr], "--", color=C_TR, lw=1.6, zorder=3,
                label="回零位过渡段(05替换为收臂/停顿/下蹲)")
        for m, c in (((kind_w == "stroke") & (zone_w == "stand"), C_ST),
                     ((kind_w == "stroke") & (zone_w == "crouch"), C_CR)):
            ax.plot(u_w[m], h_w[m], "o", ms=2.5, color=c, zorder=3)
    else:
        # 每行单独画: 整条路径用一条线串起来时, 行末到下一行首会被连成斜线,
        # 看起来像"喷涂行不水平"(2026-10-27 用户反馈). 喷涂行实线, 换行连接虚线.
        # 每行按喷涂角配色: 相邻的 60/70/80 行只差 1.6~2.6cm, 同色时会被看成
        # 一条斜带; 分色后一眼能看出是几条独立水平行.
        _ROW_COL = {60: "#1e9e6a", 70: "#e07b00", 80: "#1f7ac2", 90: "#6f7f8f"}
        _st = np.where(kind_w == "stroke")[0]
        _seen = set()
        for _seg in np.split(_st, np.where(np.diff(_st) > 1)[0] + 1):
            if len(_seg) == 0:
                continue
            _a = int(round(float(spray_angle_w[_seg[0]])))
            _c = _ROW_COL.get(_a, colors["green"])
            _lbl = (f"喷涂行 {_a}° · 行距0.1m" if _a not in _seen else None)
            _seen.add(_a)
            ax.plot(u_w[_seg], h_w[_seg], "-", color=_c, lw=2.2,
                    zorder=3, solid_capstyle="round", label=_lbl)
        _cn = np.where(kind_w != "stroke")[0]
        _first = True
        for _seg in np.split(_cn, np.where(np.diff(_cn) > 1)[0] + 1):
            if len(_seg) == 0:
                continue
            ax.plot(u_w[_seg], h_w[_seg], "--", color="#8a8a8a", lw=1.2,
                    zorder=3, label=("换行连接（非喷）" if _first else None))
            _first = False
        ax.plot(u_w[kind_w == "stroke"], h_w[kind_w == "stroke"], "o", ms=2.5,
                color=colors["green"], zorder=3)
    for oi, o in enumerate(plot_boxes):
        # 多工位首站带: 只画与本带相交的障碍 —— 整墙其余障碍属于后续站,
        # 画进来会与首站走线毫无交集(视觉"参数没对齐")
        if _MULTI and (o["u"][1] < u_lo or o["u"][0] > u_hi):
            continue
        ax.add_patch(plt.Rectangle((o["u"][0], o["h"][0]), o["u"][1] - o["u"][0],
                                   o["h"][1] - o["h"][0], fill=False,
                                   ec="#e07b00" if CLOUD_PLOT else "#999999",
                                   ls="-" if CLOUD_PLOT else "--", lw=1.4, zorder=4,
                                   label=("点云检出障碍" if CLOUD_PLOT else "障碍范围 · 信息标注")
                                   if oi == 0 else None))
    ax.axvspan(u_lo, u_hi, color="#1f7ac2", alpha=0.07,
               label=(f"首站条带u区间 [{u_lo:.2f},{u_hi:.2f}]m · 多工位第1站" if _MULTI else
                      (f"两带统一u区间 [{u_lo:.2f},{u_hi:.2f}]m · 站/蹲对齐" if DUAL
                       else f"统一u区间 [{u_lo:.2f},{u_hi:.2f}]m · 等宽完整之字形")))
    # 天工3 纯垂直: 没有 60° 倾角约束, 标注实际最低行(0.85m)而不是理论 0.70m
    if _ROBOT_ID == "tiangong3":
        _hmin_line = float(min(hs_seq))
        _hmin_txt = (f"可喷最低行 {_hmin_line:.2f}m" if _T3_ANGLED
                     else f"纯垂直最低行 {_hmin_line:.2f}m")
    else:
        _hmin_line = H_MIN_SPRAY_MIN
        _hmin_txt = (f"可喷下限 {H_MIN_SPRAY_MIN:.2f}m"
                     + ("" if _MULTI else " (与墙面夹角>=60°约束)"))
    ax.axhline(_hmin_line, color="darkred", ls=":", lw=1.6)
    # 多工位窄视野: 右下角是图例区, 长注释放左边并去括号尾巴, 避免文字压图例
    ax.text(u_lo + 0.03 if _MULTI else (u_lo + u_hi) / 2, _hmin_line - 0.035,
            _hmin_txt, color="darkred", fontsize=10,
            ha="left" if _MULTI else "center")
    if _MULTI:
        # 多工位首站图: 视野聚焦首站条带±0.30m —— 点云背景/障碍/标题参数与
        # 走线一致对齐, 整墙全景见 14 的 fig_multi_station.png
        ax.set_xlim(u_lo - 0.30, u_hi + 0.30)
        ax.set_ylim(min(-0.05, pts[:, 1].min(), h_w.min()),
                    max(pts[:, 1].max(), h_w.max()) + 0.15)
    elif CLOUD_PLOT:
        ax.set_xlim(min(pts[:, 0].min(), u_w.min()) - 0.06,
                    max(pts[:, 0].max(), u_w.max()) + 0.06)
        # y 轴 = 点云散点与轨迹的联合范围: 只按点云设会把顶行(1.85/1.90, 超出
        # 点云高度)截掉
        ax.set_ylim(min(-0.05, pts[:, 1].min(), h_w.min()),
                    max(pts[:, 1].max(), h_w.max()) + 0.15)
    else:
        ax.axvline(0.720, color="darkorange", ls="--", lw=1.5)
        ax.text(0.731, 0.72, "加强筋(右边界)", rotation=90, va="center",
                color="darkorange", fontsize=13, weight="bold")
        ax.set_xlim(-0.07, 0.90)
        # 斜喷会把行高顶到 1.95m / 腕心 z 到 1.75m: y 轴必须按轨迹联合范围取,
        # 只按 1.60 或点云高度会把最上面的 1.85/1.95 行整段截掉(2026-10-27 实测)
        ax.set_ylim(-0.07, max(1.60, pts[:, 1].max() + 0.15,
                               float(h_w.max()) + 0.12, float(z_r.max()) + 0.12))
    ax.set_aspect("equal")
    ax.set_xlabel("u 沿墙向右 (m)"); ax.set_ylabel("h 距地高度 (m)")
    _ang_txt = ((f"行角{'/'.join(str(a) for a in sorted(_T3_SPRAY_ANGLES, reverse=True))}°"
                 f"(90优先)+偏航{_T3_GUN_YAW:+.0f}°") if _T3_ANGLED
                else "纯垂直90°") if _ROBOT_ID == "tiangong3" else "夹角60°~90°"
    if _MULTI:
        # 窄幅(8in)下长标题会溢出画布: 折两行; 标题不带括号(用户 2026-10-22 要求)
        ax.set_title(f"{_ROBOT_LABEL} 墙面之字形喷涂轨迹 · 多工位首站条带\n"
                     f"站+蹲双姿态, 行距{PITCH}m, 墙面行高 "
                     f"{float(h_w.min()):.2f}→{float(h_w.max()):.2f}m "
                     f"(腕心z {float(z_r.min()):.2f}→{float(z_r.max()):.2f}m), "
                     f"首站条带u区间[{u_lo:.2f},{u_hi:.2f}], {_ang_txt}")
    else:
        ax.set_title(f"{_ROBOT_LABEL} 墙面之字形喷涂轨迹 · "
                     f"{'站+蹲双姿态' if DUAL else '站姿'}\n"
                     f"行距{PITCH}m, 墙面行高 {float(h_w.min()):.2f}→"
                     f"{float(h_w.max()):.2f}m "
                     f"(腕心z {float(z_r.min()):.2f}→{float(z_r.max()):.2f}m), "
                     f"统一u区间[{u_lo:.2f},{u_hi:.2f}], {_ang_txt}")
    ax.legend(loc="lower right", markerscale=4, fontsize=9); ax.grid(alpha=0.25)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_wall_path_2d.png"), dpi=130); plt.close()
    _ph('图1 墙走线')

    # ---------------- 2D 图2: 机器人轨迹 + 指向 ----------------
    u_rob = u_robot + y_r      # 腕心在墙面坐标系中的横向位置
    fig, ax = plt.subplots(figsize=(8, 15) if _MULTI else (13, 15))
    if CLOUD_PLOT:
        ax.scatter(pts[:, 0], pts[:, 1], s=1.0, c="#dbe6ee", zorder=0)
    else:
        m = lab == 1
        ax.scatter(pts[m, 0], pts[m, 1], s=1.0, c="#e8f2e8", zorder=0)
    ax.scatter(u_w[::4], h_w[::4], s=2.5, c="#aaaaaa", zorder=1, label="墙面轨迹点 · 对应参考")
    if DUAL:
        # V2: 腕心走线同口径站/蹲分色
        C_ST, C_CR, C_TR = "#1f7ac2", "#1e9e6a", "#8a8a8a"
        m_st = (kind_w != "transition") & (zone_w == "stand")
        m_cr = (kind_w != "transition") & (zone_w == "crouch")
        m_tr = kind_w == "transition"
        ax.plot(u_rob[m_st], z_r[m_st], "-", color=C_ST, lw=2.0, zorder=3,
                solid_capstyle="round", label="站姿腕心走线(距墙0.40m)")
        ax.plot(u_rob[m_cr], z_r[m_cr], "-", color=C_CR, lw=2.0, zorder=3,
                solid_capstyle="round", label="蹲姿腕心走线(骨盆参考0.63m)")
        ax.plot(u_rob[m_tr], z_r[m_tr], "--", color=C_TR, lw=1.5, zorder=3,
                label="回零位过渡段")
    else:
        # 同图1: 行单独画水平线, 换行连接单独画灰色虚线, 避免把连接段误看成
        # "不水平的喷涂行"; 斜喷行的腕心横移只体现在连接段的少量斜度上.
        # 相邻的 60/70/80 行只差 1.6~2.6cm, 按角度分色后才能看出是独立水平行.
        _ROW_COL = {60: "#1e9e6a", 70: "#e07b00", 80: "#1f7ac2", 90: "#6f7f8f"}
        _st = np.where(kind_w == "stroke")[0]
        _seen = set()
        for _seg in np.split(_st, np.where(np.diff(_st) > 1)[0] + 1):
            if len(_seg) == 0:
                continue
            _a = int(round(float(spray_angle_w[_seg[0]])))
            _c = _ROW_COL.get(_a, colors["green"])
            _lbl = (f"腕心行 {_a}° · 距墙{D_WRIST:.2f}m" if _a not in _seen else None)
            _seen.add(_a)
            ax.plot(u_w[_seg], z_r[_seg], "-", color=_c, lw=2.0,
                    zorder=3, solid_capstyle="round", label=_lbl)
        _cn = np.where(kind_w != "stroke")[0]
        _first = True
        for _seg in np.split(_cn, np.where(np.diff(_cn) > 1)[0] + 1):
            if len(_seg) == 0:
                continue
            ax.plot(u_w[_seg], z_r[_seg], "--", color="#8a8a8a", lw=1.2,
                    zorder=3, label=("换行连接（非喷）" if _first else None))
            _first = False
    idx = np.linspace(0, len(u_w) - 1, 150).astype(int)
    for i in idx:
        if not conv[i]:
            continue
        # 斜喷行腕心 z 与墙点 h 本身就有 D*tan(90-θ) 的偏移, 画对应线会变成
        # 一片斜线, 看起来像"轨迹不水平"(2026-10-27 用户反馈). 只在 90° 行画
        # 近垂直的对应线; 斜喷行的偏移由 2D 图标题/行参数说明.
        if spray_angle_w[i] < 89.5:
            continue
        ax.plot([u_rob[i], u_w[i]], [z_r[i], h_w[i]], "-",
                color=SINGLE, lw=0.6, alpha=0.45, zorder=2)
    # 多工位: 标注文字锚到首站条带内(旧值 0.60~0.62 是整墙口径, 窄带视野下会跑出图)
    _tx = 0.5 * (u_lo + u_hi) if _MULTI else None
    ax.axhline(Z_MIN_ROBOT, color="r", ls=":", lw=1.6)
    ax.text(_tx if _MULTI else 0.60, Z_MIN_ROBOT + 0.008,
            "机器人轨迹安全下限 0.15m", color="r", fontsize=9,
            ha="center" if _MULTI else "left")
    ax.axhline(_hmin_line, color="darkred", ls=":", lw=1.6)
    ax.text(_tx if _MULTI else 0.62, _hmin_line - 0.035,
            _hmin_txt, color="darkred", fontsize=9, ha="center")
    _pel_mid = 0.5 * (_pel_lo + _pel_hi)
    ax.axhspan(_pel_mid - 0.01, _pel_mid + 0.01, color="orchid", alpha=0.25)
    ax.text(_tx if _MULTI else 0.60, _pel_mid + 0.005,
            f"站姿骨盆 {_pel_lo:.2f}~{_pel_hi:.2f}m", fontsize=8, color="purple",
            ha="center" if _MULTI else "left")
    if DUAL:
        _clo, _chi = PELVIS_RANGE["crouch"]
        ax.axhspan(_clo, _chi, color="orchid", alpha=0.18)
        ax.text(_tx if _MULTI else 0.60, _clo - 0.015,
                f"蹲姿骨盆带 {_clo:.2f}~{_chi:.2f}m",
                fontsize=8, color="purple", ha="center" if _MULTI else "left")
    ax.axvline(u_lo, color="#1f7ac2", ls="--", lw=1.2)
    ax.axvline(u_hi, color="#1f7ac2", ls="--", lw=1.2)
    if _MULTI:
        ax.annotate("首站等宽之字形 · 腕心水平线 · 全景见多工位规划图",
                    xy=(0.5 * (u_lo + u_hi), 1.25), xytext=(0.03, 0.97),
                    textcoords="axes fraction", fontsize=11,
                    color="darkred", weight="bold",
                    arrowprops=dict(arrowstyle="->", color="darkred"))
    else:
        _ann = (("等宽完整之字形 · 腕心水平线 · 行角90/80/70/60°·90优先"
                 if _T3_ANGLED else "等宽完整之字形 · 腕心水平线 · 行角90°纯垂直")
                if _ROBOT_ID == "tiangong3"
                else "等宽完整之字形 · 腕心水平线 · 行角离散90/80/70/60°")
        ax.annotate(_ann,
                    xy=(0.5 * (u_lo + u_hi), 1.25), xytext=(0.02, 1.52), fontsize=11,
                    color="darkred", weight="bold",
                    arrowprops=dict(arrowstyle="->", color="darkred"))
    if _MULTI:
        ax.set_xlim(u_lo - 0.30, u_hi + 0.30)
        ax.set_ylim(min(-0.07, pts[:, 1].min(), z_r.min()),
                    max(pts[:, 1].max(), z_r.max()) + 0.15)
    elif CLOUD_PLOT:
        ax.set_xlim(pts[:, 0].min() - 0.10, pts[:, 0].max() + 0.10)
        ax.set_ylim(min(-0.07, pts[:, 1].min(), z_r.min()),
                    max(pts[:, 1].max(), z_r.max()) + 0.15)   # 联合范围: 轨迹不被点云范围截断
    else:
        ax.set_xlim(-0.10, 0.90)
        ax.set_ylim(-0.07, max(1.60, pts[:, 1].max() + 0.15,
                               float(z_r.max()) + 0.12, float(h_w.max()) + 0.12))
    ax.set_aspect("equal")
    _ang_lbl = (("行角90/80/70/60°·90优先·偏航%+.0f°" % _T3_GUN_YAW) if _T3_ANGLED
                else "行角90°纯垂直") if _ROBOT_ID == "tiangong3" \
        else "行角{90,80,70,60}°"
    _pt_lbl = "指向=俯仰+偏航" if _T3_ANGLED else "指向纯俯仰"
    ax.set_xlabel("u 沿墙向右 (m) · 墙面喷涂点 u（纵轴为腕心 z）· " + _ang_lbl + " · " + _pt_lbl)
    ax.set_ylabel("腕心 z (m)")
    if _MULTI:
        ax.set_title(f"{_ROBOT_LABEL} 机器人腕心距墙{D_WRIST:.2f}m · 多工位首站之字形\n"
                     f"腕心z {float(z_r.min()):.2f}→{float(z_r.max()):.2f}m "
                     f"(墙面行高 {float(h_w.min()):.2f}→{float(h_w.max()):.2f}m), "
                     f"首站条带u区间[{u_lo:.2f},{u_hi:.2f}], 站+蹲双姿态先站后蹲, "
                     f"站位离墙{D_ROBOT - 0.04:.2f}~{D_ROBOT + 0.04:.2f}m")
    else:
        ax.set_title(f"{_ROBOT_LABEL} 机器人腕心距墙{D_WRIST:.2f}m · 等宽完整之字形\n"
                     f"腕心z {float(z_r.min()):.2f}→{float(z_r.max()):.2f}m "
                     f"(墙面行高 {float(h_w.min()):.2f}→{float(h_w.max()):.2f}m), "
                     f"统一u区间[{u_lo:.2f},{u_hi:.2f}], "
                     f"{'站+蹲双姿态先站后蹲' if DUAL else '站姿'}, "
                     f"站位离墙{D_ROBOT - 0.04:.2f}~{D_ROBOT + 0.04:.2f}m")
    ax.legend(loc="lower left", markerscale=4, fontsize=9); ax.grid(alpha=0.25)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_robot_path_2d.png"), dpi=130)
    _ph('图2 机器人轨迹')
    plt.close()
    print("[预览] fig_wall_path_2d.png / fig_robot_path_2d.png")


if __name__ == "__main__":
    main()
