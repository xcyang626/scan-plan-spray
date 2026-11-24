# -*- coding: utf-8 -*-
"""之字形喷涂构建器 57f —— 旧枪版调整(2026-11-18, 57c 的另存改, 不覆盖原版).

相对 57c 的改动(用户 2026-11-18 需求, 基于旧枪 8 行版 plan_20261111_cont64_ca5_home_s):
  * 行距 14 cm: --rows 6 --h-lo 1.05 --h-hi 1.75 (1.05/1.19/1.33/1.47/1.61/1.75).
  * 拟人化: 腰 yaw 不限(--waist-yaw-deg), 腰 roll/pitch 真正钳到 ±10°
    (入口钳位在 24b 里, 源计划 ±25° 的种子不再绕过限位).
  * 枪身象限约束(防压管, 旧枪 LAT=腕系(-1,0,0)):
      1) 全程枪身在臂外侧: 枪挂点-腕心 的 y 分量 <= -margin (基座系 -y=右臂外侧);
      2) 喷上半部分(h>分界)枪在手心上方(z 分量 >= +margin), 下半部分在下方;
    通过 24b 的 roll_ax/roll_tgt 软任务把枪身横向轴锁到目标象限
    (默认 45° 对角, --gun-tilt-deg 可调; 换行段经过"纯外侧"平滑过渡),
    每点 FK 硬校验, 未达标用 4 倍滚转权重再精修一次.
  * 求解器走 24b_nozzle_nullspace_og.py(24 的旁路副本, 原版另一会话在用).

其余逻辑与 57c 一致: 自上而下 + 首点多种子支链前瞻 + 整链强连续同支续解.

用法(旧枪 14cm 六行, 腰 yaw±60 / rp±10):
  python3 scripts/57f_zigzag_oldgun14.py --old-gun \
      --rows 6 --h-lo 1.05 --h-hi 1.75 \
      --u-lo 0.105 --u-hi 0.64 --waist-yaw-deg 60 --waist-rp-deg 10 \
      --out station/t3_plans/<plan>
"""
import argparse
import importlib.util as _su
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "scripts"))


def _load(name, fname):
    sp = _su.spec_from_file_location(
        name, os.path.join(BASE, "scripts", fname))
    mod = _su.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


NS = _load("ns24b", "24b_nozzle_nullspace_og.py")
M31 = _load("m31", "31_start_at_home.py")
NS.O_N = NS.AIRBRUSH_OFFSET.copy()
NS.O_USE = NS.AIRBRUSH_OFFSET.copy()
NS.N_AX = NS.AIRBRUSH_AXIS.copy()
NS.R_HAND_DOWN = NS.hand_down_R()
NS._BRANCH_MODE = "jump"

HOME_M = [-0.0034826, 0.0080023, 0.003652,
          0.1425692, -0.1548118, -0.0070084, -0.3807841,
          0.0017313, -0.0138046, 0.006065]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        BASE, "station/t3_plans/plan_20261111_cont64"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--u-lo", type=float, default=-0.10)
    ap.add_argument("--u-hi", type=float, default=0.60)
    ap.add_argument("--h-lo", type=float, default=1.05)
    ap.add_argument("--h-hi", type=float, default=1.75)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--spacing", type=float, default=0.005)
    ap.add_argument("--conn-spacing", type=float, default=0.005)
    ap.add_argument("--squat", action="store_true", help="启用蹲下(逐行降 pelvis)")
    ap.add_argument("--pz-hi", type=float, default=0.98, help="蹲下: 顶行 pelvis")
    ap.add_argument("--pz-lo", type=float, default=0.62, help="蹲下: 底行 pelvis")
    ap.add_argument("--pz-values", type=float, nargs="+", default=None,
                    help="逐行 pelvis 显式列表(长度=rows, 覆盖 squat/线性); "
                         "用于'中间行蹲/顶底行站'等非单调剖面, 让够距h-pz避开碎段区0.26-0.46")
    ap.add_argument("--pz-fixed", type=float, default=0.99, help="不蹲: 固定 pelvis")
    ap.add_argument("--d-wrist", type=float, default=None,
                    help="覆盖喷距(喷嘴-墙距离)m; 默认meta的0.40; 加大喷距臂前伸少->横向够距增")
    ap.add_argument("--base-yaw-deg", type=float, default=0.0,
                    help="基座斜站偏航(绕世界z)°; 目标换到基座系, 05用meta的base_yaw_deg设四元数; "
                         "真机需工位/底盘把基座实际转该角度")
    ap.add_argument("--base-x", type=float, default=0.0,
                    help="基座相对默认位置的 x 偏移(负=离墙更远); 站距 0.85m 对应 -0.15")
    ap.add_argument("--base-y", type=float, default=None,
                    help="基座在墙坐标系的 u 位置(覆盖源meta stations.base.y; "
                         "不改物理站位, 只是选择喷墙上的哪一段)")
    ap.add_argument("--waist-yaw-deg", type=float, default=12.0)
    ap.add_argument("--reverse-rows", type=int, default=0, choices=[0, 1],
                    help="行走向反向(1=顶行从 u_hi 起笔). 支链边界在行中段时, "
                         "换起笔端可能找到跨整行的单支")
    ap.add_argument("--waist-rp-deg", type=float, default=6.0)
    ap.add_argument("--spray-tilt-deg", type=float, default=0.0,
                    help="喷雾轴垂直面内倾角°(偏法向); spray_angle=90-tilt; 80°喷涂角=tilt10°")
    ap.add_argument("--wrist-limit-deg", type=float, default=None,
                    help="腕关节(wpr=8,wrr=9)限位±度, 防手部大翻转; None=不限")
    ap.add_argument("--branch-jump-w", type=float, default=12.0)
    ap.add_argument("--w-smooth", type=float, default=0.8)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    ap.add_argument("--tool-real", action="store_true",
                    help="真实 airbrush_link 工具: offset (0.0299,0,-0.0455), "
                         "axis +x, 枪身横向 -z (枪身朝下). 旧虚拟枪口径全部作废")
    ap.add_argument("--angle-min-deg", type=float, default=90.0,
                    help="喷枪轴-墙面夹角下限°: 90=必须垂直(旧行为); 60=允许偏离"
                         "法向<=30°的锥内自由(锥外才约束). 默认90保持原口径")
    ap.add_argument("--yaw-follow-deg", type=float, default=None,
                    help="腰 yaw 逐点跟随上限°: 每点只允许相对上一点变这么多; "
                         "None=自由(整段 ±waist-yaw). 用于宽行: yaw 连续爬升不跳支")
    ap.add_argument("--fix-q9-deg", type=float, default=None,
                    help="锁最后一个腕 roll 关节(手不转)到该角度°; None=自由")
    ap.add_argument("--q9-tol-deg", type=float, default=0.0,
                    help="配合 --fix-q9-deg: q9 允许偏离该值的±度(0=完全锁死)")
    ap.add_argument("--tilt-grid-deg", type=float, nargs="+", default=None,
                    help="逐点锥内倾角网格(度), 如 0 10 20 30: 每点按'离上一轴最近'"
                         "顺序试硬 6D 目标, 取第一个达标+枪身象限成立的方向")
    ap.add_argument("--tilt-az-step", type=float, default=45.0,
                    help="倾角方位网格步长°(0/45/.../315)")
    ap.add_argument("--first-from-src", action="store_true",
                    help="行首点直接用源计划 q(钳位后), 不做达标候选搜索. 腰限位"
                         "放宽后多个达标支会让首点选到离链远的支, 前几点落支跳变;"
                         " 锚源计划则整行连续(源支本就连续, 只是留 4-8mm 误差)")
    ap.add_argument("--jump-max", type=float, default=0.6)
    ap.add_argument("--speed", type=float, default=0.08)
    ap.add_argument("--row-spans", type=str, default=None,
                    help="逐行裁剪: 自上而下每行 'u_lo,u_hi' 用 ';' 分隔; "
                         "缺省=全部用 --u-lo/--u-hi")
    ap.add_argument("--arc-turns", action="store_true",
                    help="行端换行用弧形弯道(半圆, 向带内鼓; 仅对齐等宽行有效)")
    ap.add_argument("--gun-lat-deg", type=float, default=None,
                    help="同事族模式: 枪身横向轴目标=正下方向+y(内)偏该角度°, "
                         "取消外侧硬校验只统计; 缺省=外侧族")
    ap.add_argument("--arc-out-m", type=float, default=0.03,
                    help="弧形弯道向带外的水平鼓出半轴 m (垂直半轴=行距/2)")
    ap.add_argument("--arc-speed", type=float, default=0.012,
                    help="弧形弯道线速度 m/s (弧点按路径长度限速)")
    ap.add_argument("--v-vert", type=float, default=0.16,
                    help="纵向(h 方向)速度上限 m/s: 换行段按 dh/v-vert 限速")
    ap.add_argument("--v-max", type=float, default=1.2)
    ap.add_argument("--dt-min", type=float, default=0.01)
    ap.add_argument("--home-q", type=float, nargs=10, default=HOME_M)
    ap.add_argument("--pre-s", type=float, default=2.5)
    ap.add_argument("--post-s", type=float, default=4.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--elbow-tol-deg", type=float, default=20.0)
    ap.add_argument("--first-seeds", type=int, default=40,
                    help="首点均匀随机种子数(支链搜索)")
    ap.add_argument("--rng-seed", type=int, default=7)
    ap.add_argument("--lookahead-k", type=int, default=5,
                    help="首点候选支里取前 K 支做整链前瞻预览")
    ap.add_argument("--preview-rows", type=int, default=3,
                    help="前瞻预览前几行(覆盖顶行衔接卡点), 选预览失败最少的起始支")
    ap.add_argument("--safe-margin", type=float, default=0.10,
                    help="关节限位安全裕量 rad(默认0.10; 减小可还给肘/腕够距)")
    ap.add_argument("--old-gun", action="store_true",
                    help="用旧枪(挂手下方)腕系口径 OFFSET=(-0.075,0,-0.1162), "
                         "不改24常量; 默认=新枪gun90")
    ap.add_argument("--gun-tilt-deg", type=float, default=45.0,
                    help="枪身象限目标仰角°: 上区/下区枪身朝外上/外下; "
                         "0=纯外侧(上下不约束)")
    ap.add_argument("--shoulder-z", type=float, default=None,
                    help="肩高判据 m; 默认从运动学自算(腰rp=0,站高=pz_fixed)")
    ap.add_argument("--free-band-m", type=float, default=0.20,
                    help="肩下自由带厚度 m: 枪低于肩这个距离才强制在手心下")
    ap.add_argument("--gun-margin-m", type=float, default=0.02,
                    help="枪身外侧/上下半硬校验裕量 m")
    ap.add_argument("--w-roll-solve", type=float, default=0.15,
                    help="求解阶段枪身象限软任务权重")
    ap.add_argument("--w-roll-refine", type=float, default=0.30,
                    help="精修阶段枪身象限软任务权重")
    a = ap.parse_args()

    if getattr(a, "fix_q9_deg", None) is not None:
        _q9 = float(np.deg2rad(a.fix_q9_deg))
        _q9tol = float(np.deg2rad(getattr(a, "q9_tol_deg", 0.0)))
        if _q9tol > 1e-9:
            print(f"[q9] 限制 q9(wrist_roll) = {a.fix_q9_deg:.3f}° ±"
                  f"{a.q9_tol_deg:.1f}° (限位带, 不锁死)", flush=True)
        else:
            NS._FIX_IDX = 9
            NS._FIX_VAL = _q9
            print(f"[fix] 锁 q9(wrist_roll) = {a.fix_q9_deg:.4f}° "
                  f"({NS._FIX_VAL:.6f} rad)", flush=True)
    TOOL_REAL = bool(getattr(a, "tool_real", False))
    if TOOL_REAL:
        NS.O_USE = np.array([0.0299, 0.0, -0.0455])
        NS.O_N = NS.O_USE.copy()
        NS.N_AX = np.array([1.0, 0.0, 0.0])
        print("[57f] 真实 airbrush_link: offset (0.0299,0,-0.0455) axis +x "
              "枪身横向 -z (朝下)", flush=True)
    if a.old_gun:
        NS.O_USE = np.array([-0.0750, 0.0, -0.0722 - 0.044])
        NS.O_N = NS.O_USE.copy()
        print("[57f] 旧枪(手下方)口径 OFFSET=(-0.075,0,-0.1162) AXIS=(0,0,-1)")
    # 枪身横向轴(腕系): 偏移里垂直于枪轴的分量方向, 旧枪=(-1,0,0)/新枪=(0,-1,0)
    _lat = NS.O_USE - float(NS.O_USE @ NS.N_AX) * NS.N_AX
    LAT = _lat / max(float(np.linalg.norm(_lat)), 1e-9)

    src = os.path.abspath(a.src)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    meta_src = json.load(open(os.path.join(src, "trajectory_meta.json"),
                              encoding="utf8"))
    q_src = tj["q"].astype(float)
    su = tj["wall_u"].astype(float)
    sh = tj["wall_h"].astype(float)
    # 种子候选只取喷涂/换行点: 源计划的 start/return 点与行点同 u/h,
    # argmin 会先命中 start 的"从 M 出发"姿态 -> 首点/中间点种子差 0.9m.
    ks_src = tj["kind"].astype(str)
    _seed_mask = np.isin(ks_src, ["stroke", "arc", "connector"])
    wall_x = float(np.median(tj["wall_xyz"].astype(float)[:, 0]))
    base_y = float(meta_src.get("stations", {}).get("base", {}).get("y", 0.0))
    if a.base_y is not None:
        base_y = float(a.base_y)
        print(f"[57f] 基座墙坐标 u 覆盖为 {base_y:.3f} (源meta "
              f"{meta_src.get('stations', {}).get('base', {}).get('y', 0.0):.3f})")
    d_wrist = (float(a.d_wrist) if a.d_wrist is not None
               else float(meta_src.get("d_wrist", 0.40)))
    safe = np.minimum(a.safe_margin, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    wrp = np.deg2rad(a.waist_rp_deg)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp); hi[k] = min(hi[k], wrp)
    wyaw = np.deg2rad(a.waist_yaw_deg)
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)
    print(f"[dbg] lo={np.round(lo, 3)} hi={np.round(hi, 3)}", flush=True)
    if a.wrist_limit_deg is not None:
        wl = np.deg2rad(a.wrist_limit_deg)
        for k in (8, 9):  # wpr, wrr 腕关节, 防手部大翻转
            lo[k] = max(lo[k], -wl); hi[k] = min(hi[k], wl)
    if getattr(a, "fix_q9_deg", None) is not None and getattr(a, "q9_tol_deg", 0.0) > 0:
        _q9 = float(np.deg2rad(a.fix_q9_deg)); _t = float(np.deg2rad(a.q9_tol_deg))
        lo[9] = max(lo[9], _q9 - _t); hi[9] = min(hi[9], _q9 + _t)
        print(f"[q9] 限位带 [{np.degrees(lo[9]):+.1f}, {np.degrees(hi[9]):+.1f}]°", flush=True)
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = float(np.deg2rad(a.accept_ax_deg))
    # 斜站: 基座绕世界 z 偏航 β; 世界目标换到基座系 p_base=Rz(-β)(p_world-base)
    byaw = np.deg2rad(float(a.base_yaw_deg))
    _c, _s = np.cos(byaw), np.sin(byaw)
    _Rb = np.array([[_c, _s, 0.0], [-_s, _c, 0.0], [0.0, 0.0, 1.0]])  # Rz(-β)
    _tl = np.deg2rad(float(a.spray_tilt_deg))
    a_t_local = np.array([np.cos(_tl), 0.0, -np.sin(_tl)])  # 垂直面内下倾; spray_angle=90-tilt
    a_t = _Rb @ a_t_local
    grid_axes = []
    if getattr(a, "tilt_grid_deg", None):
        for _t in a.tilt_grid_deg:
            _azs = [0.0] if _t <= 1e-9 else list(np.arange(0.0, 360.0, a.tilt_az_step))
            for _az in _azs:
                _tr = np.deg2rad(_t); _azr = np.deg2rad(_az)
                grid_axes.append((float(_t), float(_az),
                                  _Rb @ np.array([np.cos(_tr),
                                                  np.sin(_tr) * np.cos(_azr),
                                                  np.sin(_tr) * np.sin(_azr)])))
        print(f"[57f] 倾角网格 {len(grid_axes)} 个方向: tilts {a.tilt_grid_deg} "
              f"az-step {a.tilt_az_step}°", flush=True)
    # 锥约束(2026-11-23 用户放宽): 只要枪轴-墙面角>=angle_min, 即偏离法向
    # <=30°(默认90 -> None, 完全沿用旧硬姿态).
    ax_cone_deg = (float(90.0 - a.angle_min_deg)
                   if a.angle_min_deg < 90.0 - 1e-9 else None)
    if ax_cone_deg is not None:
        print(f"[57f] 角度放宽: 枪轴-墙面 >= {a.angle_min_deg:.0f}° "
              f"(法向锥 ±{ax_cone_deg:.0f}°); 锥内轴向任务关闭, 由连续性选支",
              flush=True)
    elbow_ref = np.array([-0.2, -0.8, -0.3])

    def target(u, h):
        pw = np.array([wall_x - d_wrist - a.base_x, u - base_y, h])
        return _Rb @ pw

    def seed_for(u, h):
        if _seed_mask.any():
            _su, _sh = su[_seed_mask], sh[_seed_mask]
            _kk = np.where(_seed_mask)[0]
            k = int(_kk[int(np.argmin((_su - u) ** 2 + (_sh - h) ** 2))])
        else:
            k = int(np.argmin((su - u) ** 2 + (sh - h) ** 2))
        return np.clip(q_src[k], lo, hi)          # 57f: 种子先钳位(源计划rp±25°)

    def solve_at(u, h, pz, q_prev, first=False, axis=None):
        p = target(u, h)
        # yaw 跟随: 每点 yaw 只相对上一点变 <= yaw_follow_deg, 保证腰平滑爬升.
        lo_i, hi_i = lo, hi
        if a.yaw_follow_deg is not None and q_prev is not None:
            _yc = float(q_prev[0]); _tol = np.deg2rad(a.yaw_follow_deg)
            lo_i = lo.copy(); hi_i = hi.copy()
            lo_i[0] = max(lo[0], _yc - _tol); hi_i[0] = min(hi[0], _yc + _tol)
        q_seed = seed_for(u, h)
        ax = a_t if axis is None else axis
        d_t = gun_dir(h, pz)
        d_t = d_t - float(d_t @ ax) * ax
        d_t = d_t / max(float(np.linalg.norm(d_t)), 1e-9)
        try:
            fs, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi)
        except Exception:
            fs = q_seed
        fq = None
        try:                      # 象限姿态 6D 种子: 直接落在正确的枪身支上
            fq, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi, R_ref=R_quad(h, pz, ax))
        except Exception:
            pass
        seeds = [q_prev, fs, q_seed] + ([] if fq is None else [fq])
        if TOOL_REAL:
            # 真枪链多模态, 暖种子在部分 u 落坏分支: 逐点加确定性冷启动种子
            _r = np.random.default_rng(int(abs(u * 1e6) + abs(h * 1e5)) % (2**32))
            seeds += [lo_i + (hi_i - lo_i) * _r.random(10) for _ in range(6)]
        q, e1, e2, er, info, _ = NS.solve_point(
            p, ax, seeds, pz, q_seed, q_prev, lo_i, hi_i,
            first=first, branch_jump_w=a.branch_jump_w,
            w_roll=a.w_roll_solve, w_post=0.0, w_smooth=0.3,
            roll_ax=LAT, roll_tgt=d_t, ax_cone_deg=ax_cone_deg)
        q, e1, e2, er, info = NS.refine_nullspace(
            q, pz, p, ax, q_seed, q_prev, lo_i, hi_i,
            w_roll=a.w_roll_refine, w_post=0.1, w_smooth=a.w_smooth, w_elbow=0.3,
            elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
            elbow_wmax=1.0, elbow_tol=np.deg2rad(a.elbow_tol_deg),
            pos_guard=acc_p, ax_guard=acc_a,
            roll_ax=LAT, roll_tgt=d_t, ax_cone_deg=ax_cone_deg)
        ok = bool(e1 <= acc_p + 1e-6 and e2 <= acc_a + 1e-6)
        gok, _ = gun_check(q, pz, h)
        if ok and not gok and fq is not None:
            # 象限种子二次尝试: 软任务翻不动反向支时, 换支重解
            q2, e12, e22, er2, info2, _ = NS.solve_point(
                p, ax, [fq, q_seed], pz, q_seed, q_prev, lo_i, hi_i,
                first=first, branch_jump_w=0.0,
                w_roll=a.w_roll_solve, w_post=0.0, w_smooth=0.3,
                roll_ax=LAT, roll_tgt=d_t, ax_cone_deg=ax_cone_deg)
            q2, e12, e22, er2, info2 = NS.refine_nullspace(
                q2, pz, p, ax, q_seed, q_prev, lo_i, hi_i,
                w_roll=a.w_roll_refine, w_post=0.1, w_smooth=a.w_smooth,
                w_elbow=0.3, elbow_ref=elbow_ref, elbow_delta=0.03,
                elbow_lref=0.40, elbow_wmax=1.0,
                elbow_tol=np.deg2rad(a.elbow_tol_deg),
                pos_guard=acc_p, ax_guard=acc_a,
                roll_ax=LAT, roll_tgt=d_t, ax_cone_deg=ax_cone_deg)
            ok2 = bool(e12 <= acc_p + 1e-6 and e22 <= acc_a + 1e-6)
            if ok2:
                gok2, _ = gun_check(q2, pz, h)
                if gok2 or not gok:
                    q, e1, e2, info, ok, gok = q2, e12, e22, info2, ok2, gok2
        if ok and not gok:
            # 仍未达标: 4 倍滚转权重再精修一次(主任务仍有硬门)
            q2, e12, e22, er2, info2 = NS.refine_nullspace(
                q, pz, p, ax, q_seed, q_prev, lo_i, hi_i,
                w_roll=4.0 * a.w_roll_refine, w_post=0.05, w_smooth=a.w_smooth,
                w_elbow=0.3, elbow_ref=elbow_ref, elbow_delta=0.03,
                elbow_lref=0.40, elbow_wmax=1.0,
                elbow_tol=np.deg2rad(a.elbow_tol_deg),
                pos_guard=acc_p, ax_guard=acc_a,
                roll_ax=LAT, roll_tgt=d_t, ax_cone_deg=ax_cone_deg)
            if e12 <= acc_p + 1e-6 and e22 <= acc_a + 1e-6:
                gok2, _ = gun_check(q2, pz, h)
                q, e1, e2, info, ok, gok = q2, e12, e22, info2, True, gok2
        return q, float(e1), float(e2), ok, gok

    def solve_grid(u, h, pz, q_prev, cur_ax, first=False):
        """逐点锥内选倾角: 按与 cur_ax 的夹角从小到大试硬 6D 目标."""
        order = sorted(grid_axes, key=lambda g: float(np.degrees(
            np.arccos(np.clip(g[2] @ cur_ax, -1.0, 1.0)))))
        best_fail = None
        for _t, _az, axx in order:
            qi, e1, e2, oki, goki = solve_at(u, h, pz, q_prev, first=first,
                                             axis=axx)
            if oki and goki:
                return qi, e1, e2, True, True, axx
            if best_fail is None or e1 < best_fail[1]:
                best_fail = (qi, e1, e2, oki, goki, axx)
        return best_fail

    def solve_first_candidates(u, h, pz):
        """首点多种子支链搜索: 返回所有达标候选支(去重, 按限位裕量降序), 供整链前瞻挑选."""
        p = target(u, h)
        q_seed = seed_for(u, h)
        try:
            fs, _, _ = NS.full_pose_seed(q_seed, pz, p, lo, hi)
        except Exception:
            fs = q_seed
        d_t = gun_dir(h, pz)
        fq = None
        try:
            fq, _, _ = NS.full_pose_seed(q_seed, pz, p, lo, hi,
                                         R_ref=R_quad(h, pz))
        except Exception:
            pass
        rng = np.random.default_rng(a.rng_seed)
        seeds = ([] if fq is None else [fq]) + [q_seed, fs]
        seeds += [lo + (hi - lo) * rng.random(10)
                  for _ in range(max(0, a.first_seeds))]
        span = np.maximum(hi - lo, 1e-9)
        cands = []; seen = []
        for sd in seeds:
            try:
                q, e1, e2, er, info, _ = NS.solve_point(
                    p, a_t, [sd], pz, q_seed, sd, lo, hi,
                    first=True, branch_jump_w=a.branch_jump_w,
                    w_roll=a.w_roll_solve, w_post=0.0, w_smooth=0.3,
                    roll_ax=LAT, roll_tgt=d_t, ax_cone_deg=ax_cone_deg)
                q, e1, e2, er, info = NS.refine_nullspace(
                    q, pz, p, a_t, q_seed, sd, lo, hi,
                    w_roll=a.w_roll_refine, w_post=0.1, w_smooth=a.w_smooth,
                    w_elbow=0.3, elbow_ref=elbow_ref, elbow_delta=0.03,
                    elbow_lref=0.40, elbow_wmax=1.0,
                    elbow_tol=np.deg2rad(a.elbow_tol_deg),
                    pos_guard=acc_p, ax_guard=acc_a,
                    roll_ax=LAT, roll_tgt=d_t, ax_cone_deg=ax_cone_deg)
            except Exception:
                continue
            if not (e1 <= acc_p + 1e-6 and e2 <= acc_a + 1e-6):
                continue
            gok, _ = gun_check(q, pz, h)
            if not gok:
                continue                     # 起始支必须就在正确枪身象限
            if any(np.abs(q - s).max() < 0.05 for s in seen):
                continue
            seen.append(q.copy())
            margin = float(np.minimum((q - lo) / span, (hi - q) / span).min())
            cands.append((margin, q.copy(), float(e1), float(e2)))
        cands.sort(key=lambda c: -c[0])
        print(f"[57f] 首点支链候选: {len(seeds)}种子 达标+象限 去重 {len(cands)} 支",
              flush=True)
        return cands

    # ---- 几何路径: 自上而下之字 (row0 顶 左->右, conn 下, row1 右->左, ...) ----
    hs = np.linspace(a.h_hi, a.h_lo, a.rows)          # 降序
    if a.pz_values is not None:
        if len(a.pz_values) != a.rows:
            raise SystemExit(f"--pz-values 需 {a.rows} 个, 得到 {len(a.pz_values)}")
        pz_row = np.asarray(a.pz_values, float)
    elif a.squat:
        pz_row = np.linspace(a.pz_hi, a.pz_lo, a.rows)
    else:
        pz_row = np.full(a.rows, a.pz_fixed)
    # ---- 枪身象限目标(旧枪防压管, 用户 2026-11-18 修正判据) ----
    # 判据挂"肩膀高度"而非带宽二分, 且肩高随骨盆走(sh = pz + sh_off):
    # 枪整体高于肩 -> 枪在手心上方; 低于 肩-free_band(默认20cm) -> 枪在
    # 手心下方; 中间过渡带不强制上下, 只要求保持臂外侧.
    _sh_ref = (float(a.shoulder_z) if a.shoulder_z is not None
               else float(NS.chain_points(np.zeros(10), a.pz_fixed,
                                          )[0][3][2]))
    sh_off = _sh_ref - float(a.pz_fixed)       # 肩相对骨盆的固定高度差

    def sh_of(pz):
        return float(pz) + sh_off

    def fr_of(pz):
        return sh_of(pz) - a.free_band_m

    print(f"[57f] 肩高判据: 肩=骨盆+{sh_off:.3f}m, 自由带厚 "
          f"{a.free_band_m:.2f}m (pz0.99 时肩={sh_of(0.99):.3f})", flush=True)
    t_g = np.deg2rad(a.gun_tilt_deg)
    _cg, _sg = np.cos(t_g), np.sin(t_g)
    d_up = _Rb @ np.array([0.0, -_cg, +_sg])   # 上区: 枪身朝外(+上)
    d_dn = _Rb @ np.array([0.0, -_cg, -_sg])   # 下区: 枪身朝外(+下)
    d_out = _Rb @ np.array([0.0, -1.0, 0.0])   # 纯外侧(自由带/起步/回位目标)
    _jlat = int(np.argmax(np.abs(LAT)))        # 枪身横向轴在腕系的分量列
    _slat = float(np.sign(LAT[_jlat]))         # LAT=-e_j 时为 -1
    _at_n = a_t / max(float(np.linalg.norm(a_t)), 1e-9)

    _col_dir = (None if a.gun_lat_deg is None
                else _Rb @ np.array([0.0,
                                     np.sin(np.deg2rad(a.gun_lat_deg)),
                                     -np.cos(np.deg2rad(a.gun_lat_deg))]))

    def gun_dir(h, pz):
        """行高+骨盆 -> 枪身横向轴目标; 自由带内经纯外侧平滑过渡."""
        if TOOL_REAL:
            return np.array([0.0, 0.0, -1.0])
        if _col_dir is not None:
            return _col_dir
        sh_z = sh_of(pz)
        fr_lo = fr_of(pz)
        if h >= sh_z:
            return d_up
        if h <= fr_lo:
            return d_dn
        mid = 0.5 * (sh_z + fr_lo)
        if h >= mid:
            f = (sh_z - h) / max(sh_z - mid, 1e-9)
            base, tgt = d_up, d_out
        else:
            f = (mid - h) / max(mid - fr_lo, 1e-9)
            base, tgt = d_out, d_dn
        v = (1.0 - f) * base + f * tgt
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else d_out

    def R_quad(h, pz, axis=None):
        """枪身象限姿态参考(6D 种子用): R@LAT=gun_dir(h,pz), R@N_AX=axis."""
        _ax = a_t if axis is None else axis
        _ax_n = _ax / max(float(np.linalg.norm(_ax)), 1e-9)
        d = gun_dir(h, pz)
        d = d - float(d @ _ax_n) * _ax_n      # 与喷雾轴正交后归一
        n = float(np.linalg.norm(d))
        d = d / n if n > 1e-9 else d_out
        c = np.zeros((3, 3))
        if TOOL_REAL:
            # N_AX=+x, LAT=-z: R@e_x=axis, R@(-e_z)=d
            c[:, 0] = _ax_n; c[:, 2] = -d
            c[:, 1] = np.cross(c[:, 2], c[:, 0])
            return c
        c[:, _jlat] = _slat * d               # R @ LAT = d
        c[:, 2] = -_ax_n                      # N_AX=(0,0,-1) -> R@N_AX = axis
        k = ({0, 1, 2} - {_jlat, 2}).pop()
        c[:, k] = np.cross(c[:, (k + 1) % 3], c[:, (k + 2) % 3])
        return c

    def gun_off(qq, pzv):
        """q,pz -> 枪挂点相对腕心的世界(基座)系偏移."""
        _, _, _, R, _, _, _ = NS.fk_nozzle_jac(qq[None], np.array([pzv]))
        return R[0] @ NS.O_USE

    def gun_check(qq, pzv, h, z_en=True):
        """硬校验: 枪在臂外侧(±margin); z_en 时按逐点肩高判上/下区."""
        off = gun_off(qq, pzv)
        if TOOL_REAL:
            return bool(off[2] <= -a.gun_margin_m), off
        if _col_dir is not None:
            return True, off
        ok_y = bool(off[1] <= -a.gun_margin_m)
        if not z_en:
            return ok_y, off
        sh_z = sh_of(pzv)
        if h >= sh_z:
            ok_z = bool(off[2] >= +a.gun_margin_m)
        elif h <= sh_z - a.free_band_m:
            ok_z = bool(off[2] <= -a.gun_margin_m)
        else:
            ok_z = True                       # 肩下自由带: 只要求外侧
        return ok_y and ok_z, off
    if a.row_spans:
        _parts = [x for x in a.row_spans.split(";") if x.strip()]
        if len(_parts) != a.rows:
            raise SystemExit(f"--row-spans 需 {a.rows} 段, 得到 {len(_parts)}")
        spans = []
        for x in _parts:
            f = x.split(",")
            spans.append((float(f[0]), float(f[1]),
                          (int(f[2]) if len(f) > 2 else None)))
    else:
        spans = [(a.u_lo, a.u_hi, None)] * a.rows

    def _nrow(lo, hi):
        return max(2, int(round((hi - lo) / a.spacing)) + 1)

    n_conn = (max(2, int(round((hs[0] - hs[1]) / a.conn_spacing)) + 1)
              if a.rows > 1 else 2)
    tuples = []          # (u, h, pz, kind, row_id)
    for r in range(a.rows):
        h, pzr = hs[r], pz_row[r]
        lo_r, hi_r, rev_r = spans[r]
        rev_r = a.reverse_rows if rev_r is None else rev_r
        nr = _nrow(lo_r, hi_r)
        us = (np.linspace(lo_r, hi_r, nr)
              if (r + rev_r) % 2 == 0
              else np.linspace(hi_r, lo_r, nr))
        start = 0 if r == 0 else 1
        for u in us[start:]:
            tuples.append((u, h, pzr, "stroke", r))
        if r < a.rows - 1:
            lo_n, hi_n, rev_n = spans[r + 1]
            rev_n = a.reverse_rows if rev_n is None else rev_n
            u_end = us[-1]
            u_start = (lo_n if (r + 1 + rev_n) % 2 == 0 else hi_n)
            fr = np.linspace(0.0, 1.0, n_conn)[1:]
            aligned = abs(u_start - u_end) < 1e-9
            if a.arc_turns and aligned:
                # 半圆弧弯道: 圆心 (u_end, h_mid), R=行距/2, 向带内鼓
                R = 0.5 * abs(h - hs[r + 1])
                # 椭圆弧向带外鼓: 行末速度朝带外 -> 弧先朝外, 两端切向连续
                inward = -1.0 if u_end <= 0.5 * (lo_r + hi_r) else +1.0
                Ru = a.arc_out_m
                h_mid = 0.5 * (h + hs[r + 1])
                pz_mid = 0.5 * (pzr + pz_row[r + 1])
                for f in fr:
                    phi = np.pi * f
                    tuples.append((u_end + inward * Ru * np.sin(phi),
                                   h_mid + R * np.cos(phi),
                                   pz_mid, "arc", r))
            else:
                for f in fr:
                    tuples.append((u_end + f * (u_start - u_end),
                                   h + f * (hs[r + 1] - h),
                                   pzr + f * (pz_row[r + 1] - pzr),
                                   "connector", r))
    path = np.array([(u, h, pz) for u, h, pz, k, r in tuples], float)
    kinds = np.array([k for u, h, pz, k, r in tuples])
    rowids = np.array([r for u, h, pz, k, r in tuples])
    n = len(path)
    print(f"[57] 自上而下 {a.rows}行 u {a.u_lo:.3f}..{a.u_hi:.3f} "
          f"(宽 {a.u_hi-a.u_lo:.3f}m) h {hs[0]:.2f}->{hs[-1]:.2f} "
          f"{'蹲下' if a.squat else '不蹲'} pelvis {pz_row[0]:.3f}->{pz_row[-1]:.3f} 共{n}点")

    # ---- 起始支链前瞻 + 整链强连续同支续解 (逐帧 pz) ------------------------
    q = np.zeros((n, 10)); pe = np.zeros(n); ae = np.zeros(n)
    ok = np.zeros(n, bool); jumps = np.zeros(n); gok = np.zeros(n, bool)
    # 预览长度: 前 preview_rows 行(到下一行首点为止), 覆盖顶行衔接卡点
    pv_end = n
    for r in range(a.preview_rows, a.rows):
        idx_r = np.where(rowids == r)[0]
        if len(idx_r):
            pv_end = int(idx_r[0]); break
    pv_end = max(2, min(pv_end, n))
    if grid_axes:
        # 首点也用倾角网格: 纯 90° 候选在带角(如 1.75/最右端)常全灭.
        _q0s = seed_for(path[0, 0], path[0, 1])
        _rng0 = np.random.default_rng(a.rng_seed)
        _cold = [lo + (hi - lo) * _rng0.random(10) for _ in range(8)]
        _bf = None
        for _t, _az, _axx in grid_axes:
            _best_ax = None
            for _sd in [_q0s] + _cold:   # 首点倾角网格+冷启动
                _q, _e1, _e2, _ok, _gok = solve_at(
                    path[0, 0], path[0, 1], path[0, 2], _sd, first=True, axis=_axx)
                if _ok and _gok:
                    _bf = (_q, _e1, _e2); break
                if _best_ax is None or _e1 < _best_ax[1]:
                    _best_ax = (_q, _e1, _e2)
            if _bf is not None:
                break
            if _bf is None or _best_ax[1] < _bf[1]:
                _bf = _best_ax
            if _ok and _gok:
                _bf = (_q, _e1, _e2); break
            if _bf is None or _e1 < _bf[1]:
                _bf = (_q, _e1, _e2)
        q0, e10, e20 = _bf
        gok0 = True
        cands = [(0.0, q0, e10, e20)]
        print(f"[57f] 首点倾角网格: pos {e10*1000:.2f}mm axis {np.degrees(e20):.2f}°",
              flush=True)
    elif a.first_from_src:
        # 2026-11-23: 首点锚源计划, 保证整行同支连续(实测腰rp±10时首点搜索
        # 只返回 1 支, 且与前几点不同支, 造成 0.30/0.47 落支跳变).
        q0 = seed_for(path[0, 0], path[0, 1])
        p0 = target(path[0, 0], path[0, 1])
        pn0, an0, _, _, _, _, _ = NS.fk_nozzle_jac(
            q0[None], np.array([path[0, 2]]))
        e10 = float(np.linalg.norm(p0 - pn0[0]))
        e20 = float(np.arccos(np.clip(an0[0] @ a_t, -1, 1)))
        gok0 = True
        cands = [(0.0, q0, e10, e20)]
        print(f"[57f] 首点锚源计划: u={path[0,0]:.3f} pos {e10*1000:.2f}mm "
              f"axis {np.degrees(e20):.2f}°", flush=True)
    else:
        cands = solve_first_candidates(path[0, 0], path[0, 1], path[0, 2])
    if not cands:
        print("[57f] 首点无达标候选, 回退单种子", flush=True)
        q0, e10, e20, _, gok0 = solve_at(path[0, 0], path[0, 1], path[0, 2],
                                        seed_for(path[0, 0], path[0, 1]),
                                        first=True)
        cands = [(0.0, q0, e10, e20)]
    else:
        gok0 = True
    best = None
    K = min(a.lookahead_k, len(cands))
    for ci in range(K):
        margin, q0, e10, e20 = cands[ci]
        qp = q0; fails = 0; maxjump = 0.0; sumjump = 0.0
        for i in range(1, pv_end):
            u, h, pz = path[i]
            qi, e1, e2, oki, _gi = solve_at(u, h, pz, qp)
            if oki:
                j = float(np.abs(qi - qp).max())
                maxjump = max(maxjump, j); sumjump += j
                qp = qi
            else:
                fails += 1
        # 2026-11-23: 预览选支必须惩罚跳变. 腰限位放宽后多个分支都能达标,
        # 只按 (fail, margin) 会选"前几点内落支"的起始支(实测 dq 0.30+0.47).
        key = (-fails, -round(maxjump, 4), -round(sumjump, 4), margin)
        print(f"[57f] 候选{ci} 裕量{margin:.3f} 预览{pv_end}点 fail{fails} "
              f"jump max {maxjump:.3f} sum {sumjump:.2f}", flush=True)
        if best is None or key > best[0]:
            best = (key, q0, e10, e20)
    _, q0, e10, e20 = best
    q[0] = q0; pe[0] = e10; ae[0] = e20; ok[0] = True; gok[0] = gok0
    q_prev = q0
    cur_ax = a_t
    for i in range(1, n):
        u, h, pz = path[i]
        # 行首: 先按连续续解; 只有不达标/象限不守时才搜支.
        # 搜支时选"离 q_prev 最近"的达标支(最平滑), 不选裕量最大支
        # ——裕量最大常是伸展限位支, 行内易碎(实测 1.47 行左端 0.47rad 跳).
        if kinds[i] == "stroke" and rowids[i] != rowids[i - 1]:
            if grid_axes:
                qi, e1, e2, oki, goki, cur_ax = solve_grid(
                    u, h, pz, q_prev, cur_ax, first=False)
            else:
                qi, e1, e2, oki, goki = solve_at(u, h, pz, q_prev, first=False)
            if not (oki and goki) and not grid_axes:
                cands_r = solve_first_candidates(u, h, pz)
                if cands_r:
                    jb = min(range(len(cands_r)),
                             key=lambda k: float(
                                 np.abs(cands_r[k][1] - q_prev).max()))
                    qi, e1, e2 = cands_r[jb][1], cands_r[jb][2], cands_r[jb][3]
                    oki, goki = True, True
                    print(f"[57f] 行首(i={i}, h={h:.2f}) 续解不达标, "
                          f"采纳搜索支(最平滑) 跳变"
                          f"{float(np.abs(qi - q_prev).max()):.3f} "
                          f"err {e1*1000:.2f}mm", flush=True)
        else:
            if grid_axes:
                qi, e1, e2, oki, goki, cur_ax = solve_grid(
                    u, h, pz, q_prev, cur_ax, first=False)
            else:
                qi, e1, e2, oki, goki = solve_at(u, h, pz, q_prev, first=False)
        jumps[i] = float(np.abs(qi - q_prev).max())
        q[i] = qi; pe[i] = e1; ae[i] = e2; ok[i] = oki; gok[i] = goki
        if oki:
            q_prev = qi
        if (i + 1) % 200 == 0:
            print(f"[57f] {i+1}/{n} err {e1*1000:.2f}mm ok {oki} "
                  f"gun {goki}", flush=True)
    n_fail = int((~ok).sum()); n_hop = int((jumps > a.jump_max).sum())
    n_gviol = int((ok & ~gok).sum())
    print(f"[57f] 达标 {ok.sum()}/{n} 失败 {n_fail} 换支 {n_hop} "
          f"枪身象限违例(达标点中) {n_gviol}")
    for r in range(a.rows):
        m = rowids == r
        if m.sum():
            d2 = np.abs(np.diff(q[m], n=2, axis=0)).max() if m.sum() > 2 else 0
            print(f"[57f] 行{r} h={hs[r]:.2f} pz={pz_row[r]:.3f} {m.sum()}点 "
                  f"pos {pe[m].max()*1000:.2f}mm d2 {d2:.4f} "
                  f"fail {(~ok[m]).sum()} 枪违例 {(ok[m] & ~gok[m]).sum()}")
    q_ok = q[ok] if ok.any() else q
    wact = q_ok[:, :3].max(0) - q_ok[:, :3].min(0)
    wact_all = q[:, :3].max(0) - q[:, :3].min(0)
    print(f"[57b] 腰活动量deg(仅达标点) yaw {np.degrees(wact[0]):.1f} "
          f"roll {np.degrees(wact[1]):.1f} pitch {np.degrees(wact[2]):.1f} "
          f"| 含坏点 yaw {np.degrees(wact_all[0]):.1f}")

    # ---- 起步/回位 (实机 M, 逐帧 pz, 首末=M; 回位含站起) --------------------
    def refine_seg(q_ref, pz_arr, first, last, d_t, hs_seg):
        """hs_seg: 该段各点的行高(用于枪身校验), 与 pz_arr 等长."""
        qq = np.zeros_like(q_ref)
        ppe = np.zeros(len(q_ref)); aae = np.zeros(len(q_ref))
        rre = np.zeros(len(q_ref)); ook = np.zeros(len(q_ref), bool)
        gseg = np.zeros(len(q_ref), bool)
        qq[0] = first; ook[0] = True
        gseg[0], _ = gun_check(first, pz_arr[0], hs_seg[0], z_en=False)
        for i in range(1, len(q_ref) - 1):
            pn, an, _, _, _, _, _ = NS.fk_nozzle_jac(
                q_ref[i][None], np.array([pz_arr[i]]))
            qq[i], e1, e2, er, _ = NS.refine_nullspace(
                q_ref[i], pz_arr[i], pn[0], an[0], q_ref[i], qq[i - 1], lo, hi,
                w_roll=0.20, w_post=0.20, w_smooth=0.20, w_elbow=0.3,
                elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
                elbow_wmax=1.0, elbow_tol=np.deg2rad(a.elbow_tol_deg),
                pos_guard=acc_p, ax_guard=acc_a,
                roll_ax=LAT, roll_tgt=d_t)
            ppe[i], aae[i], rre[i] = e1, e2, er
            ook[i] = (e1 < acc_p + 1e-6 and e2 < acc_a + 1e-6)
            gseg[i], _ = gun_check(qq[i], pz_arr[i], hs_seg[i], z_en=False)
        qq[-1] = last; ook[-1] = True
        gseg[-1], _ = gun_check(last, pz_arr[-1], hs_seg[-1], z_en=False)
        return qq, ppe, aae, rre, ook, gseg

    q_home = np.clip(np.asarray(a.home_q, float), lo, hi)
    pz_home = 0.99
    n_pre = int(round(a.pre_s * a.fps)) + 1
    n_post = int(round(a.post_s * a.fps)) + 1
    s_pre = M31._min_jerk(n_pre); s_post = M31._min_jerk(n_post)
    qref_pre = q_home[None] + s_pre[:, None] * (q[0] - q_home)[None]
    qref_post = q[-1][None] + s_post[:, None] * (q_home - q[-1])[None]
    pz_pre = np.linspace(pz_home, path[0, 2], n_pre)
    pz_post = np.linspace(path[-1, 2], pz_home, n_post)
    q_pre, pe_pre, ae_pre, re_pre, ok_pre, g_pre = refine_seg(
        qref_pre, pz_pre, q_home, q[0], d_out,
        np.full(n_pre, path[0, 1]))
    q_post, pe_post, ae_post, re_post, ok_post, g_post = refine_seg(
        qref_post, pz_post, q[-1], q_home, d_out,
        np.full(n_post, path[-1, 1]))
    print(f"[57f] 起步/回位 枪身象限违例 "
          f"{int((~g_pre).sum())}/{len(g_pre)} + {int((~g_post).sum())}/{len(g_post)}")
    q_full = np.vstack([q_pre, q[1:], q_post[1:]])
    pe_full = np.concatenate([pe_pre, pe[1:], pe_post[1:]])
    ae_full = np.concatenate([ae_pre, ae[1:], ae_post[1:]])
    ok_full = np.concatenate([ok_pre, ok[1:], ok_post[1:]])
    pz_full = np.concatenate([pz_pre, path[1:, 2], pz_post[1:]])
    kind_full = np.concatenate([np.array(["start"] * n_pre), kinds[1:],
                                np.array(["return"] * (n_post - 1))])
    wall_u = np.concatenate([np.full(n_pre, path[0, 0]), path[1:, 0],
                             np.full(n_post - 1, path[-1, 0])])
    wall_h = np.concatenate([np.full(n_pre, path[0, 1]), path[1:, 1],
                             np.full(n_post - 1, path[-1, 1])])
    nf = len(q_full)
    wall_xyz = np.column_stack([np.full(nf, wall_x), wall_u, wall_h])
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_full, pz_full)
    # 枪身象限全量复核(与 gun_check 同口径): 枪挂点-腕心 世界系偏移
    gun_off_full = np.einsum('nij,j->ni', R, NS.O_USE)
    gun_ok_y = gun_off_full[:, 1] <= -a.gun_margin_m
    if _col_dir is not None:
        gun_ok_y = np.ones(nf, bool)
    gun_ok_z = np.ones(nf, bool)
    m_spray = (kind_full == "stroke") | (kind_full == "connector") | (kind_full == "arc")
    sh_vec = pz_full + sh_off
    m_up = m_spray & (wall_h >= sh_vec)
    m_dn = m_spray & (wall_h <= sh_vec - a.free_band_m)
    gun_ok_z[m_up] = gun_off_full[m_up, 2] >= +a.gun_margin_m
    gun_ok_z[m_dn] = gun_off_full[m_dn, 2] <= -a.gun_margin_m
    gun_ok_full = gun_ok_y & gun_ok_z
    n_gviol_full = int((~gun_ok_full).sum())
    _zup = float(gun_off_full[m_up, 2].min() * 1000.0) if m_up.any() else float("nan")
    _zdn = float(gun_off_full[m_dn, 2].max() * 1000.0) if m_dn.any() else float("nan")
    print(f"[57f] 全程枪身象限: 违例 {n_gviol_full}/{nf} "
          f"(外侧 y_max {gun_off_full[:,1].max()*1000:.1f}mm; "
          f"上半行 z_min {_zup:.1f}mm; 下半行 z_max {_zdn:.1f}mm)")
    # 名义时间轴(50 重做): 喷涂段 du/speed, 其余 dq/v_max; 并保证 pelvis 速率<=0.8
    du = np.abs(np.diff(wall_u)); dq = np.abs(np.diff(q_full, axis=0)).max(1)
    dpz = np.abs(np.diff(pz_full))
    kk = kind_full
    is_stroke = (kk[:-1] == "stroke") & (kk[1:] == "stroke")
    dt = np.full(nf - 1, a.dt_min)
    dt[is_stroke] = np.maximum(du[is_stroke] / a.speed, a.dt_min)
    dt[~is_stroke] = np.maximum(dq[~is_stroke] / a.v_max, a.dt_min)
    dt = np.maximum(dt, np.maximum(dq / a.v_max, a.dt_min))
    dt = np.maximum(dt, dpz / 0.8)          # stand height rate_limit
    is_arc = (kind_full[:-1] == "arc") & (kind_full[1:] == "arc")
    dl = np.hypot(du, np.diff(wall_h))
    dt[is_arc] = np.maximum(dt[is_arc], dl[is_arc] / max(a.arc_speed, 1e-9))
    dh = np.abs(np.diff(wall_h))            # 纵向(墙面 h 方向)空间限速
    _dv = dh / max(a.v_vert, 1e-9); _dv[is_arc] = 0.0   # 弧线用自身路径速度
    dt = np.maximum(dt, _dv)
    _du = du / max(a.speed, 1e-9); _du[is_arc] = 0.0    # 同上, 弧不受直线速度约束
    dt = np.maximum(dt, _du)
    t_full = np.concatenate([[0.0], np.cumsum(dt)])

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    # 实测喷涂角: 枪轴-墙面 theta=90-锥角(相对墙面法向 [1,0,0]).
    n_wall = _Rb @ np.array([1.0, 0.0, 0.0])
    tilt_deg = np.degrees(np.arccos(np.clip(an @ n_wall, -1.0, 1.0)))
    spray_angle = 90.0 - tilt_deg
    m_stroke = kind_full == "stroke"
    if m_stroke.any():
        _sa = spray_angle[m_stroke]
        print(f"[57f] 喷涂角 theta(枪轴-墙面): {_sa.min():.1f}~{_sa.max():.1f}° "
              f"(mean {_sa.mean():.1f}°; 要求 >= {a.angle_min_deg:.0f}°; "
              f"裕量 {_sa.min() - a.angle_min_deg:+.1f}°)", flush=True)
    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=wall_u, wall_h=wall_h, wall_xyz=wall_xyz,
             kind=kind_full, cls=np.where(ok_full, "green", "red"),
             zone=np.where(kind_full == "stroke", "stand", "home"),
             rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw, nozzle_axis=an,
             hand_down_vec=R @ NS.E_Y, q=q_full, pelvis=pz_full,
             pos_err=pe_full, axis_err=ae_full,
             hand_down_err=np.zeros(nf), ik_ok=ok_full,
             gun_ok=gun_ok_full, gun_off_yz=gun_off_full[:, 1:3],
             spray_angle=spray_angle,
             pitch_deg=np.zeros(nf), yaw_deg=np.zeros(nf),
             dir=np.ones(nf, int), t_wp=t_full)
    meta = dict(meta_src)
    meta.update({
        "method": "zigzag_oldgun14_gunquadrant_57f",
        "gun_quadrant": {
            "lat_wrist": LAT.tolist(),
            "tilt_deg": a.gun_tilt_deg,
            "shoulder_off_m": sh_off, "free_band_m": a.free_band_m,
            "margin_m": a.gun_margin_m,
            "w_roll_solve": a.w_roll_solve, "w_roll_refine": a.w_roll_refine,
            "n_viol_full": n_gviol_full, "n_viol_okpts": n_gviol,
            "off_y_max_mm": float(gun_off_full[:, 1].max() * 1000.0),
            "off_z_min_up_mm": (float(gun_off_full[m_up, 2].min() * 1000.0)
                                if m_up.any() else None),
            "off_z_max_dn_mm": (float(gun_off_full[m_dn, 2].max() * 1000.0)
                                if m_dn.any() else None),
        },
        "first_seeds": a.first_seeds, "rng_seed": a.rng_seed,
        "safe_margin_rad": a.safe_margin,
        "angle_relax": {
            "angle_min_deg": float(a.angle_min_deg),
            "cone_deg": (None if ax_cone_deg is None else float(ax_cone_deg)),
            "spray_angle_min_deg": (float(spray_angle[m_stroke].min())
                                    if m_stroke.any() else None),
            "spray_angle_max_deg": (float(spray_angle[m_stroke].max())
                                    if m_stroke.any() else None),
            "spray_angle_mean_deg": (float(spray_angle[m_stroke].mean())
                                     if m_stroke.any() else None),
            "rule": "锥内轴向任务关闭, 由种子/上一点连续性选支; 锥外推回边界",
        },
        "deployable": bool(abs(a.safe_margin - 0.10) < 1e-9),
        "n_points": nf, "duration_s": float(t_full[-1]),
        "row_spans": spans,
        "zigzag": {"rows": a.rows, "u_lo": a.u_lo, "u_hi": a.u_hi,
                   "width_m": a.u_hi - a.u_lo, "top_down": True,
                   "h_hi": float(hs[0]), "h_lo": float(hs[-1]),
                   "spacing_m": a.spacing,
                   "n_stroke": int((kinds == "stroke").sum()),
                   "n_connector": int((kinds == "connector").sum())},
        "squat": {"enabled": bool(a.squat), "pz_hi": a.pz_hi, "pz_lo": a.pz_lo,
                  "pz_fixed": a.pz_fixed, "pz_row": pz_row.tolist(),
                  "pelvis_min": float(pz_full.min()),
                  "pelvis_max": float(pz_full.max())},
        "waist_yaw_deg": a.waist_yaw_deg, "waist_rp_deg": a.waist_rp_deg,
        "waist_activity_rad": wact.tolist(),
        "continuity": {"branch_jump_w": a.branch_jump_w, "w_smooth": a.w_smooth,
                       "n_fail": n_fail, "n_hop": n_hop},
        "start_return": {"pre_points": n_pre, "post_points": n_post,
                         "home_q": list(a.home_q)},
        "d_wrist": d_wrist,
        "base_yaw_deg": float(a.base_yaw_deg),
    })
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[57] 合计 {nf}点 {t_full[-1]:.2f}s 首末=M "
          f"{np.allclose(q_full[0], q_home)}/{np.allclose(q_full[-1], q_home)} "
          f"pelvis速率max {np.max(dpz/dt):.3f}m/s")
    print("[57] out", out)


if __name__ == "__main__":
    main()