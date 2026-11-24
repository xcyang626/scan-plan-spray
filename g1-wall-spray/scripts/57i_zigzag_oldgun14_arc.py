# -*- coding: utf-8 -*-
"""之字形喷涂构建器 57i —— 旧枪 14cm + 弧形换行(2026-11-19, 57f 的另存改).

相对 57f 的改动(用户 2026-11-19 需求):
  * 换行拐弯: 原来行末是"直线竖直下移 + 两个 90° 硬角"; 本版改成
    直径=行距(0.14m)的半圆弧, 与两行端点相切, 圆弧段不喷涂.
    半圆只能向带外弯(相切方向决定, 向带内弯在端点必然出现尖角),
    所以 u 范围要给半径 0.07m 留余量: 弧顶比行端多伸出 0.07m.
  * 速度分开: 直线喷涂 --speed(默认 0.004 m/s), 圆弧 --arc-speed(0.012 m/s).
    时间轴按各自弧长/线段长度算, 关节速度/骨盆速率上限照旧兜底.
  * 仅三行测试: --rows 3 --h-hi 1.75 --h-lo 1.47 -> 1.75/1.61/1.47.
  * 其余(旧枪口径/枪身象限/腰 rp±10/首点支链前瞻/强连续)全沿用 57f.

用法(旧枪 14cm 三行弧形, 腰 yaw±60 / rp±10, 0.70m 站距):
  python3 scripts/57i_zigzag_oldgun14_arc.py --old-gun \
      --rows 3 --h-hi 1.75 --h-lo 1.47 \
      --u-lo 0.175 --u-hi 0.525 \
      --row-spans "0.175,0.525;0.330,0.525;0.330,0.450" \
      --d-wrist 0.40 --speed 0.004 --arc-speed 0.012 \
      --waist-yaw-deg 60 --waist-rp-deg 10 \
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
    ap.add_argument("--arc-turns", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="行末换行用弧形(默认开); --no-arc-turns 回到 57f 直线")
    ap.add_argument("--arc-mode", choices=["semicircle", "rounded"],
                    default="semicircle",
                    help="semicircle=半径行距/2的相切半圆(占 7cm 外扩); "
                         "rounded=两段 1/4 弧+小竖直线(半径 --arc-radius, 外扩更小)")
    ap.add_argument("--arc-radius", type=float, default=None,
                    help="rounded 模式的 1/4 弧半径 m(默认 0.04); "
                         "semicircle 模式固定为行距/2")
    ap.add_argument("--arc-speed", type=float, default=0.012,
                    help="圆弧段路径速度 m/s(不喷涂); 直线喷涂仍用 --speed")
    ap.add_argument("--geom-only", action="store_true",
                    help="只生成墙面几何路径(不跑 IK), 用于快速检查弧形换行")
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
    ap.add_argument("--angle-min-deg", type=float, default=90.0,
                    help="喷枪轴-墙面夹角下限°: 90=必须垂直(旧行为); 60=允许偏离"
                         "法向<=30°的锥内自由(锥外才约束). 默认90保持原口径")
    ap.add_argument("--jump-max", type=float, default=0.6)
    ap.add_argument("--speed", type=float, default=0.004,
                    help="直线喷涂段速度 m/s(57i 默认按 11-19 测试要求 0.004)")
    ap.add_argument("--row-spans", type=str, default=None,
                    help="逐行裁剪: 自上而下每行 'u_lo,u_hi' 用 ';' 分隔; "
                         "缺省=全部用 --u-lo/--u-hi")
    ap.add_argument("--v-vert", type=float, default=0.16,
                    help="纵向(h 方向)速度上限 m/s: 换行段按 dh/v-vert 限速")
    ap.add_argument("--v-max", type=float, default=1.2)
    ap.add_argument("--v-max-transport", type=float, default=0.1,
                    help="起步/回位段关节速度上限 rad/s(默认0.1, 与 57f 上机包一致; "
                         "只影响 start/return, 不影响直线喷涂和圆弧)")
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
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = float(np.deg2rad(a.accept_ax_deg))
    # 斜站: 基座绕世界 z 偏航 β; 世界目标换到基座系 p_base=Rz(-β)(p_world-base)
    byaw = np.deg2rad(float(a.base_yaw_deg))
    _c, _s = np.cos(byaw), np.sin(byaw)
    _Rb = np.array([[_c, _s, 0.0], [-_s, _c, 0.0], [0.0, 0.0, 1.0]])  # Rz(-β)
    _tl = np.deg2rad(float(a.spray_tilt_deg))
    a_t_local = np.array([np.cos(_tl), 0.0, -np.sin(_tl)])  # 垂直面内下倾; spray_angle=90-tilt
    a_t = _Rb @ a_t_local
    # 锥约束(2026-11-23 用户放宽): 只要枪轴-墙面角>=angle_min, 即偏离法向
    # <=30°(默认90 -> cone=None, 完全沿用旧硬姿态).
    ax_cone_deg = (float(90.0 - a.angle_min_deg)
                   if a.angle_min_deg < 90.0 - 1e-9 else None)
    if ax_cone_deg is not None:
        print(f"[57i] 角度放宽: 枪轴-墙面 >= {a.angle_min_deg:.0f}° "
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

    def solve_at(u, h, pz, q_prev, first=False):
        p = target(u, h)
        q_seed = seed_for(u, h)
        d_t = gun_dir(h, pz)
        try:
            fs, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi)
        except Exception:
            fs = q_seed
        fq = None
        try:                      # 象限姿态 6D 种子: 直接落在正确的枪身支上
            fq, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi, R_ref=R_quad(h, pz))
        except Exception:
            pass
        seeds = [q_prev, fs, q_seed] + ([] if fq is None else [fq])
        q, e1, e2, er, info, _ = NS.solve_point(
            p, a_t, seeds, pz, q_seed, q_prev, lo, hi,
            first=first, branch_jump_w=a.branch_jump_w,
            w_roll=a.w_roll_solve, w_post=0.0, w_smooth=0.3,
            roll_ax=LAT, roll_tgt=d_t, ax_cone_deg=ax_cone_deg)
        q, e1, e2, er, info = NS.refine_nullspace(
            q, pz, p, a_t, q_seed, q_prev, lo, hi,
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
                p, a_t, [fq, q_seed], pz, q_seed, q_prev, lo, hi,
                first=first, branch_jump_w=0.0,
                w_roll=a.w_roll_solve, w_post=0.0, w_smooth=0.3,
                roll_ax=LAT, roll_tgt=d_t, ax_cone_deg=ax_cone_deg)
            q2, e12, e22, er2, info2 = NS.refine_nullspace(
                q2, pz, p, a_t, q_seed, q_prev, lo, hi,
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
                q, pz, p, a_t, q_seed, q_prev, lo, hi,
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

    def gun_dir(h, pz):
        """行高+骨盆 -> 枪身横向轴目标; 自由带内经纯外侧平滑过渡."""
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

    def R_quad(h, pz):
        """枪身象限姿态参考(6D 种子用): R@LAT=gun_dir(h,pz), R@N_AX=a_t."""
        d = gun_dir(h, pz)
        d = d - float(d @ _at_n) * _at_n      # 与喷雾轴正交后归一
        n = float(np.linalg.norm(d))
        d = d / n if n > 1e-9 else d_out
        c = np.zeros((3, 3))
        c[:, _jlat] = _slat * d               # R @ LAT = d
        c[:, 2] = -_at_n                      # N_AX=(0,0,-1) -> R@N_AX = a_t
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
              if a.rows > 1 else 0)
    tuples = []          # (u, h, pz, kind, row_id)
    arc_flags = []       # 与 tuples 平行: 该点是否属于圆弧换行
    n_arc_pts = 0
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
            arc_flags.append(False)
        if r < a.rows - 1:
            lo_n, hi_n, rev_n = spans[r + 1]
            rev_n = a.reverse_rows if rev_n is None else rev_n
            u_end = us[-1]
            u_start = (lo_n if (r + 1 + rev_n) % 2 == 0 else hi_n)
            # ---- 弧形换行: 直径=两行高差, 与两行端点相切 ----
            dh_row = abs(hs[r] - hs[r + 1])
            can_arc = (a.arc_turns and abs(u_start - u_end) < 1e-9
                       and dh_row > 1e-9)
            if can_arc:
                # 弧形只能向带外凸(向带内弯端点切向反, 会出尖角):
                # 行末在带右端 -> +u, 左端 -> -u
                at_right = u_end >= 0.5 * (lo_r + hi_r)
                sig = 1.0 if at_right else -1.0
                if a.arc_mode == "semicircle":
                    rad = 0.5 * dh_row
                    if a.arc_radius is not None:
                        if abs(float(a.arc_radius) - rad) > 1e-6:
                            print(f"[57i] 警告: --arc-radius {a.arc_radius:.3f} "
                                  f"!= 行距/2 {rad:.3f}, 半圆相切只能取行距/2; "
                                  f"按 {rad:.3f} 生成", flush=True)
                    n_a = max(4, int(round(np.pi * rad / a.conn_spacing)) + 1)
                    th = np.linspace(0.5 * np.pi, -0.5 * np.pi, n_a)[1:]
                    frac = (0.5 * np.pi - th) / np.pi
                    uu = u_end + sig * rad * np.cos(th)
                    hh = 0.5 * (hs[r] + hs[r + 1]) + rad * np.sin(th)
                    pp = pzr + frac * (pz_row[r + 1] - pzr)
                    Ltot = np.pi * rad
                    desc = f"半圆 R={rad:.3f}"
                else:
                    rad = (float(a.arc_radius) if a.arc_radius is not None
                           else 0.04)
                    rad = min(rad, 0.5 * dh_row - 1e-6)
                    Lq = 0.5 * np.pi * rad
                    Lv = max(0.0, dh_row - 2.0 * rad)
                    Ltot = 2.0 * Lq + Lv
                    n_a = max(8, int(round(Ltot / a.conn_spacing)) + 1)
                    ss = np.linspace(0.0, Ltot, n_a)[1:]
                    frac = ss / max(Ltot, 1e-9)
                    uu = np.empty(len(ss)); hh = np.empty(len(ss))
                    for k, s in enumerate(ss):
                        if s <= Lq:                       # 1/4 弧: 水平 -> 竖直
                            th = s / rad
                            uu[k] = u_end + sig * rad * np.sin(th)
                            hh[k] = hs[r] - rad + rad * np.cos(th)
                        elif s <= Lq + Lv:                # 小竖直线
                            uu[k] = u_end + sig * rad
                            hh[k] = hs[r] - rad - (s - Lq)
                        else:                             # 1/4 弧: 竖直 -> 水平
                            th = (s - Lq - Lv) / rad
                            uu[k] = u_end + sig * rad * np.cos(th)
                            hh[k] = hs[r + 1] + rad - rad * np.sin(th)
                    pp = pzr + frac * (pz_row[r + 1] - pzr)
                    desc = f"圆角 R={rad:.3f}+竖直线 {Lv:.3f}"
                for k in range(len(uu)):
                    tuples.append((float(uu[k]), float(hh[k]), float(pp[k]),
                                   "connector", r))
                    arc_flags.append(True)
                n_arc_pts += len(uu)
                print(f"[57i] 弧 r{r}->r{r+1}: u_end {u_end:.3f} "
                      f"外弯 {desc} 外扩 u={u_end + sig*rad:.3f} "
                      f"转段长 {Ltot:.3f}m {len(uu)}点 "
                      f"(h {hs[r]:.2f}->{hs[r+1]:.2f})", flush=True)
            else:
                fr = np.linspace(0.0, 1.0, n_conn)[1:]
                for f in fr:
                    tuples.append((u_end + f * (u_start - u_end),
                                   h + f * (hs[r + 1] - h),
                                   pzr + f * (pz_row[r + 1] - pzr),
                                   "connector", r))
                    arc_flags.append(False)
                if a.arc_turns:
                    print(f"[57i] 警告: r{r} 换行端点不重合 "
                          f"({u_end:.3f} vs {u_start:.3f}), 用直线", flush=True)
    path = np.array([(u, h, pz) for u, h, pz, k, r in tuples], float)
    kinds = np.array([k for u, h, pz, k, r in tuples])
    rowids = np.array([r for u, h, pz, k, r in tuples])
    is_arc = np.array(arc_flags, bool)
    n = len(path)
    print(f"[57] 自上而下 {a.rows}行 u {a.u_lo:.3f}..{a.u_hi:.3f} "
          f"(宽 {a.u_hi-a.u_lo:.3f}m) h {hs[0]:.2f}->{hs[-1]:.2f} "
          f"{'蹲下' if a.squat else '不蹲'} pelvis {pz_row[0]:.3f}->{pz_row[-1]:.3f} 共{n}点 "
          f"(圆弧 {n_arc_pts}点)")
    if a.geom_only:
        out = os.path.abspath(a.out)
        os.makedirs(out, exist_ok=True)
        np.savez(os.path.join(out, "path_geom.npz"),
                 wall_u=path[:, 0], wall_h=path[:, 1], pelvis=path[:, 2],
                 kind=kinds, row=rowids, arc=is_arc)
        print(f"[57i] geom-only: {n}点 (弧 {int(is_arc.sum())}) -> {out}")
        return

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
        qp = q0; fails = 0
        for i in range(1, pv_end):
            u, h, pz = path[i]
            qi, e1, e2, oki, _gi = solve_at(u, h, pz, qp)
            if oki:
                qp = qi
            else:
                fails += 1
        key = (-fails, margin)
        print(f"[57f] 候选{ci} 裕量{margin:.3f} 预览{pv_end}点 fail{fails}", flush=True)
        if best is None or key > best[0]:
            best = (key, q0, e10, e20)
    _, q0, e10, e20 = best
    q[0] = q0; pe[0] = e10; ae[0] = e20; ok[0] = True; gok[0] = gok0
    q_prev = q0
    for i in range(1, n):
        u, h, pz = path[i]
        # 行首: 先按连续续解; 只有不达标/象限不守时才搜支.
        # 搜支时选"离 q_prev 最近"的达标支(最平滑), 不选裕量最大支
        # ——裕量最大常是伸展限位支, 行内易碎(实测 1.47 行左端 0.47rad 跳).
        if kinds[i] == "stroke" and rowids[i] != rowids[i - 1]:
            qi, e1, e2, oki, goki = solve_at(u, h, pz, q_prev, first=False)
            if not (oki and goki):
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
    gun_ok_z = np.ones(nf, bool)
    m_spray = (kind_full == "stroke") | (kind_full == "connector")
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
    # 名义时间轴: 直线喷涂段 du/speed, 圆弧段 ds/arc_speed, 其余 dq/v_max;
    # 并保证 pelvis 速率<=0.8. 按"目标点类型"判段, 覆盖换行后第一小段.
    arc_full = np.concatenate([np.zeros(n_pre, bool), is_arc[1:],
                               np.zeros(n_post - 1, bool)])
    assert len(arc_full) == nf, (len(arc_full), nf)
    du = np.abs(np.diff(wall_u)); dq = np.abs(np.diff(q_full, axis=0)).max(1)
    dpz = np.abs(np.diff(pz_full))
    dh = np.abs(np.diff(wall_h))
    ds = np.hypot(du, dh)
    kk = kind_full
    dst_stroke = kk[1:] == "stroke"
    dst_arc = arc_full[1:]
    dt = np.full(nf - 1, a.dt_min)
    dt[dst_stroke] = np.maximum(du[dst_stroke] / a.speed, a.dt_min)
    dt[dst_arc] = np.maximum(ds[dst_arc] / max(a.arc_speed, 1e-9), a.dt_min)
    m_other = ~(dst_stroke | dst_arc)
    dt[m_other] = np.maximum(dq[m_other] / a.v_max, a.dt_min)
    dt = np.maximum(dt, np.maximum(dq / a.v_max, a.dt_min))
    dt = np.maximum(dt, dpz / 0.8)          # stand height rate_limit
    dt = np.maximum(dt, dh / max(a.v_vert, 1e-9))
    m_lin = ~dst_arc                        # 非弧段横向分量仍按喷涂速度限速
    dt[m_lin] = np.maximum(dt[m_lin], du[m_lin] / max(a.speed, 1e-9))
    # 起步/回位单独限速: 与 57f 上机包一致(0.1 rad/s), 防动作首尾猛拉.
    # 圆弧段不受影响, 仍由 --arc-speed 决定.
    dst_transport = (kk[1:] == "start") | (kk[1:] == "return")
    if dst_transport.any():
        dt[dst_transport] = np.maximum(
            dt[dst_transport], dq[dst_transport] / max(a.v_max_transport, 1e-9))
        print(f"[57i] 起步/回位限速 {a.v_max_transport:.2f} rad/s: "
              f"{int(dst_transport.sum())} 段 {float(dt[dst_transport].sum()):.1f}s",
              flush=True)
    t_full = np.concatenate([[0.0], np.cumsum(dt)])
    if dst_arc.any():
        print(f"[57i] 时间轴: 直线 {a.speed:.4f}m/s, 圆弧 {a.arc_speed:.4f}m/s, "
              f"弧段 {int(dst_arc.sum())} 段 {float(dt[dst_arc].sum()):.1f}s",
              flush=True)

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    # 实测喷涂角: 枪轴与墙面夹角 theta=90-锥角(相对墙面法向 [1,0,0]).
    # 锥约束放开后不能再用常数 90; 逐点从 FK 算, 供报告/验收.
    n_wall = _Rb @ np.array([1.0, 0.0, 0.0])
    tilt_deg = np.degrees(np.arccos(np.clip(an @ n_wall, -1.0, 1.0)))
    spray_angle = 90.0 - tilt_deg
    m_stroke = kind_full == "stroke"
    if m_stroke.any():
        _sa = spray_angle[m_stroke]
        print(f"[57i] 喷涂角 theta(枪轴-墙面): {_sa.min():.1f}~{_sa.max():.1f}° "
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
             arc=arc_full,
             spray_angle=spray_angle,
             pitch_deg=np.zeros(nf), yaw_deg=np.zeros(nf),
             dir=np.ones(nf, int), t_wp=t_full)
    meta = dict(meta_src)
    meta.update({
        "method": "zigzag_oldgun14_gunquadrant_arc_57i",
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
        "arc_turns": {"enabled": bool(a.arc_turns), "side": "out",
                      "mode": a.arc_mode,
                      "radius_m": (None if a.arc_radius is None
                                   else float(a.arc_radius)),
                      "speed_mps": float(a.arc_speed),
                      "n_points": int(n_arc_pts),
                      "n_segments": int(max(0, a.rows - 1)),
                      "spray": False},
        "speed_mps": float(a.speed),
        "v_max_transport_rad_s": float(a.v_max_transport),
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