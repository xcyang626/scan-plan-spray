# -*- coding: utf-8 -*-
"""之字形喷涂构建器 V2b(57 的另存改, 不覆盖原版) —— 首点多种子支链搜索.

相对 57 的改动(2026-11-13, 子智能体 A):
  * 首点(i==0)不再只用 3 个种子: 在 [lo,hi] 内均匀随机撒 --first-seeds 个种子,
    每个 solve_point+refine_nullspace, 在达标候选里挑"离限位裕量最大(最舒适)"
    的一支作为整链起点(参考 43 的 i==0 40 均匀种子做法). 修顶行支链锁死.
  * 腰活动量只统计达标点(IK 失败点顶限位会造成虚高).
  * 其余逻辑与 57 完全一致.

原 57 说明: 自上而下 + 可选蹲下(可变 pelvis) + 整链强连续同支续解.

背景(2026-11-13):
  * 固定 pelvis 0.99 时中间行高(1.25-1.45)IK 换支碎段; 单线定稿证明"强连续同支"
    才是平滑钥匙(顶限位也能 d2=0.012), 而非裕量门.
  * 用户要求: 从上往下喷; 用蹲下(stand_height_target)规避碎段; 不蹲/蹲下两方案并行.
  * stand.yaml: height 指令 0.6..0.98, rate_limit 0.8 m/s. 外部 CSV 剖面=顶部站立
    ~0.99 -> 底部蹲 ~0.78 -> 站回. 本脚本蹲下=逐行降低 pelvis, 让臂够距(h-pz)落平滑区.

坐标约定(与 24 一致): fk_nozzle_jac 基座 [0,0,pz], 目标 z=h 为绝对高度, 臂够距=h-pz.
逐帧 pelvis 存入 pelvis 字段(24/05 已支持). 时间轴交给 50_smooth_time.py.

用法:
  # 不蹲(固定 pelvis)
  python3 scripts/57_zigzag_topdown.py --u-lo -0.10 --u-hi 0.60 --out <plan>
  # 蹲下(顶部 0.98 -> 底部 0.62 线性)
  python3 scripts/57_zigzag_topdown.py --squat --pz-hi 0.98 --pz-lo 0.62 \
      --u-lo -0.10 --u-hi 0.60 --out <plan>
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


NS = _load("ns24", "24_nozzle_nullspace.py")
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
    ap.add_argument("--waist-yaw-deg", type=float, default=12.0)
    ap.add_argument("--waist-rp-deg", type=float, default=6.0)
    ap.add_argument("--branch-jump-w", type=float, default=12.0)
    ap.add_argument("--w-smooth", type=float, default=0.8)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    ap.add_argument("--jump-max", type=float, default=0.6)
    ap.add_argument("--speed", type=float, default=0.08)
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
    ap.add_argument("--per-point-seeds", type=int, default=0,
                    help="每点正常解失败时全局多撒的随机种子数(兜底拓宽可达支链, 取离上点最近可行解); 0=关")
    ap.add_argument("--lookahead-k", type=int, default=5,
                    help="首点候选支里取前 K 支做整链前瞻预览")
    ap.add_argument("--preview-rows", type=int, default=3,
                    help="前瞻预览前几行(覆盖顶行衔接卡点), 选预览失败最少的起始支")
    ap.add_argument("--safe-margin", type=float, default=0.10,
                    help="关节限位安全裕量 rad(默认0.10; 减小可还给肘/腕够距)")
    a = ap.parse_args()

    src = os.path.abspath(a.src)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    meta_src = json.load(open(os.path.join(src, "trajectory_meta.json"),
                              encoding="utf8"))
    q_src = tj["q"].astype(float)
    su = tj["wall_u"].astype(float)
    sh = tj["wall_h"].astype(float)
    wall_x = float(np.median(tj["wall_xyz"].astype(float)[:, 0]))
    base_y = float(meta_src.get("stations", {}).get("base", {}).get("y", 0.0))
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
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = float(np.deg2rad(a.accept_ax_deg))
    # 斜站: 基座绕世界 z 偏航 β; 世界目标换到基座系 p_base=Rz(-β)(p_world-base)
    byaw = np.deg2rad(float(a.base_yaw_deg))
    _c, _s = np.cos(byaw), np.sin(byaw)
    _Rb = np.array([[_c, _s, 0.0], [-_s, _c, 0.0], [0.0, 0.0, 1.0]])  # Rz(-β)
    a_t = _Rb @ np.array([1.0, 0.0, 0.0])
    elbow_ref = np.array([-0.2, -0.8, -0.3])

    def target(u, h):
        pw = np.array([wall_x - d_wrist - a.base_x, u - base_y, h])
        return _Rb @ pw

    def seed_for(u, h):
        k = int(np.argmin((su - u) ** 2 + (sh - h) ** 2))
        return q_src[k].copy()

    def solve_at(u, h, pz, q_prev, first=False):
        p = target(u, h)
        q_seed = seed_for(u, h)
        try:
            fs, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi)
        except Exception:
            fs = q_seed

        def _one(sd):
            qq, ee1, ee2, er, info, _ = NS.solve_point(
                p, a_t, [sd], pz, q_seed, sd, lo, hi,
                first=first, branch_jump_w=a.branch_jump_w,
                w_roll=0.0, w_post=0.0, w_smooth=0.3)
            qq, ee1, ee2, er, info = NS.refine_nullspace(
                qq, pz, p, a_t, q_seed, sd, lo, hi,
                w_roll=0.05, w_post=0.1, w_smooth=a.w_smooth, w_elbow=0.3,
                elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
                elbow_wmax=1.0, elbow_tol=np.deg2rad(a.elbow_tol_deg),
                pos_guard=acc_p, ax_guard=acc_a)
            return (qq, float(ee1), float(ee2),
                    bool(ee1 <= acc_p + 1e-6 and ee2 <= acc_a + 1e-6))
        q, e1, e2, ok = _one(q_prev)
        if ok:
            return q, e1, e2, ok
        # 兜底: 全局多种子, 取离 q_prev 最近的可行解(保连续); 次选裕量大
        if a.per_point_seeds > 0:
            seed_val = int(a.rng_seed + (abs(u) * 1000 + h * 997) % 100000)
            rng = np.random.default_rng(seed_val)
            best = None
            for _ in range(int(a.per_point_seeds)):
                sd = lo + (hi - lo) * rng.random(10)
                try:
                    qq, ee1, ee2, ook = _one(sd)
                except Exception:
                    continue
                if not ook:
                    continue
                dq = float(np.abs(qq - q_prev).max())
                mg = float(np.minimum(qq - lo, hi - qq).min())
                key = (-dq, mg)
                if best is None or key > best[0]:
                    best = (key, qq, ee1, ee2)
            if best is not None:
                _, q, e1, e2 = best
                return q, e1, e2, True
        return q, e1, e2, ok

    def solve_first_candidates(u, h, pz):
        """首点多种子支链搜索: 返回所有达标候选支(去重, 按限位裕量降序), 供整链前瞻挑选."""
        p = target(u, h)
        q_seed = seed_for(u, h)
        try:
            fs, _, _ = NS.full_pose_seed(q_seed, pz, p, lo, hi)
        except Exception:
            fs = q_seed
        rng = np.random.default_rng(a.rng_seed)
        seeds = [q_seed, fs]
        seeds += [lo + (hi - lo) * rng.random(10)
                  for _ in range(max(0, a.first_seeds))]
        span = np.maximum(hi - lo, 1e-9)
        cands = []; seen = []
        for sd in seeds:
            try:
                q, e1, e2, er, info, _ = NS.solve_point(
                    p, a_t, [sd], pz, q_seed, sd, lo, hi,
                    first=True, branch_jump_w=a.branch_jump_w,
                    w_roll=0.0, w_post=0.0, w_smooth=0.3)
                q, e1, e2, er, info = NS.refine_nullspace(
                    q, pz, p, a_t, q_seed, sd, lo, hi,
                    w_roll=0.05, w_post=0.1, w_smooth=a.w_smooth, w_elbow=0.3,
                    elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
                    elbow_wmax=1.0, elbow_tol=np.deg2rad(a.elbow_tol_deg),
                    pos_guard=acc_p, ax_guard=acc_a)
            except Exception:
                continue
            if not (e1 <= acc_p + 1e-6 and e2 <= acc_a + 1e-6):
                continue
            if any(np.abs(q - s).max() < 0.05 for s in seen):
                continue
            seen.append(q.copy())
            margin = float(np.minimum((q - lo) / span, (hi - q) / span).min())
            cands.append((margin, q.copy(), float(e1), float(e2)))
        cands.sort(key=lambda c: -c[0])
        print(f"[57c] 首点支链候选: {len(seeds)}种子 达标去重 {len(cands)} 支", flush=True)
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
    n_row = max(2, int(round((a.u_hi - a.u_lo) / a.spacing)) + 1)
    n_conn = max(2, int(round((hs[0] - hs[1]) / a.conn_spacing)) + 1)
    tuples = []          # (u, h, pz, kind, row_id)
    for r in range(a.rows):
        h, pzr = hs[r], pz_row[r]
        us = (np.linspace(a.u_lo, a.u_hi, n_row) if r % 2 == 0
              else np.linspace(a.u_hi, a.u_lo, n_row))
        start = 0 if r == 0 else 1
        for u in us[start:]:
            tuples.append((u, h, pzr, "stroke", r))
        if r < a.rows - 1:
            u_end = us[-1]
            fr = np.linspace(0.0, 1.0, n_conn)[1:]
            for f in fr:
                tuples.append((u_end, h + f * (hs[r + 1] - h),
                               pzr + f * (pz_row[r + 1] - pzr), "connector", r))
    path = np.array([(u, h, pz) for u, h, pz, k, r in tuples], float)
    kinds = np.array([k for u, h, pz, k, r in tuples])
    rowids = np.array([r for u, h, pz, k, r in tuples])
    n = len(path)
    print(f"[57] 自上而下 {a.rows}行 u {a.u_lo:.3f}..{a.u_hi:.3f} "
          f"(宽 {a.u_hi-a.u_lo:.3f}m) h {hs[0]:.2f}->{hs[-1]:.2f} "
          f"{'蹲下' if a.squat else '不蹲'} pelvis {pz_row[0]:.3f}->{pz_row[-1]:.3f} 共{n}点")

    # ---- 起始支链前瞻 + 整链强连续同支续解 (逐帧 pz) ------------------------
    q = np.zeros((n, 10)); pe = np.zeros(n); ae = np.zeros(n)
    ok = np.zeros(n, bool); jumps = np.zeros(n)
    # 预览长度: 前 preview_rows 行(到下一行首点为止), 覆盖顶行衔接卡点
    pv_end = n
    for r in range(a.preview_rows, a.rows):
        idx_r = np.where(rowids == r)[0]
        if len(idx_r):
            pv_end = int(idx_r[0]); break
    pv_end = max(2, min(pv_end, n))
    cands = solve_first_candidates(path[0, 0], path[0, 1], path[0, 2])
    if not cands:
        print("[57c] 首点无达标候选, 回退单种子", flush=True)
        q0, e10, e20, _ = solve_at(path[0, 0], path[0, 1], path[0, 2],
                                   seed_for(path[0, 0], path[0, 1]), first=True)
        cands = [(0.0, q0, e10, e20)]
    best = None
    K = min(a.lookahead_k, len(cands))
    for ci in range(K):
        margin, q0, e10, e20 = cands[ci]
        qp = q0; fails = 0
        for i in range(1, pv_end):
            u, h, pz = path[i]
            qi, e1, e2, oki = solve_at(u, h, pz, qp)
            if oki:
                qp = qi
            else:
                fails += 1
        key = (-fails, margin)
        print(f"[57c] 候选{ci} 裕量{margin:.3f} 预览{pv_end}点 fail{fails}", flush=True)
        if best is None or key > best[0]:
            best = (key, q0, e10, e20)
    _, q0, e10, e20 = best
    q[0] = q0; pe[0] = e10; ae[0] = e20; ok[0] = True
    q_prev = q0
    for i in range(1, n):
        u, h, pz = path[i]
        qi, e1, e2, oki = solve_at(u, h, pz, q_prev, first=False)
        jumps[i] = float(np.abs(qi - q_prev).max())
        q[i] = qi; pe[i] = e1; ae[i] = e2; ok[i] = oki
        if oki:
            q_prev = qi
        if (i + 1) % 200 == 0:
            print(f"[57] {i+1}/{n} err {e1*1000:.2f}mm ok {oki}", flush=True)
    n_fail = int((~ok).sum()); n_hop = int((jumps > a.jump_max).sum())
    print(f"[57] 达标 {ok.sum()}/{n} 失败 {n_fail} 换支 {n_hop}")
    for r in range(a.rows):
        m = rowids == r
        if m.sum():
            d2 = np.abs(np.diff(q[m], n=2, axis=0)).max() if m.sum() > 2 else 0
            print(f"[57] 行{r} h={hs[r]:.2f} pz={pz_row[r]:.3f} {m.sum()}点 "
                  f"pos {pe[m].max()*1000:.2f}mm d2 {d2:.4f} fail {(~ok[m]).sum()}")
    q_ok = q[ok] if ok.any() else q
    wact = q_ok[:, :3].max(0) - q_ok[:, :3].min(0)
    wact_all = q[:, :3].max(0) - q[:, :3].min(0)
    print(f"[57b] 腰活动量deg(仅达标点) yaw {np.degrees(wact[0]):.1f} "
          f"roll {np.degrees(wact[1]):.1f} pitch {np.degrees(wact[2]):.1f} "
          f"| 含坏点 yaw {np.degrees(wact_all[0]):.1f}")

    # ---- 起步/回位 (实机 M, 逐帧 pz, 首末=M; 回位含站起) --------------------
    def refine_seg(q_ref, pz_arr, first, last):
        qq = np.zeros_like(q_ref)
        ppe = np.zeros(len(q_ref)); aae = np.zeros(len(q_ref))
        rre = np.zeros(len(q_ref)); ook = np.zeros(len(q_ref), bool)
        qq[0] = first; ook[0] = True
        for i in range(1, len(q_ref) - 1):
            pn, an, _, _, _, _, _ = NS.fk_nozzle_jac(
                q_ref[i][None], np.array([pz_arr[i]]))
            qq[i], e1, e2, er, _ = NS.refine_nullspace(
                q_ref[i], pz_arr[i], pn[0], an[0], q_ref[i], qq[i - 1], lo, hi,
                w_roll=0.0, w_post=0.20, w_smooth=0.20, w_elbow=0.3,
                elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
                elbow_wmax=1.0, elbow_tol=np.deg2rad(a.elbow_tol_deg),
                pos_guard=acc_p, ax_guard=acc_a)
            ppe[i], aae[i], rre[i] = e1, e2, er
            ook[i] = (e1 < acc_p + 1e-6 and e2 < acc_a + 1e-6)
        qq[-1] = last; ook[-1] = True
        return qq, ppe, aae, rre, ook

    q_home = np.clip(np.asarray(a.home_q, float), lo, hi)
    pz_home = 0.99
    n_pre = int(round(a.pre_s * a.fps)) + 1
    n_post = int(round(a.post_s * a.fps)) + 1
    s_pre = M31._min_jerk(n_pre); s_post = M31._min_jerk(n_post)
    qref_pre = q_home[None] + s_pre[:, None] * (q[0] - q_home)[None]
    qref_post = q[-1][None] + s_post[:, None] * (q_home - q[-1])[None]
    pz_pre = np.linspace(pz_home, path[0, 2], n_pre)
    pz_post = np.linspace(path[-1, 2], pz_home, n_post)
    q_pre, pe_pre, ae_pre, re_pre, ok_pre = refine_seg(
        qref_pre, pz_pre, q_home, q[0])
    q_post, pe_post, ae_post, re_post, ok_post = refine_seg(
        qref_post, pz_post, q[-1], q_home)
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
    t_full = np.concatenate([[0.0], np.cumsum(dt)])

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=wall_u, wall_h=wall_h, wall_xyz=wall_xyz,
             kind=kind_full, cls=np.where(ok_full, "green", "red"),
             zone=np.where(kind_full == "stroke", "stand", "home"),
             rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw, nozzle_axis=an,
             hand_down_vec=R @ NS.E_Y, q=q_full, pelvis=pz_full,
             pos_err=pe_full, axis_err=ae_full,
             hand_down_err=np.zeros(nf), ik_ok=ok_full,
             spray_angle=np.full(nf, 90.0),
             pitch_deg=np.zeros(nf), yaw_deg=np.zeros(nf),
             dir=np.ones(nf, int), t_wp=t_full)
    meta = dict(meta_src)
    meta.update({
        "method": "zigzag_topdown_chain_continuity_v2b_firstseed",
        "first_seeds": a.first_seeds, "rng_seed": a.rng_seed,
        "safe_margin_rad": a.safe_margin,
        "deployable": bool(abs(a.safe_margin - 0.10) < 1e-9),
        "n_points": nf, "duration_s": float(t_full[-1]),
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