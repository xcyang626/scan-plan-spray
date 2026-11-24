# -*- coding: utf-8 -*-
"""工艺参数测试: 单条直线 —— 喷枪 URDF 可达范围内最长水平线 + 恒速 + 自动启停.

流程:
1) 搜索: 候选行高 × u 粗扫, 用 24 的 solve_point/refine 逐点同支续解,
   找每个行高下最长连续达标区间, 取全局最长 (验收默认 3.5mm/3°, 与 cont64 同);
   注意 --u-scan-lo/hi 默认 0..1.0 只覆盖 1m 墙带; 找 URDF 极限要放宽
   (如 -0.6..1.5), 否则最长线会被扫描边界截断(实测 0.88m -> 1.01m);
2) 最优区间两端二分细化到 ~0.3mm;
3) 按 --spacing (默认 5mm) 重解整线, 恒速时间轴 dt=ds/--speed (默认 0.08 m/s);
   关节速度门只拉伸时间不改路径 (与 42 同口径); 若端点段被速度门拉伸,
   自动裁到最长无拉伸子段, 保证整条线严格恒速 (起喷处不会多喷);
4) 起步/回位 = 实机实测位 M (复用 31 的同支 refine, 首末帧=M, 可重复执行);
5) 输出计划 + spray_timeline.json: 直线开始开枪/结束关枪, 边距可调,
   与 make_spray_timeline.py / vendor 播放器 --spray-timeline 同 schema.
   启停时刻从 t_wp 实际下标取(起步段会被速度门拉长, 不能按名义 pre_s 推算).

用法:
  <isaac_py> scripts/43_single_line_test.py \
      --src station/t3_plans/plan_20261111_cont64 \
      --out station/t3_plans/plan_20261111_line08 --speed 0.08
  # 指定直线(跳过搜索): --h 1.35 --u-lo 0.105 --u-hi 0.64
  # 只看搜索结果不建计划: --search-only
后续: 05 导出 qpos -> 25 MuJoCo 验证 -> 21 导出 vendor CSV (见尾部打印).
"""
import argparse
import csv
import importlib.util as _su
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _load(name, fname):
    sp = _su.spec_from_file_location(
        name, os.path.join(os.path.dirname(os.path.abspath(__file__)), fname))
    mod = _su.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


NS = _load("ns24", "24_nozzle_nullspace.py")
M31 = _load("m31", "31_start_at_home.py")

# 带喷枪 URDF (与 cont64 同口径): 枪口腕系 (-0.075, 0, -0.1162), 喷雾轴腕 -z
NS.O_N = NS.AIRBRUSH_OFFSET.copy()
NS.O_USE = NS.AIRBRUSH_OFFSET.copy()
NS.N_AX = NS.AIRBRUSH_AXIS.copy()
NS.R_HAND_DOWN = NS.hand_down_R()
NS._BRANCH_MODE = "jump"

# 2026-11-05 实机实测起始位 M (cont64_home_s 同源); --home-q 可覆盖
HOME_M = [-0.0034826, 0.0080023, 0.003652,
          0.1425692, -0.1548118, -0.0070084, -0.3807841,
          0.0017313, -0.0138046, 0.006065]


def make_limits(wrp_deg, wyaw_deg=None):
    """腰 roll/pitch 收到 ±wrp_deg, 其余留 0.10rad 安全余量 (与 40 同)."""
    safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    wrp = np.deg2rad(wrp_deg)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp)
        hi[k] = min(hi[k], wrp)
    if wyaw_deg is not None:
        wyaw = np.deg2rad(wyaw_deg)
        lo[0] = max(lo[0], -wyaw)
        hi[0] = min(hi[0], wyaw)
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        BASE, "station/t3_plans/plan_20261111_cont64"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--speed", type=float, default=0.08,
                    help="喷涂恒速 m/s (可调)")
    ap.add_argument("--spacing", type=float, default=0.005,
                    help="直线点距 m")
    ap.add_argument("--h", type=float, default=None,
                    help="指定行高(与 --u-lo/--u-hi 一起跳过搜索)")
    ap.add_argument("--u-lo", type=float, default=None)
    ap.add_argument("--u-hi", type=float, default=None)
    ap.add_argument("--h-lo", type=float, default=1.00)
    ap.add_argument("--h-hi", type=float, default=1.80)
    ap.add_argument("--h-step", type=float, default=0.05)
    ap.add_argument("--u-scan-lo", type=float, default=0.00)
    ap.add_argument("--u-scan-hi", type=float, default=1.00)
    ap.add_argument("--u-step", type=float, default=0.02)
    ap.add_argument("--jump-max", type=float, default=0.6,
                    help="相邻点关节跳变上限 rad (超过=换支, 直线在此断开)")
    ap.add_argument("--min-margin", type=float, default=0.0,
                    help="关节距(安全)限位最小裕量 rad; >0 时只收裕量达标的点, "
                         "避免顶限位导致腕部振荡/速度突变 (默认0=不限)")
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    ap.add_argument("--waist-rp-deg", type=float, default=25.0)
    ap.add_argument("--waist-yaw-deg", type=float, default=None,
                    help="额外限制腰 yaw (deg); 真机 stand 不跟大 yaw, 用 0 做纯臂直线")
    ap.add_argument("--pz", type=float, default=0.99)
    ap.add_argument("--home-q", type=float, nargs=10, default=HOME_M)
    ap.add_argument("--pre-s", type=float, default=2.5)
    ap.add_argument("--post-s", type=float, default=4.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--v-max", type=float, default=1.2,
                    help="关节峰值速度门 rad/s (只拉伸时间)")
    ap.add_argument("--dt-min", type=float, default=0.01)
    ap.add_argument("--elbow-tol-deg", type=float, default=20.0)
    ap.add_argument("--off-lead", type=float, default=0.15,
                    help="直线结束前关枪秒数 (防拖尾)")
    ap.add_argument("--on-lag", type=float, default=0.0,
                    help="直线开始后开枪秒数")
    ap.add_argument("--first-on-lead", type=float, default=0.0,
                    help="提前开枪秒数(预压, 会朝空气喷)")
    ap.add_argument("--last-off-lag", type=float, default=0.0,
                    help="延后关枪秒数(吹净)")
    ap.add_argument("--search-only", action="store_true")
    a = ap.parse_args()
    if a.speed <= 0 or a.spacing <= 0:
        ap.error("--speed/--spacing 必须 > 0")
    if not a.search_only and a.out is None:
        ap.error("--out 必填 (或 --search-only)")
    manual = (a.h is not None and a.u_lo is not None and a.u_hi is not None)
    if not manual and (a.h is not None or a.u_lo is not None
                       or a.u_hi is not None):
        ap.error("--h/--u-lo/--u-hi 要么全给, 要么都不给")

    src = os.path.abspath(a.src)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    meta_src = json.load(open(os.path.join(src, "trajectory_meta.json"),
                              encoding="utf8"))
    q_src = tj["q"].astype(float)
    su = tj["wall_u"].astype(float)
    sh = tj["wall_h"].astype(float)
    wall_x = float(np.median(tj["wall_xyz"].astype(float)[:, 0]))
    base_y = float(meta_src.get("stations", {}).get("base", {}).get("y", 0.0))
    d_wrist = float(meta_src.get("d_wrist", 0.40))
    pz = float(a.pz)
    lo, hi = make_limits(a.waist_rp_deg, a.waist_yaw_deg)
    acc_p = a.accept_pos_mm * 1e-3
    acc_a = float(np.deg2rad(a.accept_ax_deg))
    a_t = np.array([1.0, 0.0, 0.0])
    elbow_ref = np.array([-0.2, -0.8, -0.3])

    def target(u, h):
        return np.array([wall_x - d_wrist, u - base_y, h])

    def seed_for(u, h):
        k = int(np.argmin((su - u) ** 2 + (sh - h) ** 2))
        return q_src[k].copy()

    def solve_at(u, h, q_prev, extra_seed=None):
        p = target(u, h)
        q_seed = seed_for(u, h)
        # 与 24 主流程同口径: stage1 纯主任务(无次级权重), 否则带边 3.5mm
        # 的解会被手滚/姿态软任务拖跑; 种子 = 上一点 + 手滚朝下6D种子 + 源解
        if extra_seed is None:
            try:
                extra_seed, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi)
            except Exception:
                extra_seed = q_seed
        seeds = [q_prev, extra_seed, q_seed]
        q, e1, e2, er, info, _ = NS.solve_point(
            p, a_t, seeds, pz, q_seed, q_prev, lo, hi,
            first=False, branch_jump_w=5.0,
            w_roll=0.0, w_post=0.0, w_smooth=0.0)
        q, e1, e2, er, info = NS.refine_nullspace(
            q, pz, p, a_t, q_seed, q_prev, lo, hi,
            w_roll=0.05, w_post=0.2, w_smooth=0.2, w_elbow=0.3,
            elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
            elbow_wmax=1.0, elbow_tol=np.deg2rad(a.elbow_tol_deg),
            pos_guard=acc_p, ax_guard=acc_a)
        ok = bool(e1 <= acc_p + 1e-6 and e2 <= acc_a + 1e-6)
        if ok and a.min_margin > 0:
            movable = (hi - lo) > 1e-6     # 固定关节(腰)裕量恒0, 不参与
            margin = float(np.minimum(q - lo, hi - q)[movable].min())
            ok = margin >= a.min_margin
        return q, float(e1), float(e2), ok

    # ---- 1) 搜索最长连续达标直线 -------------------------------------------
    search = []
    best = None
    if manual:
        best = (a.u_hi - a.u_lo, a.h, a.u_lo, a.u_hi)
        print(f"[43] 指定直线: h={a.h:.3f} u {a.u_lo:.3f}..{a.u_hi:.3f} "
              f"(长 {best[0]:.3f} m)")
    else:
        hs = np.round(np.arange(a.h_lo, a.h_hi + 1e-9, a.h_step), 3)
        us = np.round(np.arange(a.u_scan_lo, a.u_scan_hi + 1e-9, a.u_step), 3)
        for h in hs:
            q_prev = seed_for(us[0], h)
            run_us, run_qs = [], []
            intervals = []
            n_ok = 0

            def close_run():
                if len(run_us) >= 2:
                    intervals.append((run_us[0], run_us[-1], list(run_qs)))

            for i, u in enumerate(us):
                q, e1, e2, ok = solve_at(u, h, q_prev)
                jump = float(np.abs(q - q_prev).max())
                if ok and (i == 0 or jump <= a.jump_max):
                    n_ok += 1
                    run_us.append(u)
                    run_qs.append(q)
                    q_prev = q
                else:
                    close_run()
                    run_us, run_qs = [], []
                    if ok:
                        # 达标但换支: 旧直线断开, 从该点沿新支开新段
                        n_ok += 1
                        run_us, run_qs = [u], [q]
                        q_prev = q
            close_run()
            if intervals:
                i0, i1, chain = max(intervals, key=lambda t: t[1] - t[0])
                search.append({"h": float(h), "n_ok": n_ok,
                               "u_lo": float(i0), "u_hi": float(i1),
                               "length": float(i1 - i0),
                               "n_intervals": len(intervals)})
                # 等长时取中间行高(1.40m, 工艺测试代表性好)
                key = (i1 - i0, -abs(h - 1.40))
                if best is None or key > (best[0], -abs(best[1] - 1.40)):
                    best = (i1 - i0, float(h), float(i0), float(i1), chain)
                print(f"[43] h={h:.2f} 达标 {n_ok}/{len(us)}  最长连续 "
                      f"u {i0:.3f}..{i1:.3f} ({i1-i0:.3f} m)"
                      f"{f'  共{len(intervals)}段' if len(intervals) > 1 else ''}",
                      flush=True)
            else:
                search.append({"h": float(h), "n_ok": 0, "u_lo": None,
                               "u_hi": None, "length": 0.0})
                print(f"[43] h={h:.2f} 达标 0/{len(us)}", flush=True)
        if best is None:
            raise SystemExit("[43] 搜索范围内无可行直线")

    # ---- 2) 端点二分细化 (沿扫描 q 链两端外扩) ------------------------------
    if manual:
        _, h_best, u0, u1 = best
        q0 = seed_for(u0, h_best)
    else:
        _, h_best, u0, u1, chain = best
        us = np.round(np.arange(a.u_scan_lo, a.u_scan_hi + 1e-9, a.u_step), 3)

        def edge(u_in, u_out, q_in):
            for _ in range(6):          # 0.02/64 ≈ 0.3mm
                um = 0.5 * (u_in + u_out)
                q, e1, e2, ok = solve_at(um, h_best, q_in)
                if ok and np.abs(q - q_in).max() <= a.jump_max:
                    u_in, q_in = um, q
                else:
                    u_out = um
            return u_in, q_in

        q0, q1 = chain[0], chain[-1]
        i0 = int(np.argmin(np.abs(us - u0)))
        i1 = int(np.argmin(np.abs(us - u1)))
        if i0 > 0:
            u0, q0 = edge(u0, us[i0 - 1], q0)
        if i1 < len(us) - 1:
            u1, q1 = edge(u1, us[i1 + 1], q1)
        print(f"[43] 端点细化: h={h_best:.3f} u {u0:.4f}..{u1:.4f} "
              f"(长 {u1-u0:.4f} m)")

    if a.search_only:
        print(json.dumps({"best": {"h": h_best, "u_lo": u0, "u_hi": u1,
                                   "length": u1 - u0}, "search": search},
                         ensure_ascii=False, indent=1))
        return

    # ---- 3) 整线重解 + 恒速时间轴 -------------------------------------------
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    n_line = max(2, int(round((u1 - u0) / a.spacing)) + 1)
    us_line = np.linspace(u0, u1, n_line)
    qs, e1s, e2s, oks = [], [], [], []
    q_prev = q0
    for i, u in enumerate(us_line):
        q, e1, e2, ok = solve_at(u, h_best, q_prev)
        qs.append(q); e1s.append(e1); e2s.append(e2); oks.append(ok)
        if ok:
            q_prev = q
    oks = np.asarray(oks, bool)
    qq = np.asarray(qs)
    # 最长连续子段: 逐点达标 + 相邻无换支 (粗扫达标但细解超差/换支时裁切)
    runs = []
    i = 0
    while i < len(oks):
        if not oks[i]:
            i += 1
            continue
        j = i
        while (j + 1 < len(oks) and oks[j + 1]
               and np.abs(qq[j + 1] - qq[j]).max() <= a.jump_max):
            j += 1
        runs.append((i, j))
        i = j + 1
    i0, i1 = max(runs, key=lambda t: t[1] - t[0])
    if (i0, i1) != (0, len(oks) - 1):
        print(f"[43][警告] 细解 {int((~oks).sum())}/{len(oks)} 点超差或换支, "
              f"裁到最长连续段 {us_line[i0]:.4f}..{us_line[i1]:.4f}")
        us_line = us_line[i0:i1 + 1]
        qs = qs[i0:i1 + 1]; e1s = e1s[i0:i1 + 1]; e2s = e2s[i0:i1 + 1]
        u0, u1 = float(us_line[0]), float(us_line[-1])
    q_line = np.asarray(qs)
    e1s = np.asarray(e1s); e2s = np.asarray(e2s)
    n_line = len(us_line)

    # 恒速裁切: 工艺测试要求整条线都在名义速度. 端点若被关节速度门拉伸
    # (dq/v_max > du/speed), 该段会明显慢于名义速度, 起喷/收枪会在那里多喷;
    # 直接裁到最长无拉伸子段(通常只裁掉起点几毫米).
    n_speed_trim = 0
    ds = np.diff(us_line)                     # 水平直线: 墙点距 = du
    dq_gate = np.abs(np.diff(q_line, axis=0)).max(1)
    gated = dq_gate / a.v_max > ds / a.speed + 1e-9
    if gated.any():
        rr = []
        k = 0
        while k < len(gated):
            if gated[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(gated) and not gated[j + 1]:
                j += 1
            rr.append((k, j))
            k = j + 1
        if not rr:
            raise SystemExit("[43] 整条线都被关节速度门拉伸: 降低 --speed "
                             "或提高 --v-max")
        k0, k1 = max(rr, key=lambda t: t[1] - t[0])
        if (k0, k1) != (0, len(gated) - 1):
            n_speed_trim = int(gated.sum())
            p_lo, p_hi = float(us_line[k0]), float(us_line[k1 + 1])
            print(f"[43][恒速裁切] {n_speed_trim} 段被速度门拉伸, "
                  f"裁到 u {p_lo:.4f}..{p_hi:.4f}")
            us_line = us_line[k0:k1 + 1]
            q_line = q_line[k0:k1 + 1]
            e1s = e1s[k0:k1 + 1]; e2s = e2s[k0:k1 + 1]
            u0, u1 = float(us_line[0]), float(us_line[-1])
            n_line = len(us_line)
            ds = np.diff(us_line)
            dq_gate = np.abs(np.diff(q_line, axis=0)).max(1)

    dt = ds / a.speed
    dt = np.maximum(dt, np.maximum(dq_gate / a.v_max, a.dt_min))
    t_line = np.concatenate([[0.0], np.cumsum(dt)])
    v_act = ds / dt
    print(f"[43] 直线 {n_line} 点, 长 {u1-u0:.4f} m, 名义 {a.speed:.3f} m/s "
          f"-> 实际 {v_act.min():.4f}~{v_act.max():.4f} m/s, "
          f"走线 {t_line[-1]:.2f}s")

    # ---- 4) 起步/回位 (首末=实测 M, 复用 31 同支 refine) ---------------------
    q_home = np.clip(np.asarray(a.home_q, float), lo, hi)
    a31 = SimpleNamespace(
        w_roll_ref=0.0, w_post_ref=0.20, w_smooth_ref=0.20, w_elbow=0.3,
        elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
        elbow_wmax=1.0, elbow_tol_deg=a.elbow_tol_deg,
        pos_guard=acc_p, ax_guard=acc_a, accept_pos=acc_p, accept_ax=acc_a)
    n_pre = int(round(a.pre_s * a.fps)) + 1
    n_post = int(round(a.post_s * a.fps)) + 1
    s_pre = M31._min_jerk(n_pre)
    s_post = M31._min_jerk(n_post)
    qref_pre = q_home[None] + s_pre[:, None] * (q_line[0] - q_home)[None]
    qref_post = q_line[-1][None] + s_post[:, None] * (q_home - q_line[-1])[None]
    q_pre, pe_pre, ae_pre, re_pre, ok_pre = M31._refine_seg(
        qref_pre, pz, lo, hi, a31, q_home, q_line[0])
    q_post, pe_post, ae_post, re_post, ok_post = M31._refine_seg(
        qref_post, pz, lo, hi, a31, q_line[-1], q_home)

    q_full = np.vstack([q_pre, q_line[1:], q_post[1:]])
    t_full = np.concatenate([np.linspace(0.0, a.pre_s, n_pre),
                             a.pre_s + t_line[1:],
                             a.pre_s + t_line[-1]
                             + np.linspace(0.0, a.post_s, n_post)[1:]])
    # 关节速度门 (起步/回位段): 只拉伸时间
    dq_all = np.abs(np.diff(q_full, axis=0)).max(1)
    dt_all = np.diff(t_full)
    need = np.maximum(dt_all, np.maximum(dq_all / a.v_max, a.dt_min))
    n_stretch = int((need > dt_all + 1e-9).sum())
    t_full = np.concatenate([[0.0], np.cumsum(need)])
    v_joint = dq_all / need

    pz_full = np.full(len(q_full), pz)
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_full, pz_full)
    hvec = R @ NS.E_Y
    wall_line = np.column_stack([np.full(n_line, wall_x), us_line,
                                 np.full(n_line, h_best)])
    wall_full = np.vstack([np.tile(wall_line[0], (n_pre, 1)),
                           wall_line[1:],
                           np.tile(wall_line[-1], (n_post - 1, 1))])
    wu_full = np.concatenate([np.full(n_pre, us_line[0]), us_line[1:],
                              np.full(n_post - 1, us_line[-1])])
    wh_full = np.concatenate([np.full(n_pre, h_best),
                              np.full(n_line - 1 + n_post - 1, h_best)])
    # stroke 首点并入 start 段末点(与 31 同), kind 从直线第 2 点起算
    kind_full = np.concatenate([np.array(["start"] * n_pre),
                                np.array(["stroke"] * n_line)[1:],
                                np.array(["return"] * (n_post - 1))])
    cls_full = np.concatenate([np.array(["gray"] * n_pre),
                               np.array(["green"] * (n_line - 1)),
                               np.array(["gray"] * (n_post - 1))])
    zone_full = np.concatenate([np.array(["home"] * n_pre),
                                np.array(["stand"] * (n_line - 1)),
                                np.array(["home"] * (n_post - 1))])
    pos_full = np.concatenate([pe_pre, e1s[1:], pe_post[1:]])
    ax_full = np.concatenate([ae_pre, e2s[1:], ae_post[1:]])
    re_full = np.concatenate([re_pre, np.zeros(n_line - 1), re_post[1:]])
    ik_full = np.concatenate([ok_pre, np.ones(n_line - 1, bool), ok_post[1:]])
    sang_full = np.full(len(q_full), 90.0)
    zero_full = np.zeros(len(q_full))
    dir_full = np.ones(len(q_full), int)

    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=wu_full, wall_h=wh_full, wall_xyz=wall_full,
             kind=kind_full, cls=cls_full, zone=zone_full,
             rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw, nozzle_axis=an,
             hand_down_vec=hvec, q=q_full, pelvis=pz_full,
             pos_err=pos_full, axis_err=ax_full, hand_down_err=re_full,
             ik_ok=ik_full, spray_angle=sang_full,
             pitch_deg=zero_full, yaw_deg=zero_full, dir=dir_full,
             row_heights=np.array([h_best]),
             row_params=np.array([{"h": h_best, "z_w": h_best,
                                   "angle_deg": 90, "dir": 1,
                                   "zone": "stand",
                                   "u_lo": u0, "u_hi": u1}], dtype=object),
             uniform_stroke_u=np.array([u0, u1]), u_robot=base_y,
             t_wp=t_full)

    # ---- 5) 自动启停时间轴 (与 make_spray_timeline 同 schema) ----------------
    # 时刻必须从 t_full 的实际下标取: 起步段会被关节速度门拉伸, 用名义
    # pre_s 会把开枪/关枪算早一个拉伸量(实测 0.65s ≈ 5cm 线长).
    # 首个 kind==stroke 点 = 直线第 2 点(首点并入 start 段, 与 31/时间轴同口径)
    t_line_start = float(t_full[n_pre - 1])              # q_line[0]
    t_line_end = float(t_full[n_pre - 1 + n_line - 1])   # q_line[-1]
    t_st0 = float(t_full[n_pre])                          # 首个 stroke 点
    t_st1 = t_line_end
    t_axis = t_line_start + t_line
    t_on = max(0.0, t_st0 + a.on_lag - a.first_on_lead)
    t_off = min(float(t_full[-1]), t_st1 - a.off_lead + a.last_off_lag)
    if t_off - t_on < 0.3:
        mid = 0.5 * (t_on + t_off)
        t_on, t_off = mid - 0.15, mid + 0.15
    u_on = float(np.interp(t_on, t_axis, us_line))
    u_off = float(np.interp(t_off, t_axis, us_line))
    tl = {
        "plan": out,
        "duration_s": round(float(t_full[-1]), 3),
        "time_base": "trajectory.npz:t_wp",
        "line_start_s": round(t_line_start, 3),
        "line_end_s": round(t_line_end, 3),
        "off_lead_s": a.off_lead, "on_lag_s": a.on_lag,
        "n_rows": 1,
        "rows": [{"row": 1, "t_on": round(t_on, 3), "t_off": round(t_off, 3),
                  "duration": round(t_off - t_on, 3)}],
        "intervals": [[round(t_on, 3), round(t_off, 3)]],
        "events": [{"t": round(t_on, 3), "state": 1},
                   {"t": round(t_off, 3), "state": 0}],
        "speed_mps": a.speed,
        "sprayed_u": [round(u_on, 4), round(u_off, 4)],
        "sprayed_length_m": round(u_off - u_on, 4),
    }
    json.dump(tl, open(os.path.join(out, "spray_timeline.json"), "w",
                       encoding="utf8"), ensure_ascii=False, indent=1)

    # ---- meta / CSV ---------------------------------------------------------
    ks = kind_full == "stroke"
    meta = dict(meta_src)
    meta.update({
        "method": "single_line_process_test",
        "single_line": {
            "h": float(h_best), "u_lo": float(u0), "u_hi": float(u1),
            "length_m": float(u1 - u0), "speed_mps": float(a.speed),
            "spacing_m": float(a.spacing), "n_points": int(n_line),
            "speed_trimmed_segments": int(n_speed_trim),
            "stroke_duration_s": float(t_line[-1]),
            "line_start_s": t_line_start,
            "line_end_s": t_line_end,
            "pre_stretch_s": round(t_line_start - a.pre_s, 4),
            "speed_actual_min_mps": float(v_act.min()),
            "speed_actual_max_mps": float(v_act.max()),
            "search": search,
        },
        "accuracy_policy": "relaxed",
        "accept_pos_mm": a.accept_pos_mm, "accept_ax_deg": a.accept_ax_deg,
        "pos_guard_mm": a.accept_pos_mm, "ax_guard_deg": a.accept_ax_deg,
        "waist_rp_limit_deg": a.waist_rp_deg,
        "tool_model": "airbrush", "nozzle_tracked": True,
        "tracked_point": "nozzle",
        "nozzle_offset_wrist_m": NS.AIRBRUSH_OFFSET.tolist(),
        "nozzle_axis_wrist": NS.AIRBRUSH_AXIS.tolist(),
        "n_points": int(len(q_full)),
        "duration_s": float(t_full[-1]),
        "band_width": round(u1 - u0, 4),
        "uniform_stroke_u": [u0, u1],
        "row_heights": [h_best],
        "row_params": [{"h": h_best, "z_w": h_best, "angle_deg": 90,
                        "dir": 1, "zone": "stand", "u_lo": u0, "u_hi": u1}],
        "h_min_row": h_best, "h_top": h_best,
        "h_min_sprayed": h_best,
        "stroke_geom_ok": True, "angle_rule_ok": True,
        "angle_achieved_deg": [90.0], "row_angle_hist": {"90°": 1},
        "ik_fail": int((~ik_full).sum()),
        "ik_strict": int(ik_full.sum()), "ik_loose": int((~ik_full).sum()),
        "stroke_ik_fail": int((~ik_full[ks]).sum()),
        "nozzle_pos_err_mm": {"max": float(e1s.max() * 1000),
                              "mean": float(e1s.mean() * 1000)},
        "nozzle_axis_err_deg": {"max": float(np.degrees(e2s.max())),
                                "mean": float(np.degrees(e2s.mean()))},
        "q_adj_max_rad": float(dq_all.max()),
        "q_contig_max": float(dq_all.max()),
        "q_jumps_gt06": int((dq_all > 0.6).sum()),
        # 贴限位统计必须按本计划的 q 重算, 不能沿用源计划(cont64)的 600 点
        "joint_limit_points": int((np.minimum(
            q_full - NS._RAW_LO, NS._RAW_HI - q_full).min(1) < 0.01).sum()),
        "joint_margin_min": float(np.minimum(
            q_full - NS._RAW_LO, NS._RAW_HI - q_full).min()),
        "joint_v_max_rad_s": float(v_joint.max()),
        "timing": {"speed_mps": a.speed, "spacing_m": a.spacing,
                   "v_max_rad_s": a.v_max, "dt_min_s": a.dt_min,
                   "stretched_points": n_stretch,
                   "note": "直线恒速; 关节速度门只拉伸时间, 路径未改"},
        "start_return": {
            "enabled": True, "home_q": [float(v) for v in q_home],
            "home_note": "measured on real robot (2026-11-05 M)",
            "pre_s": float(a.pre_s), "post_s": float(a.post_s),
            "pre_points": int(n_pre), "post_points": int(n_post),
            "sequence": "measured_home -> line_start -> spray_line -> "
                        "line_end -> measured_home",
        },
        "source_plan": os.path.basename(src),
    })
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)

    with open(os.path.join(out, "wall_path.csv"), "w", encoding="utf-8",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "zone", "kind", "class", "u_m", "h_m",
                    "world_x_m", "world_y_m", "world_z_m"])
        for k in range(len(q_full)):
            w.writerow([k, zone_full[k], kind_full[k], cls_full[k],
                        f"{wu_full[k]:.4f}", f"{wh_full[k]:.4f}",
                        f"{wall_full[k,0]:.4f}", f"{wu_full[k]:.4f}",
                        f"{wall_full[k,2]:.4f}"])
    with open(os.path.join(out, "robot_path.csv"), "w", encoding="utf-8",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "zone", "kind", "class", "mode", "perp",
                    "wall_u_m", "wall_h_m", "wrist_x_m", "wrist_y_m",
                    "wrist_z_m", "nozzle_x_m", "nozzle_y_m", "nozzle_z_m",
                    "axis_dx", "axis_dy", "axis_dz", "tilt_deg",
                    "spray_angle_deg", "pitch_deg", "yaw_deg", "dir",
                    "ik_ok", "pelvis_z_m", "pos_err_mm", "axis_err_deg",
                    *[f"q{i+1}" for i in range(10)]])
        for k in range(len(q_full)):
            w.writerow([k, zone_full[k], kind_full[k], cls_full[k],
                        "stand", 1, f"{wu_full[k]:.4f}", f"{wh_full[k]:.4f}",
                        f"{pw[k,0]:.4f}", f"{pw[k,1]+base_y:.4f}",
                        f"{pw[k,2]:.4f}", f"{pn[k,0]:.4f}",
                        f"{pn[k,1]+base_y:.4f}", f"{pn[k,2]:.4f}",
                        f"{an[k,0]:.4f}", f"{an[k,1]:.4f}", f"{an[k,2]:.4f}",
                        "0.00", "90.00", "0.00", "0.00", 1,
                        int(ik_full[k]), f"{pz:.4f}",
                        f"{pos_full[k]*1000:.3f}",
                        f"{np.degrees(ax_full[k]):.3f}",
                        *[f"{v:.4f}" for v in q_full[k]]])

    print(f"[43] 合计 {len(q_full)} 点 {t_full[-1]:.2f}s "
          f"(起步实际 {t_line_start:.2f}s + 走线 {t_line[-1]:.2f}s + 回位 "
          f"{t_full[-1] - t_line_end:.2f}s"
          f"{', 速度门拉伸 ' + str(n_stretch) + ' 处' if n_stretch else ''})")
    print(f"[43] 直线误差 pos max {e1s.max()*1000:.2f} mm / "
          f"axis max {np.degrees(e2s.max()):.2f} deg; "
          f"关节峰值 {v_joint.max():.2f} rad/s, 最大步 {dq_all.max():.3f} rad, "
          f"跳变>0.6 {meta['q_jumps_gt06']}")
    print(f"[43] 首帧=末帧=M: {np.allclose(q_full[0], q_home)} / "
          f"{np.allclose(q_full[-1], q_home)}")
    print(f"[43] 启停: 开 {t_on:.2f}s (u={u_on:.3f})  关 {t_off:.2f}s "
          f"(u={u_off:.3f})  实喷 {u_off-u_on:.3f} m")
    print(f"[43] 输出 {out}")
    print("[43] 后续:")
    print(f"  G1W_OUT={out} MOTION_VER=view <isaac_py> scripts/05_export_tiangong.py")
    print(f"  <mujoco_py> scripts/25_validate_nozzle_mujoco.py --plan {out} "
          f"--scene models/tiangong3_mjcf/tiangong3_airbrush_scene.xml")
    print(f"  <isaac_py> scripts/21_plan_to_vendor_csv.py "
          f"--traj {out}/trajectory.npz --meta {out}/trajectory_meta.json "
          f"--out {out}/tiangong3_joint_trajectory_10.csv")
    print(f"  python3 scripts/spray_player.py --timeline {out}/spray_timeline.json "
          f"--dry-run --start-delay 0")


if __name__ == "__main__":
    main()