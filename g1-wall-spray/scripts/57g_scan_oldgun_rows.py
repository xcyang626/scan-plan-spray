# -*- coding: utf-8 -*-
"""旧枪 14cm 六行逐行可行域扫描 (57f 同口径, 2026-11-18).

目的: 在腰 yaw±60 / roll/pitch±10 + 枪身象限(外+上/下半)约束下, 逐行单点 IK
扫 u, 找每行的绿点区间; 顺带对比站立 pz0.99 与蹲下 pz 的可行域差.
单点可行是乐观界(无链连续要求), 供 57f 选统一宽度/pz 剖面.

用法:
  python3 scripts/57g_scan_oldgun_rows.py [--rp 10] [--yaw 60] \
      [--u-lo 0.105] [--u-hi 0.64] [--step 0.03] [--pz 0.99 0.92 0.85]
输出: 每行 x 每个 pz 的绿+象限 u 区间表.
"""
import argparse
import importlib.util as _su
import json
import os
import sys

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
NS.O_USE = np.array([-0.0750, 0.0, -0.0722 - 0.044])   # 旧枪
NS.O_N = NS.O_USE.copy()
NS.N_AX = np.array([0.0, 0.0, -1.0])
NS.R_HAND_DOWN = NS.hand_down_R()
NS._BRANCH_MODE = "jump"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        BASE, "station/t3_plans/plan_20261111_cont64"))
    ap.add_argument("--warm", default=None,
                    help="热启动计划目录(取其绿+象限点做种子), 如 57f 全链产物")
    ap.add_argument("--n-random", type=int, default=15,
                    help="每点附加随机种子数")
    ap.add_argument("--rows", type=float, nargs="+",
                    default=[1.75, 1.61, 1.47, 1.33, 1.19, 1.05])
    ap.add_argument("--pz", type=float, nargs="+", default=[0.99, 0.92, 0.85])
    ap.add_argument("--u-lo", type=float, default=0.105)
    ap.add_argument("--u-hi", type=float, default=0.64)
    ap.add_argument("--step", type=float, default=0.03)
    ap.add_argument("--d-wrist", type=float, default=None,
                    help="覆盖喷距 m(默认源meta的0.40); 加大=臂回收, 横向可达增")
    ap.add_argument("--base-x", type=float, default=0.0,
                    help="基座 x 偏移(负=离墙更远; 与 57f 同口径, 同事族 -0.05)")
    ap.add_argument("--waist-yaw-deg", type=float, default=60.0)
    ap.add_argument("--waist-rp-deg", type=float, default=10.0)
    ap.add_argument("--safe-margin", type=float, default=0.10)
    ap.add_argument("--gun-tilt-deg", type=float, default=45.0)
    ap.add_argument("--fix-q9-deg", type=float, default=None,
                    help="锁最后一个腕 roll 关节(手不转)到该角度°; None=自由")
    ap.add_argument("--q9-tol-deg", type=float, default=0.0,
                    help="配合 --fix-q9-deg: q9 允许偏离该值的±度(0=完全锁死)")
    ap.add_argument("--angle-min-deg", type=float, default=90.0,
                    help="枪轴-墙面 θ 下限°: 60-90 锥内自由")
    ap.add_argument("--gun-margin-m", type=float, default=0.02)
    ap.add_argument("--shoulder-z", type=float, default=None,
                    help="肩高判据 m; 默认运动学自算(腰rp=0,pz 0.99)")
    ap.add_argument("--free-band-m", type=float, default=0.20)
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

    src = os.path.abspath(a.src)
    tj = np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True)
    q_src = tj["q"].astype(float)
    su = tj["wall_u"].astype(float)
    sh = tj["wall_h"].astype(float)
    pel_src = tj["pelvis"].astype(float)
    wall_x = float(np.median(tj["wall_xyz"].astype(float)[:, 0]))
    meta_src = json.load(open(os.path.join(src, "trajectory_meta.json"),
                              encoding="utf8"))
    base_y = float(meta_src.get("stations", {}).get("base", {}).get("y", 0.0))
    d_wrist = float(meta_src.get("d_wrist", 0.40))
    if a.d_wrist is not None:
        d_wrist = float(a.d_wrist)

    safe = np.minimum(a.safe_margin, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    wrp = np.deg2rad(a.waist_rp_deg)
    for k in (1, 2):
        lo[k] = max(lo[k], -wrp); hi[k] = min(hi[k], wrp)
    wyaw = np.deg2rad(a.waist_yaw_deg)
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)

    # 57f 同口径的枪身象限: LAT / d_up / d_dn / R_quad
    _lat = NS.O_USE - float(NS.O_USE @ NS.N_AX) * NS.N_AX
    LAT = _lat / max(float(np.linalg.norm(_lat)), 1e-9)
    t_g = np.deg2rad(a.gun_tilt_deg)
    _cg, _sg = np.cos(t_g), np.sin(t_g)
    d_up = np.array([0.0, -_cg, +_sg])
    d_dn = np.array([0.0, -_cg, -_sg])
    d_out = np.array([0.0, -1.0, 0.0])
    # 肩高逐 pz 走 (肩 = 骨盆 + sh_off), 蹲行扫描才有意义 (2026-11-18 补)
    _sh_ref = (float(a.shoulder_z) if a.shoulder_z is not None
               else float(NS.chain_points(np.zeros(10), 0.99)[0][3][2]))
    sh_off = _sh_ref - 0.99

    def sh_of(pz):
        return float(pz) + sh_off

    if getattr(a, "fix_q9_deg", None) is not None and getattr(a, "q9_tol_deg", 0.0) > 0:
        _q9 = float(np.deg2rad(a.fix_q9_deg)); _t = float(np.deg2rad(a.q9_tol_deg))
        lo[9] = max(lo[9], _q9 - _t); hi[9] = min(hi[9], _q9 + _t)
    a_t = np.array([1.0, 0.0, 0.0])
    ax_cone = (float(90.0 - a.angle_min_deg)
               if getattr(a, "angle_min_deg", 90.0) < 90.0 - 1e-9 else None)
    _at_n = a_t.copy()
    _jlat = int(np.argmax(np.abs(LAT)))
    _slat = float(np.sign(LAT[_jlat]))

    def gun_dir(h, pz):
        sh_z = sh_of(pz)
        fr_lo = sh_z - a.free_band_m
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
        d = gun_dir(h, pz)
        d = d - float(d @ _at_n) * _at_n
        n = float(np.linalg.norm(d))
        d = d / n if n > 1e-9 else np.array([0.0, -1.0, 0.0])
        c = np.zeros((3, 3))
        c[:, _jlat] = _slat * d
        c[:, 2] = -_at_n
        k = ({0, 1, 2} - {_jlat, 2}).pop()
        c[:, k] = np.cross(c[:, (k + 1) % 3], c[:, (k + 2) % 3])
        return c

    def gun_ok(q, pz, h):
        _, _, _, R, _, _, _ = NS.fk_nozzle_jac(q[None], np.array([pz]))
        off = R[0] @ NS.O_USE
        ok_y = bool(off[1] <= -a.gun_margin_m)
        sh_z = sh_of(pz)
        if h >= sh_z:
            ok_z = bool(off[2] >= +a.gun_margin_m)
        elif h <= sh_z - a.free_band_m:
            ok_z = bool(off[2] <= -a.gun_margin_m)
        else:
            ok_z = True
        return ok_y and ok_z

    us = np.arange(a.u_lo, a.u_hi + 1e-9, a.step)
    acc_p, acc_a = 3.5e-3, np.deg2rad(3.0)
    elbow_ref = np.array([-0.2, -0.8, -0.3])
    # 热启动: 链产物的绿+象限点做种子(链连续分支直接复用)
    q_warm = None
    if a.warm:
        tw = np.load(os.path.join(a.warm, "trajectory.npz"), allow_pickle=True)
        okw = tw["ik_ok"].astype(bool)
        if "gun_ok" in tw:
            okw = okw & tw["gun_ok"].astype(bool)
        q_warm = tw["q"].astype(float)[okw]
        uw = tw["wall_u"].astype(float)[okw]
        hw = tw["wall_h"].astype(float)[okw]
        print(f"[57g] 热启动 {len(q_warm)} 点 from {a.warm}", flush=True)
    print(f"[57g] 扫描 {len(a.rows)}行 x {len(us)}u x pz{a.pz} "
          f"(rp±{a.waist_rp_deg} yaw±{a.waist_yaw_deg} 象限tilt{a.gun_tilt_deg})",
          flush=True)
    for h in a.rows:
        for pz in a.pz:
            d_t = gun_dir(h, pz)
            Rq = R_quad(h, pz)
            greens = []
            for u in us:
                p = np.array([wall_x - d_wrist - a.base_x, u - base_y, h])
                k = int(np.argmin((su - u) ** 2 + (sh - h) ** 2))
                q_seed = np.clip(q_src[k], lo, hi)
                warm = None
                if q_warm is not None and len(q_warm):
                    kw = int(np.argmin((uw - u) ** 2 + (hw - h) ** 2))
                    if abs(uw[kw] - u) < 0.10 and abs(hw[kw] - h) < 0.08:
                        warm = np.clip(q_warm[kw], lo, hi)
                fs = q_seed
                try:
                    fs, _, _ = NS.full_pose_seed(q_seed, pz, p, lo, hi)
                except Exception:
                    pass
                fq = None
                try:
                    fq, _, _ = NS.full_pose_seed(q_seed, pz, p, lo, hi,
                                                 R_ref=Rq)
                except Exception:
                    pass
                rng = np.random.default_rng(7)
                seeds = ([] if warm is None else [warm])
                seeds += ([] if fq is None else [fq]) + [fs, q_seed]
                seeds += [lo + (hi - lo) * rng.random(10)
                          for _ in range(a.n_random)]
                qp = warm if warm is not None else q_seed

                def _try(sd_list):
                    try:
                        q, e1, e2, _, _, _ = NS.solve_point(
                            p, a_t, sd_list, pz, q_seed, qp, lo, hi,
                            first=True, branch_jump_w=0.0,
                            w_roll=0.15, w_post=0.0, w_smooth=0.3,
                            roll_ax=LAT, roll_tgt=d_t,
                            ax_cone_deg=ax_cone)
                        q, e1, e2, _, _ = NS.refine_nullspace(
                            q, pz, p, a_t, q_seed, qp, lo, hi,
                            w_roll=0.30, w_post=0.1, w_smooth=0.8, w_elbow=0.3,
                            elbow_ref=elbow_ref, elbow_delta=0.03,
                            elbow_lref=0.40, elbow_wmax=1.0,
                            elbow_tol=np.deg2rad(20.0),
                            pos_guard=acc_p, ax_guard=acc_a,
                            roll_ax=LAT, roll_tgt=d_t,
                            ax_cone_deg=ax_cone)
                    except Exception:
                        return False
                    ok = bool(e1 <= acc_p + 1e-6 and e2 <= acc_a + 1e-6)
                    return ok and gun_ok(q, pz, h)

                if _try(seeds):
                    greens.append(float(u))
                elif fq is not None and _try([fq, qp]):
                    greens.append(float(u))
            if greens:
                gaps = np.diff(greens)
                # 最大连续区间(不允许缺口——链式可行性要求连续)
                segs = []
                s = greens[0]
                for i in range(len(gaps)):
                    if gaps[i] > a.step * 1.5:
                        segs.append((s, greens[i]))
                        s = greens[i + 1]
                segs.append((s, greens[-1]))
                best = max(segs, key=lambda t: t[1] - t[0])
                seg_txt = " ".join(f"[{p:.3f},{q:.3f}]" for p, q in segs)
                print(f"[57g] h={h:.2f} pz={pz:.2f}: 绿+象限 "
                      f"{len(greens)}/{len(us)} 最大区间 "
                      f"u∈[{best[0]:.3f},{best[1]:.3f}] 宽 "
                      f"{best[1]-best[0]:.3f}m | 各段 {seg_txt}", flush=True)
            else:
                print(f"[57g] h={h:.2f} pz={pz:.2f}: 全灭", flush=True)


if __name__ == "__main__":
    main()
