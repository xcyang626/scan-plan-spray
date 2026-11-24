# -*- coding: utf-8 -*-
"""77 = 真实喷枪(row)微分延续构建器: 逐行连续 IK + 退墙连接段 + 逐帧站高.

背景(2026-11-24):
  * 真实 airbrush 枪轴 = 手的指向(腕系 +x), 喷口 offset (0.0299, 0, -0.0455);
  * 该几何下逐点硬解会换支(0.5~1.3 rad 跳变), 不能直接上机;
  * 用"位置硬任务 + 锥内轴自由"的微分步进沿路径延续, 每行从可行的
    冷启动支出发, 可得到 dq<=0.03 的连续链;
  * 同一行正/反方向会落到不同支: 每行单独给方向(--dir), 由 77 生成计划;
  * "枪身朝下"滚转任务会把自由度挤给腰 roll(实测高位行腰顶限位而失败),
    默认 w_roll=0(枪身随臂), 由验收报告给枪身朝向偏差;
  * 每行可给不同站高(--pz-per-row), 连接段内平滑过渡.

输出: station/t3_plans/<out>/trajectory.npz + trajectory_meta.json
      字段与 57f 兼容(65/22/30 等直接可用).

用法:
  python3 scripts/77_real_rows_diff.py --out station/t3_plans/plan_GA_6row70_rp10 \
    --h 1.47 1.33 1.19 1.05 0.91 0.77 --dir -1 -1 1 -1 1 -1 \
    --pz-per-row 0.99 0.99 0.99 0.99 0.85 0.71 \
    --u-lo 0 --u-hi 0.70 --waist-rp-deg 10 --cone-deg 29 --speed 0.03
"""
import argparse
import importlib.util as _su
import json
import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL_OFF = np.array([-0.075, 0.0, -0.1162])  # 喷口(腕系): 枪网格底部中央 + 腕下 0.044
TOOL_AX = np.array([0.0, 0.0, -1.0])          # 枪轴 = 腕系 -z (2026-11-24 用户确认)
TOOL_LAT = np.array([-1.0, 0.0, 0.0])         # 枪身横向(腕系 -x)
WORLD_AX = np.array([1.0, 0.0, 0.0])           # 世界目标: 墙面法线 +x (锥约束的 a_target)


def _load(name, fname):
    sp = _su.spec_from_file_location(name, os.path.join(BASE, "scripts", fname))
    mod = _su.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


NS = _load("ns77", "24b_nozzle_nullspace_og.py")
NS.O_USE = TOOL_OFF.copy()
NS.O_N = TOOL_OFF.copy()
NS.N_AX = TOOL_AX.copy()
NS._BRANCH_MODE = "jump"


def quintic(s):
    s = float(min(max(s, 0.0), 1.0))
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def build_path(a):
    """返回 waypoints: list of dict(t, p, pz, u, h, kind, dirn)."""
    xw = a.x_wall
    px = xw - a.d_wrist - a.base_x          # 喷嘴目标 x (0.40)
    py = lambda u: u - a.base_y             # noqa: E731
    h_list = a.h
    n_row = len(h_list)
    assert len(a.pz_per_row) == n_row and len(a.dir) == n_row
    wps = []
    t = 0.0

    def add(p, pz, uu, hh, kind, dirn, dt):
        nonlocal t
        t += dt
        wps.append(dict(t=t, p=np.array(p, float), pz=float(pz),
                        u=float(uu), h=float(hh), kind=kind, dirn=int(dirn)))

    for r in range(n_row):
        hh = h_list[r]
        pz = a.pz_per_row[r]
        dirn = a.dir[r]
        us = np.arange(a.u_lo, a.u_hi - 1e-9, a.spacing)  # 与源/验证同网格(不含右端)
        if dirn < 0:
            us = us[::-1]
        # 行起点预热: 起点前一帧是"静止"点(同位置, 时间半帧), 保证 t 严格增
        t += a.dt_row * 0.5
        wps.append(dict(t=t, p=np.array([px, py(us[0]), hh]), pz=pz,
                        u=float(us[0]), h=float(hh), kind="stroke", dirn=dirn))
        for u0, u1 in zip(us[:-1], us[1:]):
            add([px, py(0.5 * (u0 + u1)), hh], pz, 0.5 * (u0 + u1), hh,
                "stroke", dirn, a.dt_row)
        if r == n_row - 1:
            break
        # --- 连接段: 退墙 -> 平移(换行/换端/换站高) -> 进墙 ---
        u_end, u_next = us[-1], a.u_lo if a.dir[r + 1] > 0 else a.u_hi
        h_next, pz_next = h_list[r + 1], a.pz_per_row[r + 1]
        if a.serpentine:
            # 之字形: 贴墙竖直换行(x 不变), pz 同步过渡
            nT = max(3, int(round(abs(h_next - hh) / a.spacing)))
            for i in range(1, nT + 1):
                s_ = i / nT
                hh2 = hh + (h_next - hh) * s_
                pz2 = pz + (pz_next - pz) * quintic(s_)
                add([px, py(u_end), hh2], pz2, u_end, hh2, "turn", dirn, a.dt_row)
            continue
        # A) 退墙
        nA = max(3, int(round(a.retreat_s / a.dt_arc)))
        for i in range(1, nA + 1):
            s = quintic(i / nA)
            add([px - a.arc_out * s, py(u_end), hh], pz, u_end, hh,
                "arc", dirn, a.dt_arc)
        # B) 平移
        dy = abs(u_next - u_end)
        dh = abs(h_next - hh)
        durB = max(0.2, max(dy, dh) / a.arc_speed)
        nB = max(2, int(round(durB / a.dt_arc)))
        for i in range(1, nB + 1):
            s = quintic(i / nB)
            uu = u_end + (u_next - u_end) * s
            hh2 = hh + (h_next - hh) * s
            add([px - a.arc_out, py(uu), hh2], pz + (pz_next - pz) * s,
                uu, hh2, "arc", dirn, a.dt_arc)
        # C) 进墙
        for i in range(1, nA + 1):
            s = quintic(i / nA)
            add([px - a.arc_out * (1.0 - s), py(u_next), h_next],
                pz_next, u_next, h_next, "arc", a.dir[r + 1], a.dt_arc)
    return wps


def start_candidates(a, lo, hi, p0, pz0, src_q, src_u, src_h, hh, u0):
    """起点候选: 源计划最近点 + 随机冷启动."""
    cands = []
    if src_q is not None:
        m = (np.abs(src_h - hh) < 5e-4) & (np.abs(src_u - u0) < 0.01)
        if m.any():
            cands.append(np.clip(src_q[np.where(m)[0][0]], lo, hi))
    rng = np.random.default_rng(a.seed)
    for _ in range(0 if a.only_src else a.first_seeds):
        sd = lo + (hi - lo) * rng.random(10)
        try:
            fs, _, _ = NS.full_pose_seed(sd, pz0, p0, lo, hi)
        except Exception:
            continue
        cands += [sd, fs]
    return cands


def cone_step(q, pz, p, lo, hi, a, iters=None, wr=None, cone=None):
    return NS._task_step_cone(
        q, pz, p, WORLD_AX, q, q, lo, hi,
        w_roll=a.w_roll if wr is None else wr, w_post=a.w_post,
        w_smooth=a.w_smooth, lam=a.lam, max_step=a.max_step,
        iters=a.iters if iters is None else iters,
        pos_tol=a.pos_tol, ax_tol=np.deg2rad(a.ax_tol_deg),
        roll_ax=TOOL_LAT, roll_tgt=np.array([0.0, 0.0, -1.0]),
        ax_cone_deg=(a.cone_deg if cone is None else cone),
        w_axis=a.w_axis,
        roll_deadband_deg=a.roll_deadband_deg,
        w_elbow=a.w_elbow,
        elbow_ref=(None if a.elbow_ref is None else np.array(a.elbow_ref)),
        elbow_tol=np.deg2rad(a.elbow_tol_deg), elbow_wmax=a.elbow_wmax)


def follow(q0, wps, lo, hi, a):
    q = q0.copy()
    out = []
    for w in wps:
        _cone = a.cone_deg if w["kind"] in ("stroke", "turn") else 180.0
        q, pos, axv, er, info = cone_step(q, w["pz"], w["p"], lo, hi, a,
                                          cone=_cone)
        pn, an, pw, R, axv2, _, _ = NS.fk_nozzle_jac(q[None], np.array([w["pz"]]))
        off = R[0] @ TOOL_OFF
        body = R[0] @ TOOL_LAT
        out.append(dict(q=q.copy(), pos=pos, pn=pn[0], an=an[0], pw=pw[0],
                        off=off, body=body, dq=float(np.abs(q - q0).max())
                        if not out else float(np.abs(q - out[-1]["q"]).max())))
        q0 = q
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=os.path.join(
        BASE, "station/t3_plans/plan_FU_6row70x70_real"),
        help="起点种子的来源计划(只用其 q 作热启动, 不影响几何)")
    ap.add_argument("--h", type=float, nargs="+", required=True)
    ap.add_argument("--dir", type=int, nargs="+", required=True)
    ap.add_argument("--pz-per-row", type=float, nargs="+", required=True)
    ap.add_argument("--u-lo", type=float, default=0.0)
    ap.add_argument("--u-hi", type=float, default=0.70)
    ap.add_argument("--x-wall", type=float, default=0.70)
    ap.add_argument("--d-wrist", type=float, default=0.35)
    ap.add_argument("--base-x", type=float, default=-0.05)
    ap.add_argument("--base-y", type=float, default=0.535)
    ap.add_argument("--spacing", type=float, default=0.005)
    ap.add_argument("--speed", type=float, default=0.03)
    ap.add_argument("--arc-speed", type=float, default=0.06)
    ap.add_argument("--arc-out", type=float, default=0.03)
    ap.add_argument("--serpentine", action="store_true",
                    help="换行贴墙竖直转(之字形); 默认退墙 arc_out")
    ap.add_argument("--retreat-s", type=float, default=0.4)
    ap.add_argument("--dt-arc", type=float, default=0.1)
    ap.add_argument("--waist-yaw-deg", type=float, default=60.0)
    ap.add_argument("--waist-rp-deg", type=float, default=10.0,
                    help="腰 roll/pitch 统一限幅(向后兼容)")
    ap.add_argument("--waist-roll-deg", type=float, default=None,
                    help="腰 roll 限幅(优先于 --waist-rp-deg)")
    ap.add_argument("--waist-pitch-deg", type=float, default=None,
                    help="腰 pitch 限幅(优先于 --waist-rp-deg)")
    ap.add_argument("--safe-margin", type=float, default=0.10)
    ap.add_argument("--cone-deg", type=float, default=28.0)
    ap.add_argument("--q9-lo-deg", type=float, default=-10.0)
    ap.add_argument("--q9-hi-deg", type=float, default=10.0)
    ap.add_argument("--ax-tol-deg", type=float, default=0.3)
    ap.add_argument("--w-roll", type=float, default=0.0)
    ap.add_argument("--roll-deadband-deg", type=float, default=0.0,
                    help="枪身朝向死区: 偏差小于该角不施加滚转拉力")
    ap.add_argument("--w-post", type=float, default=0.02)
    ap.add_argument("--w-smooth", type=float, default=0.05)
    ap.add_argument("--w-axis", type=float, default=1.0)
    ap.add_argument("--w-elbow", type=float, default=0.0,
                    help="肘部朝向软任务权重(低肘: --elbow-ref 0 -0.3 -1)")
    ap.add_argument("--elbow-ref", type=float, nargs=3, default=None,
                    help="肩-肘偏移的参考方向(世界系); 低肘用 0 -0.3 -1")
    ap.add_argument("--elbow-tol-deg", type=float, default=20.0)
    ap.add_argument("--elbow-wmax", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.02)
    ap.add_argument("--max-step", type=float, default=0.06)
    ap.add_argument("--iters", type=int, default=90)
    ap.add_argument("--pos-tol", type=float, default=0.3e-3)
    ap.add_argument("--first-seeds", type=int, default=40)
    ap.add_argument("--only-src", action="store_true",
                    help="只用源计划起点 q 作候选(不试随机种子, 快且确定)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--v-arm-max", type=float, default=0.60,
                    help="非喷线段臂关节速度上限(rad/s), 自动拉伸时间")
    ap.add_argument("--v-waist-max", type=float, default=0.35,
                    help="非喷线段腰关节速度上限(rad/s)")
    ap.add_argument("--approach-s", type=float, default=20.0,
                    help="开头从 M 关节空间过渡到首行起点的时长(s); 0=不加")
    ap.add_argument("--return-s", type=float, default=20.0,
                    help="末尾关节空间回位到 M 的时长(s); 0=不回位")
    ap.add_argument("--probing", type=int, default=40,
                    help="冷启动候选先跟这么多点做存活筛选")
    a = ap.parse_args()
    a.dt_row = a.spacing / a.speed

    safe = np.minimum(a.safe_margin, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    lo[0] = max(lo[0], -np.deg2rad(a.waist_yaw_deg))
    hi[0] = min(hi[0], np.deg2rad(a.waist_yaw_deg))
    _wr = a.waist_rp_deg if a.waist_roll_deg is None else a.waist_roll_deg
    _wp = a.waist_rp_deg if a.waist_pitch_deg is None else a.waist_pitch_deg
    lo[1] = max(lo[1], -np.deg2rad(_wr)); hi[1] = min(hi[1], np.deg2rad(_wr))
    lo[2] = max(lo[2], -np.deg2rad(_wp)); hi[2] = min(hi[2], np.deg2rad(_wp))
    lo[9] = max(lo[9], np.deg2rad(a.q9_lo_deg))
    hi[9] = min(hi[9], np.deg2rad(a.q9_hi_deg))

    src_q = src_u = src_h = None
    wps_all = build_path(a)
    # 源计划(热启动种子)
    src_dir = os.path.abspath(a.src)
    if os.path.exists(os.path.join(src_dir, "trajectory.npz")):
        d = np.load(os.path.join(src_dir, "trajectory.npz"), allow_pickle=True)
        src_q = d["q"].astype(float)
        src_u = d["wall_u"].astype(float)
        src_h = d["wall_h"].astype(float)
        ks = d["kind"].astype(str)
        m = np.isin(ks, ["stroke", "arc", "connector"])
        src_q, src_u, src_h = src_q[m], src_u[m], src_h[m]

    # 逐行求解
    rows = {}
    q_state = None
    n_row = len(a.h)
    row_wps = {}
    for r in range(n_row):
        m = [i for i, w in enumerate(wps_all) if w["kind"] == "stroke"
             and abs(w["h"] - a.h[r]) < 5e-4]
        row_wps[r] = m

    for r in range(n_row):
        idx = row_wps[r]
        w0 = wps_all[idx[0]]
        cands = start_candidates(a, lo, hi, w0["p"], w0["pz"], src_q, src_u,
                                 src_h, a.h[r], w0["u"])
        probe = [wps_all[i] for i in idx[:max(6, a.probing)]]
        scored = []
        for qc in cands[:16]:
            # 起点重解
            for _ in range(10):
                pn, an, *_ = NS.fk_nozzle_jac(qc[None], np.array([w0["pz"]]))
                if (np.linalg.norm(w0["p"] - pn[0]) < 0.5e-3
                        and np.degrees(np.arccos(np.clip(an[0] @ WORLD_AX, -1, 1)))
                        <= a.cone_deg):
                    break
                qc, _, _, _, _ = cone_step(qc, w0["pz"], w0["p"], lo, hi, a,
                                           iters=70)
            res = follow(qc, probe, lo, hi, a)
            scored.append((max(x["pos"] for x in res), qc))
        if not scored:
            raise SystemExit(f"[77] h={a.h[r]} 冷启动无候选")
        scored.sort(key=lambda t: t[0])
        q0, res = None, None
        best_alt = None
        for pmax, qc in scored[:5]:
            _res = follow(qc, [wps_all[i] for i in idx], lo, hi, a)
            _pmax = max(x["pos"] for x in _res)
            _amax = max(np.degrees(np.arccos(np.clip(x["an"] @ WORLD_AX, -1, 1)))
                        for x in _res)
            if best_alt is None or (_pmax, _amax) < best_alt[0]:
                best_alt = ((_pmax, _amax), qc, _res)
            if _pmax <= a.accept_pos_mm * 1e-3 and _amax <= a.cone_deg + 1.0:
                q0, res = qc, _res
                print(f"[77]   行{r} 采用候选(探针 {pmax*1000:.1f}mm, "
                      f"全程 {_pmax*1000:.2f}mm/轴{_amax:.1f}°)", flush=True)
                break
        if res is None and best_alt is not None:
            _, q0, res = best_alt
        if res is None:
            _, q0 = scored[0]
            res = follow(q0, [wps_all[i] for i in idx], lo, hi, a)
            print(f"[77]   行{r} !! 所有候选全程均超差, 用探针最优", flush=True)
        rows[r] = res
        pe = np.array([x["pos"] for x in res]) * 1000
        dq = np.array([x["dq"] for x in res])
        ang = np.array([np.degrees(np.arccos(np.clip(x["an"] @ WORLD_AX, -1, 1)))
                        for x in res])
        body = np.array([np.degrees(np.arccos(np.clip(x["body"] @ [0, 0, -1],
                                                     -1, 1))) for x in res])
        peg = sum(1 for x in res
                  if any(abs(x["q"][k] - lo[k]) < 1e-9
                         or abs(x["q"][k] - hi[k]) < 1e-9 for k in (1, 2)))
        print(f"[77] 行 {r} h={a.h[r]:.2f} dir={a.dir[r]:+d}: "
              f"pos max {pe.max():5.2f}mm (>3.5 {int((pe > 3.5).sum())}) "
              f"dq max {dq.max():.3f} 轴偏 max {ang.max():4.1f}°(θ≥{90 - ang.max():.1f}) "
              f"枪身偏下 {body.max():4.0f}° q9[{np.degrees(res[-1]['q'][9]):+.1f}] 腰顶 {peg}/{len(res)}", flush=True)
        q_state = res[-1]["q"]

        q_state = res[-1]["q"]

    def ik_to(q0, p, pz):
        q = q0.copy()
        err = None
        for _ in range(40):
            q, pos, axv, er, info = cone_step(q, pz, p, lo, hi, a, cone=180.0,
                                              iters=40)
            err = pos
            if pos < 0.5e-3:
                break
        return q, err

    def build_connector(r):
        """行间连接: 关节空间 min-jerk (退墙/进墙各 3cm 由 IK 解, 中间纯关节插值).

        这样连接段 dq 有严格上界(两端姿态的差 / 帧数), 不可能换支跳变.
        """
        i0, i1 = row_wps[r][-1], row_wps[r + 1][0]
        cw = [wps_all[i] for i in range(i0 + 1, i1)]
        wA, wB = wps_all[i0], wps_all[i1]
        qA, qB = rows[r][-1]["q"], rows[r + 1][0]["q"]
        p_ret = wA["p"] - np.array([a.arc_out, 0.0, 0.0])
        p_app = wB["p"] - np.array([a.arc_out, 0.0, 0.0])
        q_ret, e_ret = ik_to(qA, p_ret, wA["pz"])
        q_app, e_app = ik_to(qB, p_app, wB["pz"])
        n = len(cw)
        nA = max(3, int(round(a.retreat_s / a.dt_arc)))
        nB = max(1, n - 2 * nA)
        out = []
        prev = None
        for j, w in enumerate(cw):
            if j < nA:
                s = quintic((j + 1) / nA)
                q = (1 - s) * qA + s * q_ret
                pzv = wA["pz"]
            elif j < nA + nB:
                s = quintic((j - nA + 1) / nB)
                q = (1 - s) * q_ret + s * q_app
                pzv = wA["pz"] + (wB["pz"] - wA["pz"]) * s
            else:
                s = quintic((j - (nA + nB) + 1) / nA)
                q = (1 - s) * q_app + s * qB
                pzv = wB["pz"]
            q = np.clip(q, lo, hi)
            pn, an, pw, R, axv, _, _ = NS.fk_nozzle_jac(q[None], np.array([pzv]))
            dq = 0.0 if prev is None else float(np.abs(q - prev).max())
            out.append(dict(q=q, pos=0.0, pn=pn[0], an=an[0], pw=pw[0],
                            off=R[0] @ TOOL_OFF, body=R[0] @ TOOL_LAT, dq=dq))
            prev = q
        print(f"[77] 连接 {r}->{r+1}: 退墙/进墙 IK {e_ret*1000:.1f}/{e_app*1000:.1f}mm "
              f"{n} 帧 dq max {max(x['dq'] for x in out):.3f}", flush=True)
        return out

    conns = {r: build_connector(r) for r in range(n_row - 1)}

    # 合并(按 waypoint 顺序)
    order = list(range(len(wps_all)))
    idx_map = {}
    for r in range(n_row):
        for j, i in enumerate(row_wps[r]):
            idx_map[i] = rows[r][j]
        if r < n_row - 1:
            i0, i1 = row_wps[r][-1], row_wps[r + 1][0]
            for j, i in enumerate(range(i0 + 1, i1)):
                idx_map[i] = conns[r][j]

    q_full = np.array([idx_map[i]["q"] for i in order])
    pn_full = np.array([idx_map[i]["pn"] for i in order])
    pw_full = np.array([idx_map[i]["pw"] for i in order])
    an_full = np.array([idx_map[i]["an"] for i in order])
    pe_full = np.array([idx_map[i]["pos"] for i in order])
    off_full = np.array([idx_map[i]["off"] for i in order])
    body_full = np.array([idx_map[i]["body"] for i in order])
    t_full = np.array([wps_all[i]["t"] for i in order])
    pz_full = np.array([wps_all[i]["pz"] for i in order])
    kind_full = np.array([wps_all[i]["kind"] for i in order])
    u_full = np.array([wps_all[i]["u"] for i in order])
    h_full = np.array([wps_all[i]["h"] for i in order])
    wall_xyz = np.stack([np.full(len(order), a.x_wall), u_full, h_full], 1)

    # --- 开头过渡段: 实测位 M -> 首行起点 (关节空间 min-jerk) ---
    if a.approach_s > 0:
        M10 = np.array([0.0, 0.0, 0.0,
                        0.1425692, -0.1548118, -0.0070084, -0.3807841,
                        0.0017313, -0.0138046, 0.006065])
        n = max(2, int(round(a.approach_s / a.dt_arc)))
        qF, pzF = q_full[0], pz_full[0]
        sq, spz, st, spn, san, soff, sbody = [], [], [], [], [], [], []
        for i in range(1, n + 1):
            s = quintic(i / n)
            q = (1 - s) * M10 + s * qF
            pzv = (1 - s) * 0.99 + s * pzF
            pn, an, pw, R, axv, _, _ = NS.fk_nozzle_jac(q[None], np.array([pzv]))
            sq.append(q); spz.append(pzv); st.append(a.approach_s * i / n)
            spn.append(pn[0]); san.append(an[0]); soff.append(R[0] @ TOOL_OFF)
            sbody.append(R[0] @ TOOL_LAT)
        t_full = t_full + a.approach_s
        q_full = np.vstack([np.array(sq), q_full])
        pz_full = np.concatenate([np.array(spz), pz_full])
        t_full = np.concatenate([np.array(st), t_full])
        pn_full = np.vstack([np.array(spn), pn_full])
        an_full = np.vstack([np.array(san), an_full])
        pw_full = np.vstack([np.array(spn), pw_full])
        off_full = np.vstack([np.array(soff), off_full])
        body_full = np.vstack([np.array(sbody), body_full])
        pe_full = np.concatenate([np.zeros(n), pe_full])
        kind_full = np.concatenate([np.array(["approach"] * n), kind_full])
        u_full = np.concatenate([np.full(n, u_full[0]), u_full])
        h_full = np.concatenate([np.full(n, h_full[0]), h_full])
        wall_xyz = np.stack([np.full(len(q_full), a.x_wall), u_full, h_full], 1)
        print(f"[77] 起始段 {n} 点 {a.approach_s:.1f}s M -> 首行起点", flush=True)

    # --- 末尾回位段: 关节空间 min-jerk 到实测位 M(臂7) + 腰0 + 站高0.99 ---
    if a.return_s > 0:
        M10 = np.array([0.0, 0.0, 0.0,
                        0.1425692, -0.1548118, -0.0070084, -0.3807841,
                        0.0017313, -0.0138046, 0.006065])
        n = max(2, int(round(a.return_s / a.dt_arc)))
        qL, pzL, tL = q_full[-1], pz_full[-1], t_full[-1]
        rq, rpz, rt, rpn, ran, roff, rbody = [], [], [], [], [], [], []
        for i in range(1, n + 1):
            s = quintic(i / n)
            q = (1 - s) * qL + s * M10
            pzv = (1 - s) * pzL + s * 0.99
            pn, an, pw, R, axv, _, _ = NS.fk_nozzle_jac(q[None], np.array([pzv]))
            rq.append(q); rpz.append(pzv); rt.append(tL + a.return_s * i / n)
            rpn.append(pn[0]); ran.append(an[0]); roff.append(R[0] @ TOOL_OFF)
            rbody.append(R[0] @ TOOL_LAT)
        rq = np.array(rq); rpz = np.array(rpz); rt = np.array(rt)
        rpn = np.array(rpn); ran = np.array(ran); roff = np.array(roff)
        rbody = np.array(rbody)
        q_full = np.vstack([q_full, rq]); pz_full = np.concatenate([pz_full, rpz])
        t_full = np.concatenate([t_full, rt])
        pn_full = np.vstack([pn_full, rpn]); an_full = np.vstack([an_full, ran])
        pw_full = np.vstack([pw_full, rpn]); off_full = np.vstack([off_full, roff])
        body_full = np.vstack([body_full, rbody])
        pe_full = np.concatenate([pe_full, np.zeros(n)])
        kind_full = np.concatenate([kind_full, np.array(["return"] * n)])
        u_full = np.concatenate([u_full, np.full(n, u_full[-1])])
        h_full = np.concatenate([h_full, np.full(n, h_full[-1])])
        wall_xyz = np.stack([np.full(len(q_full), a.x_wall), u_full, h_full], 1)
        print(f"[77] 回位段 {n} 点 {a.return_s:.1f}s -> M(臂7)+腰0+站高0.99", flush=True)

    # --- 非喷线段按关节速度上限拉伸时间(喷线段 dt 不变) ---
    n = len(q_full)
    dts = np.empty(n)
    dts[0] = a.dt_arc
    for i in range(1, n):
        if kind_full[i] in ("stroke", "turn"):
            dts[i] = a.dt_row
            continue
        dq_l = np.abs(q_full[i] - q_full[i - 1])
        v_lim = np.array([a.v_waist_max] * 3 + [a.v_arm_max] * 7)
        dti = float(np.max(dq_l / v_lim))
        dpi = abs(pz_full[i] - pz_full[i - 1]) / 0.30
        dts[i] = max(a.dt_arc, dti, dpi)
    t_full = np.cumsum(dts)

    # 验收
    m_stroke = kind_full == "stroke"
    theta = 90.0 - np.degrees(np.arccos(np.clip(
        (an_full @ np.array([1.0, 0.0, 0.0])), -1, 1)))
    dq_all = np.abs(np.diff(q_full, axis=0)).max(1) if len(q_full) > 1 else np.zeros(1)
    ok = pe_full <= a.accept_pos_mm * 1e-3
    gunz = off_full[:, 2]
    n_fail = int((~ok & m_stroke).sum())
    print(f"[77] 合计 {len(q_full)} 点 {t_full[-1]:.2f}s | 喷线点 {int(m_stroke.sum())} "
          f"失败 {n_fail} | pos max {pe_full.max() * 1000:.2f}mm | "
          f"θ {theta[m_stroke].min():.1f}~{theta[m_stroke].max():.1f}° "
          f"(mean {theta[m_stroke].mean():.1f}) | dq max {dq_all.max():.3f} | "
          f"枪口低于腕 z {gunz.min() * 1000:+.1f}~{gunz.max() * 1000:+.1f}mm | "
          f"站高 {pz_full.min():.2f}~{pz_full.max():.2f}", flush=True)

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "trajectory.npz"),
             wall_u=u_full, wall_h=h_full, wall_xyz=wall_xyz,
             kind=kind_full, cls=np.where(ok, "green", "red"),
             zone=np.where(m_stroke, "stand", "home"),
             rob_xyz=pn_full, nozzle_xyz=pn_full, wrist_xyz=pw_full,
             nozzle_axis=an_full,
             hand_down_vec=body_full, q=q_full, pelvis=pz_full,
             pos_err=pe_full, axis_err=np.zeros(len(order)),
             hand_down_err=np.zeros(len(order)), ik_ok=ok,
             gun_ok=np.ones(len(order), bool), gun_off_yz=off_full[:, 1:3],
             spray_angle=theta, pitch_deg=np.zeros(len(order)),
             yaw_deg=np.zeros(len(order)),
             dir=np.array([wps_all[i]["dirn"] for i in order], int),
             t_wp=t_full)
    meta = {
        "method": "real_rows_differential_77",
        "tool": {"offset": TOOL_OFF.tolist(), "axis": TOOL_AX.tolist(),
                 "lat": TOOL_LAT.tolist(),
                 "note": "真实 airbrush; 枪轴=手方向(腕系+x)"},
        "rows": a.h, "dir": a.dir, "pz_per_row": a.pz_per_row,
        "u_lo": a.u_lo, "u_hi": a.u_hi, "width_m": a.u_hi - a.u_lo,
        "spacing_m": a.spacing, "speed": a.speed, "arc_speed": a.arc_speed,
        "arc_out": a.arc_out, "x_wall": a.x_wall, "d_wrist": a.d_wrist,
        "base_x": a.base_x, "base_y": a.base_y,
        "waist_yaw_deg": a.waist_yaw_deg, "waist_roll_deg": _wr,
        "waist_pitch_deg": _wp,
        "safe_margin_rad": a.safe_margin, "cone_deg": a.cone_deg,
        "w_roll": a.w_roll, "w_post": a.w_post, "w_smooth": a.w_smooth,
        "w_axis": a.w_axis, "roll_deadband_deg": a.roll_deadband_deg,
        "w_elbow": a.w_elbow, "elbow_ref": a.elbow_ref, "elbow_tol_deg": a.elbow_tol_deg,
        "q9_band_deg": [a.q9_lo_deg, a.q9_hi_deg],
        "n_points": len(q_full), "duration_s": float(t_full[-1]),
        "n_fail_stroke": n_fail,
        "pos_err_max_mm": float(pe_full.max() * 1000),
        "spray_angle_min": float(theta[m_stroke].min()),
        "spray_angle_max": float(theta[m_stroke].max()),
        "dq_max": float(dq_all.max()),
        "pelvis_min": float(pz_full.min()), "pelvis_max": float(pz_full.max()),
        "gun_muzzle_z_mm": [float(gunz.min() * 1000), float(gunz.max() * 1000)],
        "deployable": bool(abs(a.safe_margin - 0.10) < 1e-9),
    }
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[77] out", out, flush=True)
    if n_fail:
        print(f"[77] !! 有 {n_fail} 个喷线点超差 {a.accept_pos_mm}mm", flush=True)


if __name__ == "__main__":
    main()
