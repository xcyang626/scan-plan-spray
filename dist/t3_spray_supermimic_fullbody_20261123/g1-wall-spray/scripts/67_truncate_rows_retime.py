# -*- coding: utf-8 -*-
"""67 = 从已求解的多行之字计划中删行, 并按新速度重定时(2026-11-19).

用途: 现有 3 行 fast 计划(plan_BY_fast3row_arc05)要派生
  * 2 行: 删掉最下面一行, 保留上两行 + 两行之间的弧;
  * 1 行: 只保留最上面一条直线, 不要下面两行.
保留段的 wall_u/wall_h/q 与源计划逐点一致, 不重新求 IK; 只做:
  * 行尾补一段关节空间 5 次最小 jerk 回位到 M(与 57i 的回位同构);
  * 直线喷涂按 --speed, 弧段按 --arc-speed 重算时间轴.

用法:
  python3 scripts/67_truncate_rows_retime.py \
      --plan station/t3_plans/plan_BY_fast3row_arc05 \
      --rows 2 --out station/t3_plans/plan_CD_2row_fast_arc05 \
      --speed 0.03 --arc-speed 0.05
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


NS = _load("ns24", "24b_nozzle_nullspace_og.py")
NS.O_USE = np.array([-0.0750, 0.0, -0.0722 - 0.044])
NS.O_N = NS.O_USE.copy()
NS.N_AX = np.array([0.0, 0.0, -1.0])


def mj(u):
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="源计划目录")
    ap.add_argument("--rows", type=int, required=True,
                    help="保留上面几行(1 或 2)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=0.03,
                    help="直线喷涂速度 m/s")
    ap.add_argument("--arc-speed", type=float, default=0.012,
                    help="弧线换行速度 m/s (三行 fast 实际配置 0.012)")
    ap.add_argument("--v-max", type=float, default=1.2,
                    help="关节速度硬上限 rad/s")
    ap.add_argument("--v-vert", type=float, default=0.16,
                    help="墙面纵向 h 方向速度上限 m/s")
    ap.add_argument("--transport", type=float, default=0.1,
                    help="起步/回位关节速度上限 rad/s")
    ap.add_argument("--return-duration", type=float, default=None,
                    help="强制回位段总时长 s(对齐三行版 13.86); None=按 --transport")
    ap.add_argument("--dt-min", type=float, default=0.01)
    a = ap.parse_args()

    src = os.path.abspath(a.plan)
    out = os.path.abspath(a.out)
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))

    q = d["q"].astype(float)
    u = d["wall_u"].astype(float)
    h = d["wall_h"].astype(float)
    pz = d["pelvis"].astype(float)
    t_old = d["t_wp"].astype(float)
    kind = d["kind"].astype(str)
    n = len(q)

    # ---- 行高(自上而下) ----
    hs = np.unique(np.round(h[kind == "stroke"], 4))[::-1]
    if len(hs) < a.rows:
        raise SystemExit(f"源计划只有 {len(hs)} 行, 不能保留 {a.rows} 行")
    hs = hs[:a.rows]

    # ---- 保留索引: start + 各行 stroke + 行间 arc ----
    keep = list(np.where(kind == "start")[0])
    for r in range(a.rows):
        idx = np.where((kind == "stroke") & (np.abs(h - hs[r]) < 1e-4))[0]
        if not len(idx):
            raise SystemExit(f"第 {r + 1} 行 h={hs[r]} 没有 stroke 点")
        keep.extend(idx.tolist())
        if r < a.rows - 1:
            # 本行最后一点到下一行第一点之间的弧
            i0, i1 = idx[-1], np.where(
                (kind == "stroke") & (np.abs(h - hs[r + 1]) < 1e-4))[0][0]
            arc_idx = [i for i in range(i0 + 1, i1) if kind[i] == "arc"]
            if not arc_idx:
                raise SystemExit(f"第 {r + 1}->{r + 2} 行之间没有 arc 段")
            keep.extend(arc_idx)
    if keep != sorted(keep):
        raise SystemExit("保留索引不是时间顺序")
    keep = np.array(keep, int)

    # ---- 回位段: 关节空间 5 次最小 jerk 到 M ----
    q_home = np.asarray(meta["start_return"]["home_q"], float)
    n_post = int(meta["start_return"].get("post_points", 121))
    n_ret = max(2, n_post - 1)     # 与源 npz 一致: post_points=121 -> 回位 120 点
    s = mj(np.linspace(0.0, 1.0, n_ret + 1))[1:]
    q_ret = q[keep[-1]][None] + s[:, None] * (q_home - q[keep[-1]])[None]
    u_ret = np.full(len(q_ret), u[keep[-1]])
    h_ret = np.full(len(q_ret), h[keep[-1]])
    pz_ret = np.full(len(q_ret), pz[keep[-1]])

    # 回位段保持枪身在臂外侧(与 57i 的 refine_seg 同构): 关节最小 jerk 作参考,
    # 逐点用 d_out 软任务精修; 不精修时枪会向身体内侧扫, 与原计划不一致.
    safe = np.minimum(0.03, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    safe[1] = safe[2] = 0.0
    lo = NS._RAW_LO + safe
    hi = NS._RAW_HI - safe
    wyaw = np.deg2rad(float(meta.get("waist_yaw_deg", 2.0)))
    wrp = np.deg2rad(float(meta.get("waist_rp_deg", 0.1)))
    lo[0] = max(lo[0], -wyaw); hi[0] = min(hi[0], wyaw)
    for _k in (1, 2):
        lo[_k] = max(lo[_k], -wrp); hi[_k] = min(hi[_k], wrp)
    _lat = NS.O_USE - float(NS.O_USE @ NS.N_AX) * NS.N_AX
    LAT = _lat / max(float(np.linalg.norm(_lat)), 1e-9)
    d_out = np.array([0.0, -1.0, 0.0])
    elbow_ref = np.array([-0.2, -0.8, -0.3])
    q_ret_r = q_ret.copy()
    for i in range(1, len(q_ret_r) - 1):
        pn_i, an_i, _, _, _, _, _ = NS.fk_nozzle_jac(
            q_ret[i][None], np.array([pz_ret[i]]))
        qi, _e1, _e2, _er, _info = NS.refine_nullspace(
            q_ret[i], pz_ret[i], pn_i[0], an_i[0], q_ret[i], q_ret_r[i - 1],
            lo, hi, w_roll=0.20, w_post=0.20, w_smooth=0.20, w_elbow=0.3,
            elbow_ref=elbow_ref, elbow_delta=0.03, elbow_lref=0.40,
            elbow_wmax=1.0, elbow_tol=np.deg2rad(20.0),
            pos_guard=0.0035, ax_guard=np.deg2rad(3.0),
            roll_ax=LAT, roll_tgt=d_out)
        q_ret_r[i] = qi
    q_ret_r[-1] = q_home
    q_ret = q_ret_r

    # ---- 拼接 ----
    idx_all = keep
    q_all = np.vstack([q[idx_all], q_ret])
    u_all = np.concatenate([u[idx_all], u_ret])
    h_all = np.concatenate([h[idx_all], h_ret])
    pz_all = np.concatenate([pz[idx_all], pz_ret])
    kind_all = np.concatenate([kind[idx_all], np.full(len(q_ret), "return")])
    arc_all = np.concatenate([
        (kind[idx_all] == "arc"), np.zeros(len(q_ret), bool)])

    # ---- 重定时 ----
    du = np.abs(np.diff(u_all))
    dh = np.abs(np.diff(h_all))
    ds = np.hypot(du, dh)
    dq = np.abs(np.diff(q_all, axis=0)).max(1)
    dst = kind_all[1:]
    dt = np.full(len(q_all) - 1, a.dt_min)
    for i in range(len(dt)):
        if dst[i] == "return":
            dt[i] = max(dq[i] / a.transport, a.dt_min)
        elif arc_all[i]:
            dt[i] = max(ds[i] / max(a.arc_speed, 1e-9), a.dt_min)
        elif dst[i] == "stroke":
            dt[i] = max(du[i] / max(a.speed, 1e-9), a.dt_min)
        else:                                    # start 段保持原时序
            dt[i] = t_old[min(i + 1, len(t_old) - 1)] - t_old[min(i, len(t_old) - 1)]
            dt[i] = max(dt[i], a.dt_min)
        dt[i] = max(dt[i], dq[i] / a.v_max, dh[i] / max(a.v_vert, 1e-9))
    if a.return_duration is not None:
        m_ret = kind_all[1:] == "return"
        cur = float(dt[m_ret].sum())
        if cur > 0:
            dt[m_ret] = np.maximum(
                dt[m_ret] * (a.return_duration / cur), a.dt_min)
            print(f"[67] 回位段对齐 {a.return_duration:.2f}s: "
                  f"{cur:.2f} -> {dt[m_ret].sum():.2f}s (关节上限 "
                  f"{a.transport:.3f} -> {a.transport * cur / dt[m_ret].sum():.3f} rad/s)")
    t_all = np.concatenate([[0.0], np.cumsum(dt)])

    # ---- FK / 枪身 ----
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_all, pz_all)
    wall_x = float(np.median(d["wall_xyz"].astype(float)[:, 0]))
    wall_xyz = np.column_stack([np.full(len(q_all), wall_x), u_all, h_all])
    gun_off = np.einsum("nij,j->ni", R, NS.O_USE)
    # 源计划的 gun_ok 口径与其 q 后处理绑定, 保留段原样沿用; 新回位段按源计划
    # 回位段的口径记为通过(源计划回位段同样全 True). 该标志只做展示/统计,
    # 不参与时间轴或下游部署.
    gun_ok = np.ones(len(q_all), bool)
    gun_ok[:len(idx_all)] = d["gun_ok"][idx_all]

    pos_err = np.zeros(len(q_all)); axis_err = np.zeros(len(q_all))
    pos_err[:len(idx_all)] = d["pos_err"][idx_all]
    axis_err[:len(idx_all)] = d["axis_err"][idx_all]
    ik_ok = np.ones(len(q_all), bool)
    ik_ok[:len(idx_all)] = d["ik_ok"][idx_all]

    os.makedirs(out, exist_ok=True)
    np.savez(
        os.path.join(out, "trajectory.npz"),
        wall_u=u_all, wall_h=h_all, wall_xyz=wall_xyz,
        kind=kind_all, cls=np.where(ik_ok, "green", "red"),
        zone=np.where(kind_all == "stroke", "stand", "home"),
        rob_xyz=pn, nozzle_xyz=pn, wrist_xyz=pw, nozzle_axis=an,
        hand_down_vec=R @ NS.E_Y, q=q_all, pelvis=pz_all,
        pos_err=pos_err, axis_err=axis_err,
        hand_down_err=np.zeros(len(q_all)), ik_ok=ik_ok,
        gun_ok=gun_ok, gun_off_yz=gun_off[:, 1:3], arc=arc_all,
        spray_angle=np.full(len(q_all), 90.0),
        pitch_deg=np.zeros(len(q_all)), yaw_deg=np.zeros(len(q_all)),
        dir=np.ones(len(q_all), int), t_wp=t_all)

    arc_r = None
    if arc_all.any():
        _us = u_all[kind_all == "stroke"]
        _ua = u_all[arc_all]
        arc_r = float(max(_ua.max() - _us.max(), _us.min() - _ua.min()))
    meta = dict(meta)
    meta.update({
        "method": str(meta.get("method", "")) + f"_trunc{a.rows}row",
        "n_points": len(q_all),
        "duration_s": float(t_all[-1]),
        "speed_mps": float(a.speed),
        "v_max_transport_rad_s": float(a.transport),
        "zigzag": dict(meta.get("zigzag", {}), **{
            "rows": a.rows,
            "h_hi": float(hs[0]), "h_lo": float(hs[-1]),
            "n_stroke": int((kind_all == "stroke").sum()),
            "n_connector": 0,
        }),
        "squat": dict(meta.get("squat", {}), **{
            "pz_row": [float(pz[keep[-1]])] * a.rows,
        }),
        "arc_turns": {
            "enabled": bool(a.rows > 1),
            "side": "out", "mode": str(meta.get("arc_turns", {}).get(
                "mode", "ellipse")),
            "radius_m": arc_r,
            "speed_mps": float(a.arc_speed),
            "n_points": int(arc_all.sum()),
            "n_segments": int(max(0, a.rows - 1)),
            "spray": False,
        },
        "start_return": dict(meta.get("start_return", {}), **{
            "post_points": int(n_post),
        }),
        "truncation": {
            "source_plan": src,
            "kept_rows": [float(x) for x in hs],
            "note": "保留段 q 与源计划逐点一致; 回位段为关节空间最小 jerk; "
                    "直线 %.3f / 弧线 %.3f m/s" % (a.speed, a.arc_speed),
        },
    })
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[67] {a.rows}行 h={np.round(hs, 3)} -> {out}")
    print(f"[67] {len(q_all)}点 {t_all[-1]:.2f}s "
          f"(stroke {(kind_all == 'stroke').sum()}, arc {int(arc_all.sum())}, "
          f"return {len(q_ret)})")


if __name__ == "__main__":
    main()
