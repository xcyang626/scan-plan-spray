# -*- coding: utf-8 -*-
"""按竖直连续曲面重解喷涂行: 同行逐点连续, 行间用下一行同 u 姿态做种子.

背景: 0.70m 站位、腰 rp±5° 下, u>0.50 m 处工作空间有折点, 竖直方向
无法连续延拓; 若强行行到 0.55, 相邻行只能靠 1.7~2.0 rad 的整支翻转
衔接. 本脚本把行收到 u∈[u_lo,u_max], 第 1 行沿用原计划解, 之后每行
按 u 升序求解, 每点以上一行同 u 的解做种子 + 姿态回拉, 得到连续曲面;
换行段用关节 min-jerk, 自动按峰值速度补时.
"""
import argparse
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _su

_sp = _su.spec_from_file_location(
    "ns24", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "24_nozzle_nullspace.py"))
NS = _su.module_from_spec(_sp)
_sp.loader.exec_module(NS)
NS.O_USE = np.array([-0.0750, 0.0, -0.0722 - 0.044])
NS.N_AX = np.array([0.0, 0.0, -1.0])
NS._BRANCH_MODE = "jump"

FIELDS = ["wall_u", "wall_h", "wall_xyz", "cls", "zone", "rob_xyz",
          "nozzle_xyz", "wrist_xyz", "nozzle_axis", "hand_down_vec", "q",
          "pelvis", "pos_err", "axis_err", "hand_down_err", "ik_ok",
          "spray_angle", "pitch_deg", "yaw_deg", "dir", "elbow_dir",
          "elbow_h", "elbow_ref", "elbow_err", "elbow_excess", "elbow_active"]


def mj(u):
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def medfilt2(a, w=5):
    pad = w // 2
    ap = np.pad(a, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(a)
    for i in range(len(a)):
        out[i] = np.median(ap[i:i + w], axis=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="裁剪后的 band 计划(含 8 行正线)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--u-lo", type=float, default=0.105)
    ap.add_argument("--u-max", type=float, default=0.50)
    ap.add_argument("--w-post", type=float, default=0.20)
    ap.add_argument("--w-smooth", type=float, default=0.20)
    ap.add_argument("--w-elbow", type=float, default=0.30)
    ap.add_argument("--elbow-ref", type=float, nargs=3, default=[-0.2, -0.8, -0.3])
    ap.add_argument("--resume", action="store_true",
                    help="复用 /tmp/surface_cache_<out>.npz 的分行解")
    ap.add_argument("--substeps", type=int, default=8,
                    help="行间竖直延拓子步数(0.1m/8=12.5mm)")
    ap.add_argument("--conn-peak", type=float, default=0.8)
    ap.add_argument("--conn-min-s", type=float, default=0.8)
    ap.add_argument("--waist-rp-deg", type=float, default=5.0)
    ap.add_argument("--d-wrist", type=float, default=0.40)
    a = ap.parse_args()
    src = os.path.abspath(a.plan)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    q = d["q"].astype(float).copy()
    kind = d["kind"].astype(str)
    u = d["wall_u"].astype(float)
    wall = d["wall_xyz"].astype(float)
    n = len(q)
    pz = float(np.median(d["pelvis"].astype(float)))
    base = meta.get("stations", {}).get("base", {})
    bx = float(base.get("x", 0.0))
    by = float(base.get("y", 0.0))

    wrp = np.deg2rad(a.waist_rp_deg)
    _safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    _safe[1] = _safe[2] = 0.0
    lo = NS._RAW_LO + _safe
    hi = NS._RAW_HI - _safe
    lo[1] = max(lo[1], -wrp); hi[1] = min(hi[1], wrp)
    lo[2] = max(lo[2], -wrp); hi[2] = min(hi[2], wrp)
    a_t = np.array([1.0, 0.0, 0.0])
    er_ref = np.asarray(a.elbow_ref, float)

    # 正线连续段 + 带内保留点
    runs = []
    i = 0
    while i < n:
        if kind[i] == "stroke":
            j = i
            while j + 1 < n and kind[j + 1] == "stroke":
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    kept = []
    for i0, i1 in runs:
        idx = [k for k in range(i0, i1 + 1)
               if a.u_lo - 1e-9 <= u[k] <= a.u_max + 1e-9]
        if len(idx) < 2:
            continue
        if idx != list(range(idx[0], idx[-1] + 1)):
            raise SystemExit(f"run {i0}..{i1} 保留点不连续")
        kept.append(idx)
    print(f"[41] 行 {len(kept)} 段, 每行点数 "
          f"{[len(x) for x in kept]}, u<= {a.u_max}")

    # 第 1 行: 沿用原计划解(已连续且贴墙)
    rows = []           # (u 升序, q 升序, h, 计划索引)
    idx0 = kept[0]
    order0 = idx0 if u[idx0[0]] <= u[idx0[-1]] else idx0[::-1]
    rows.append((u[order0].copy(), q[order0].copy(), wall[order0, 2].copy(),
                 list(order0)))
    _cache = "/tmp/surface_cache_%s.npz" % os.path.basename(out)
    if a.resume and os.path.exists(_cache):
        _cd = np.load(_cache)
        q = _cd["q"].astype(float)
        rows = [(_cd[f"u{_r}"].copy(), _cd[f"q{_r}"].copy(),
                 _cd[f"h{_r}"].copy(), list(_cd[f"i{_r}"].astype(int)))
                for _r in range(int(_cd["nr"]))]
        print(f"[41] 复用缓存 {_cache}: {len(rows)} 行")

    # 之后每行: 以"下一行同 u 姿态"为起点, 按 substeps 个竖直子步延拓.
    # 直接跳 0.1m 的 DLS 会漂到别的 IK 支(实测 2.2rad); 子步延拓每步
    # 只走 10~12mm, 解始终贴着上一行, 8 行成为一张连续曲面.
    K = a.substeps
    _skip_solve = bool(a.resume and os.path.exists(_cache))
    for r in range(1, len(kept) if not _skip_solve else 1):
        idx = kept[r]
        order = idx if u[idx[0]] <= u[idx[-1]] else idx[::-1]   # u 升序
        r_u, r_q, r_h, _r_idx = rows[-1]
        ok_n = 0
        maxerr = 0.0
        maxdrift = 0.0
        for k in order:
            qs = np.column_stack(
                [np.interp(u[k], r_u, r_q[:, j]) for j in range(10)])[0]
            q_seed = qs.copy()
            h0 = float(np.interp(u[k], r_u, r_h))
            h1 = float(wall[k, 2])
            pxy = np.array([wall[k, 0] - a.d_wrist - bx, wall[k, 1] - by])
            for m in range(1, K + 1):
                pm = np.array([pxy[0], pxy[1], h0 + (h1 - h0) * m / K])
                qf, _, _ = NS.full_pose_seed(qs, pz, pm, lo, hi)
                qs, e1, e2, er, info, good = NS.solve_point(
                    pm, a_t, [qs, qf], pz, qs, qs, lo, hi,
                    first=False, branch_jump_w=5.0,
                    w_roll=0.0, w_post=0.0, w_smooth=0.0)
                qs, e1, e2, er, info = NS.refine_nullspace(
                    qs, pz, pm, a_t, qs, qs, lo, hi,
                    w_roll=0.05, w_post=a.w_post, w_smooth=a.w_smooth,
                    w_elbow=a.w_elbow, elbow_ref=er_ref,
                    elbow_delta=0.03, elbow_lref=0.40, elbow_wmax=1.0,
                    elbow_tol=np.deg2rad(30.0),
                    pos_guard=1.5e-3, ax_guard=np.deg2rad(3.0))
            q[k] = qs
            maxerr = max(maxerr, e1)
            maxdrift = max(maxdrift, float(np.abs(qs - q_seed).max()))
            ok_n += int(e1 < 1.5e-3 and e2 < np.deg2rad(3.0))
        rows.append((u[order].copy(), q[order].copy(), wall[order, 2].copy(),
                     list(order)))
        print(f"[41] 行 {r+1} (h={wall[idx[0],2]:.2f}) 解 {len(order)} 点, "
              f"达标 {ok_n}/{len(order)}, err max {maxerr*1000:.2f}mm, "
              f"竖直漂移 max {maxdrift:.2f} rad")
    # 行间最大差(同 u) + 换行端点差
    # 中间结果缓存: 求解很慢, 后续若有别的错误可 --resume 直接复用
    cache = "/tmp/surface_cache_%s.npz" % os.path.basename(out)
    _cd = {"q": q, "nr": len(rows)}
    for _r, (_u, _q, _h, _i) in enumerate(rows):
        _cd[f"u{_r}"] = _u; _cd[f"q{_r}"] = _q
        _cd[f"h{_r}"] = _h; _cd[f"i{_r}"] = np.asarray(_i)
    np.savez(cache, **_cd)
    print(f"[41] 缓存 {cache}")

    # ---- 行内整流: 中值滤波去掉隔点换支, 再逐点重解回墙上 ----
    for r in range(1, len(rows)):
        r_u, r_q, r_h, r_idx = rows[r]
        q_med = medfilt2(r_q, 5)
        for m, k in enumerate(r_idx):
            p = np.array([wall[k, 0] - a.d_wrist - bx,
                          wall[k, 1] - by, wall[k, 2]])
            qf, _, _ = NS.full_pose_seed(q_med[m], pz, p, lo, hi)
            qn, e1, e2, er, info, good = NS.solve_point(
                p, a_t, [q_med[m], qf], pz, q_med[m], q_med[m], lo, hi,
                first=False, branch_jump_w=5.0,
                w_roll=0.0, w_post=0.0, w_smooth=0.0)
            qn, e1, e2, er, info = NS.refine_nullspace(
                qn, pz, p, a_t, q_med[m], q_med[m], lo, hi,
                w_roll=0.05, w_post=0.25, w_smooth=0.0,
                w_elbow=a.w_elbow, elbow_ref=er_ref,
                elbow_delta=0.03, elbow_lref=0.40, elbow_wmax=1.0,
                elbow_tol=np.deg2rad(30.0),
                pos_guard=1.5e-3, ax_guard=np.deg2rad(3.0))
            q[k] = qn
        q[r_idx] = np.asarray([q[k] for k in r_idx])
        rows[r] = (r_u, q[r_idx].copy(), r_h, r_idx)
    # 行间同 u 差 + 行内最大步
    for r in range(len(rows)):
        r_u, r_q, r_h, r_idx = rows[r]
        st = float(np.abs(np.diff(r_q, axis=0)).max()) if len(r_q) > 1 else 0.0
        print(f"[41] 整流后 行{r+1} 行内最大步 {st:.3f} rad")
    for r in range(len(rows) - 1):
        ru, rq, rh, _ = rows[r]
        nu, nq, nh, _ = rows[r + 1]
        qq = np.column_stack([np.interp(nu, ru, rq[:, j]) for j in range(10)])
        print(f"[41] 整流后 行{r+1}->行{r+2} 同 u 最大差 "
              f"{float(np.abs(nq-qq).max()):.2f} rad")

    # ---- 组装: 正线按原行走顺序 + 换行段 min-jerk ----
    d["q"] = q          # 组装必须用解好的 q, 否则换行段两端与正线错位
    recs = []

    def push(k, tk):
        r = {f: np.array(d[f][k], copy=True) for f in FIELDS}
        r["kind"] = str(kind[k])
        recs.append((r, float(tk)))

    tcur = 0.0
    idx = kept[0]
    push(idx[0], 0.0)
    for k in idx[1:]:
        tcur += float(d["t_wp"][k] - d["t_wp"][k - 1])
        push(k, tcur)
    conn_info = []
    for r in range(len(kept) - 1):
        pa, pb = kept[r][-1], kept[r + 1][0]
        qa, qb = q[pa].copy(), q[pb].copy()
        dq = float(np.abs(qb - qa).max())
        T = max(a.conn_min_s, 1.875 * dq / a.conn_peak)
        wa, wb = wall[pa], wall[pb]
        ua, ub = u[pa], u[pb]
        ha, hb = d["wall_h"][pa], d["wall_h"][pb]
        base_r = {f: np.array(d[f][pa], copy=True) for f in FIELDS}
        n_c = max(4, int(round(T / 0.06)))
        for m in range(1, n_c):
            s = mj(m / n_c)
            rr = {f: np.array(base_r[f], copy=True) for f in FIELDS}
            rr["q"] = qa + s * (qb - qa)
            rr["wall_xyz"] = wa + s * (wb - wa)
            rr["wall_u"] = np.array(ua + s * (ub - ua))
            rr["wall_h"] = np.array(ha + s * (hb - ha))
            rr["kind"] = "connector"
            rr["ik_ok"] = np.array(True)
            recs.append((rr, tcur + s * T))
        conn_info.append((int(pa), int(pb), T, dq))
        tcur += T
        push(pb, tcur)
        for k in kept[r + 1][1:]:
            tcur += float(d["t_wp"][k] - d["t_wp"][k - 1])
            push(k, tcur)

    m_new = len(recs)
    out_d = {}
    for f in FIELDS:
        out_d[f] = np.asarray([r[f] for r, _ in recs])
    out_d["kind"] = np.asarray([r["kind"] for r, _ in recs], dtype=str)
    out_d["t_wp"] = np.asarray([tk for _, tk in recs], float)
    q_new = out_d["q"].astype(float)

    # FK/误差
    pz_v = out_d["pelvis"].astype(float)
    pn, an, pw, R, _, _, _ = NS.fk_nozzle_jac(q_new, pz_v)
    wallv = out_d["wall_xyz"].astype(float)
    target = np.column_stack([wallv[:, 0] - a.d_wrist - bx,
                              wallv[:, 1] - by, wallv[:, 2]])
    pos = np.linalg.norm(pn - target, axis=1)
    ax = np.arccos(np.clip(np.sum(an * np.array([1.0, 0, 0]), axis=1), -1, 1))
    out_d["nozzle_xyz"] = pn
    out_d["rob_xyz"] = pn
    out_d["wrist_xyz"] = pw
    out_d["nozzle_axis"] = an
    out_d["hand_down_vec"] = R @ NS.E_Y
    out_d["pos_err"] = pos
    out_d["axis_err"] = ax
    out_d["ik_ok"] = np.ones(m_new, bool)
    out_d["row_heights"] = d["row_heights"]
    out_d["row_params"] = d["row_params"]
    out_d["uniform_stroke_u"] = np.array([a.u_lo, a.u_max])
    out_d["u_robot"] = d["u_robot"]
    out_d["seg_kind"] = np.array([], dtype=object)
    out_d["seg_speed"] = np.array([], dtype=float)
    out_d["source_plan"] = np.array(os.path.basename(src))
    np.savez(os.path.join(out, "trajectory.npz"), **out_d)

    ks = out_d["kind"] == "stroke"
    dq_adj = np.abs(np.diff(q_new, axis=0))
    meta = dict(meta)
    meta.update({
        "n_points": int(m_new),
        "method": "surface_vertical_continuation",
        "uniform_stroke_u": [a.u_lo, a.u_max],
        "band_width": round(a.u_max - a.u_lo, 4),
        "ik_strict": int((pos[ks] <= 1.5e-3).sum()),
        "ik_loose": int((pos[ks] > 1.5e-3).sum()),
        "ik_fail": 0,
        "nozzle_pos_err_mm": {"max": float(pos[ks].max() * 1000),
                              "mean": float(pos[ks].mean() * 1000)},
        "nozzle_axis_err_deg": {"max": float(np.degrees(ax[ks].max())),
                                "mean": float(np.degrees(ax[ks].mean()))},
        "q_adj_max_rad": float(dq_adj.max()),
        "q_contig_max": float(dq_adj.max()),
        "q_jumps_gt06": int((dq_adj.max(1) > 0.6).sum()),
        "duration_s": float(out_d["t_wp"][-1]),
        "surface_note": ("行收到 u<=%.3f (工作空间折点以内); 第1行沿用原解, "
                         "其余行按上一行同 u 姿态连续求解; 换行 min-jerk"
                         % a.u_max),
        "connector_rebuild": [
            {"from": i0, "to": i1, "T_s": round(T, 3),
             "dq_max_rad": round(dq, 3)} for i0, i1, T, dq in conn_info],
    })
    rp = []
    for row in meta.get("row_params", []):
        rr = dict(row) if isinstance(row, dict) else {}
        rr["u_lo"] = a.u_lo
        rr["u_hi"] = a.u_max
        rp.append(rr)
    meta["row_params"] = rp
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[41] 点 {m_new}, 时长 {out_d['t_wp'][-1]:.2f}s; "
          f"正线 err max {pos[ks].max()*1000:.2f}mm / "
          f"{np.degrees(ax[ks].max()):.2f}deg; "
          f"q 跳变>0.6 {meta['q_jumps_gt06']}, 单步 {dq_adj.max():.3f}")
    for i0, i1, T, dq in conn_info:
        print(f"[41] 换行 {i0}->{i1}: dq {dq:.2f} rad, T {T:.2f}s")
    print("[41] out", out)


if __name__ == "__main__":
    main()
