# -*- coding: utf-8 -*-
"""碰撞感知的喷涂顺序规划: 每点多分支, 用 MuJoCo 实测自接触选支.

背景: 同一喷嘴位姿存在多个 IK 分支, 其中一部分把手/腕送进胸腔
(实测 -39mm). 原求解器按"离上一点最近"选支, 会选中贴胸分支.
本脚本对每个点:
  1) 多分支候选(上一点 / full-pose / 源解 / 若干扰动种子);
  2) 用 MuJoCo 检查右臂 vs 躯干/头/左臂的真实穿透;
  3) 在"无穿透(<=2mm)"的候选里选离上一点最近的;
  4) 都没有干净解时选穿透最浅的(并记录).
输出与 24 相同的 trajectory.npz/meta, 可直接接 31/42/05.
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
NS.O_USE = np.array([0.0, -0.0750, -0.0722 - 0.044])  # gun90 V2: 轴线外移90°(原[-0.075,0,-0.1162])
NS.N_AX = np.array([0.0, 0.0, -1.0])
NS._BRANCH_MODE = "jump"

import mujoco  # noqa: E402

FIELDS = ["wall_u", "wall_h", "wall_xyz", "cls", "zone", "typ", "q",
          "pelvis", "pos_err", "axis_err", "ik_ok", "spray_angle",
          "pitch_deg", "yaw_deg", "dir"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mujoco", required=True)
    ap.add_argument("--d-wrist", type=float, default=0.40)
    ap.add_argument("--waist-rp-deg", type=float, default=25.0)
    ap.add_argument("--accept-pos-mm", type=float, default=3.5)
    ap.add_argument("--accept-ax-deg", type=float, default=3.0)
    ap.add_argument("--pen-tol-mm", type=float, default=2.0)
    ap.add_argument("--extra-seeds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fix-ey-deg", type=float, default=0.6,
                    help="固定肘偏航(rad)到舒适位; 负数=关闭")
    ap.add_argument("--min-margin", type=float, default=0.0,
                    help="臂关节(3..9)距限位最小裕量 rad; >0 时硬性拒绝顶限位候选, "
                         "从源头消除腕/肘限位振荡(默认0=不限)")
    a = ap.parse_args()
    src = os.path.abspath(a.src)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    d = dict(np.load(os.path.join(src, "trajectory.npz"), allow_pickle=True))
    meta = json.load(open(os.path.join(src, "trajectory_meta.json"),
                          encoding="utf8"))
    q_src = d["q"].astype(float)
    wall = d["wall_xyz"].astype(float)
    u = d["wall_u"].astype(float)
    n = len(q_src)
    pz = float(np.median(d["pelvis"].astype(float)))
    base = meta.get("stations", {}).get("base", {})
    bx = float(base.get("x", 0.0)); by = float(base.get("y", 0.0))
    wrp = np.deg2rad(a.waist_rp_deg)
    _safe = np.minimum(0.10, 0.35 * (NS._RAW_HI - NS._RAW_LO))
    _safe[1] = _safe[2] = 0.0
    lo = NS._RAW_LO + _safe; hi = NS._RAW_HI - _safe
    lo[1] = max(lo[1], -wrp); hi[1] = min(hi[1], wrp)
    lo[2] = max(lo[2], -wrp); hi[2] = min(hi[2], wrp)
    if a.fix_ey_deg is not None and a.fix_ey_deg >= 0.0:
        lo[7] = hi[7] = min(max(a.fix_ey_deg, float(lo[7])), float(hi[7]))
    a_t = np.array([1.0, 0.0, 0.0])
    accept_pos = a.accept_pos_mm * 1e-3
    accept_ax = np.deg2rad(a.accept_ax_deg)

    # MuJoCo 自接触检查
    m = mujoco.MjModel.from_xml_path(os.path.abspath(a.mujoco))
    dd = mujoco.MjData(m)
    m.geom_margin[:] = 0.0
    # 喷枪本体默认 contype=0, 这里打开, 让枪-躯干也参与自接触
    _gunb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_nozzle_link")
    for _g in range(m.ngeom):
        if int(m.geom_bodyid[_g]) == _gunb:
            m.geom_contype[_g] = 1; m.geom_conaffinity[_g] = 1

    def bname(g):
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                                 int(m.geom_bodyid[g]))

    def set_qpos(qq):
        x = np.zeros(m.nq)
        x[0:3] = [0.0, 0.0, pz]; x[3] = 1.0
        x[19:22] = qq[:3]; x[31:38] = qq[3:]
        x[24:31] = [0.10, 0.40, -0.05, -0.60, 0.0, 0.0, 0.0]
        dd.qpos[:] = x
        mujoco.mj_forward(m, dd)

    def penetration(qq):
        set_qpos(qq)
        worst = 0.0
        for c in range(dd.ncon):
            dist = float(dd.contact[c].dist)
            if dist >= 0:
                continue
            b1, b2 = bname(dd.contact[c].geom1), bname(dd.contact[c].geom2)
            if b1 == b2:
                continue
            arm = any(k in b1 + b2 for k in
                      ("shoulder_r", "elbow_r", "wrist_r", "nozzle"))
            body = any(k in b1 + b2 for k in
                       ("waist", "head", "robot_root", "_l_link"))
            if arm and body and dist < worst:
                worst = dist
        return worst

    rng = np.random.default_rng(a.seed)
    q = np.zeros((n, 10))
    pe = np.zeros(n); ae = np.zeros(n); pen = np.zeros(n)
    ok = np.zeros(n, bool)
    q_prev = q_src[0].copy()
    n_clean = 0
    n_bad = 0
    for i in range(n):
        p = np.array([wall[i, 0] - a.d_wrist - bx,
                      wall[i, 1] - by, wall[i, 2]])
        seeds = [q_prev, q_src[i]]
        try:
            qf, _, _ = NS.full_pose_seed(q_prev, pz, p, lo, hi)
            seeds.append(qf)
        except Exception:
            pass
        # 一半围绕上一点微扰(保连续), 一半全空间均匀随机(找舒适族)
        for _ in range(a.extra_seeds):
            qs = q_prev.copy()
            qs[3:] = np.clip(qs[3:] + rng.normal(0, 0.35, 7),
                             NS.JLO_S[3:], NS.JHI_S[3:])
            qs[0] = np.clip(qs[0] + rng.normal(0, 0.30), lo[0], hi[0])
            qs[1:3] = np.clip(qs[1:3] + rng.normal(0, 0.10, 2),
                              lo[1:3], hi[1:3])
            seeds.append(qs)
            seeds.append(lo + (hi - lo) * rng.random(10))
        if i == 0:
            # 首点专门搜舒适族: 40 个均匀种子
            for _ in range(40):
                seeds.append(lo + (hi - lo) * rng.random(10))
        cands = []
        for sd in seeds:
            try:
                qn, e1, e2, er, info, good = NS.solve_point(
                    p, a_t, [sd], pz, q_prev, q_prev, lo, hi,
                    first=(i == 0), branch_jump_w=5.0,
                    w_roll=0.0, w_post=0.0, w_smooth=0.0)
                qn, e1, e2, er, info = NS.refine_nullspace(
                    qn, pz, p, a_t, q_prev, q_prev, lo, hi,
                    w_roll=0.05, w_post=0.1, w_smooth=0.1,
                    w_elbow=0.3, elbow_ref=np.array([-0.2, -0.8, -0.3]),
                    elbow_delta=0.03, elbow_lref=0.40, elbow_wmax=1.0,
                    elbow_tol=np.deg2rad(30.0),
                    pos_guard=accept_pos, ax_guard=accept_ax,
                    w_wrist=0.6, wrist_ref=(0.0, 0.0), wrist_dead=0.45)
            except Exception:
                continue
            if e1 > accept_pos + 1e-9 or e2 > accept_ax + 1e-9:
                continue
            pn = penetration(qn)
            dq = float(np.abs(qn - q_prev).max())
            clean = pn >= -a.pen_tol_mm * 1e-3
            # 舒适度: 腕/肘/肩离限位越远越好(像人, 不顶限位)
            _mg = np.minimum(qn - lo, hi - qn)
            if a.min_margin > 0 and float(_mg[3:].min()) < a.min_margin:
                continue
            _comfort = (max(0.0, 0.15 - _mg[8]) + max(0.0, 0.15 - _mg[9])
                        + max(0.0, 0.10 - _mg[6]) + max(0.0, 0.10 - _mg[7])
                        + max(0.0, 0.06 - _mg[3]) + max(0.0, 0.06 - _mg[4])
                        + max(0.0, 0.06 - _mg[5]))
            if i == 0:
                # 首点: 先选舒适族(之后靠连续性跟踪), 不看与源解的距离
                cands.append((0 if clean else 1, round(_comfort, 4), pn, qn, e1, e2))
            else:
                # 其后: "连续性 + 舒适缺口"加权, 舒适只能小幅换连续
                cands.append((0 if clean else 1, round(dq + _comfort, 4),
                              pn, qn, e1, e2))
        if not cands:
            q[i] = q_prev; pe[i] = 9.9; ae[i] = 9.9; pen[i] = 9.9
            continue
        cands.sort(key=lambda c: (c[0], c[1], c[2]))
        _, _, pn, qn, e1, e2 = cands[0]
        q[i] = qn; pe[i] = e1; ae[i] = e2; pen[i] = pn
        ok[i] = (e1 <= accept_pos and e2 <= accept_ax)
        if pn >= -a.pen_tol_mm * 1e-3:
            n_clean += 1
        else:
            n_bad += 1
        q_prev = qn
        if (i + 1) % 50 == 0:
            print(f"[43] {i+1}/{n} err {e1*1000:.2f}mm pen {pn*1000:.1f}mm",
                  flush=True)

    pn_o, an_o, pw_o, R_o, _, _, _ = NS.fk_nozzle_jac(q, np.full(n, pz))
    target = np.column_stack([wall[:, 0] - a.d_wrist - bx,
                              wall[:, 1] - by, wall[:, 2]])
    pos = np.linalg.norm(pn_o - target, axis=1)
    ax = np.arccos(np.clip(np.sum(an_o * np.array([1.0, 0, 0]), axis=1), -1, 1))
    d["q"] = q
    d["nozzle_xyz"] = pn_o
    d["rob_xyz"] = pn_o
    d["wrist_xyz"] = pw_o
    d["nozzle_axis"] = an_o
    d["hand_down_vec"] = R_o @ NS.E_Y
    d["pos_err"] = pos
    d["axis_err"] = ax
    d["ik_ok"] = ok
    np.savez(os.path.join(out, "trajectory.npz"), **d)
    dq = np.abs(np.diff(q, axis=0))
    meta = dict(meta)
    meta.update({
        "method": "collision_aware_sequential",
        "collision_check": "mujoco self-contact, right arm vs torso/head/left arm",
        "pen_tol_mm": a.pen_tol_mm,
        "n_clean": int(n_clean), "n_penetrating": int(n_bad),
        "worst_pen_mm": float(pen.min() * 1000),
        "n_points": int(n),
        "ik_strict": int(ok.sum()), "ik_fail": int(n - ok.sum()),
        "nozzle_pos_err_mm": {"max": float(pos[ok].max() * 1000) if ok.any() else 0.0,
                              "mean": float(pos[ok].mean() * 1000) if ok.any() else 0.0},
        "nozzle_axis_err_deg": {"max": float(np.degrees(ax.max())),
                                "mean": float(np.degrees(ax.mean()))},
        "q_adj_max_rad": float(dq.max()),
        "q_jumps_gt06": int((dq.max(1) > 0.6).sum()),
        "duration_s": float(d["t_wp"][-1]) if "t_wp" in d else 0.0,
    })
    json.dump(meta, open(os.path.join(out, "trajectory_meta.json"), "w",
                         encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[43] 干净 {n_clean}, 有穿透 {n_bad}, 最深 {pen.min()*1000:.1f}mm; "
          f"误差 max {pos.max()*1000:.2f}mm; 最大步 {dq.max():.3f}")
    print("[43] out", out)


if __name__ == "__main__":
    main()
