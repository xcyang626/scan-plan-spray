#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""随机初始位姿下, 起步过渡能否平稳到达动作首帧.

播放器新增的起步过渡(play_stand_arm_json.py --start-approach-*):
  读实机当前姿态 q0 -> 5 次最小 jerk -> 动作首帧 q_tgt -> 再原样播放动作.
这里在 MuJoCo 里随机化左右臂(以及小幅腰姿)的初始 q, 复现同一段过渡, 检查:
  1. 关节不超限;
  2. 峰值速度/加速度(只报告, 由 min-jerk 时长决定);
  3. 右手不越过墙平面(x=0.70)、不钻地;
  4. 过渡过程中右臂不产生新的自碰撞/与左臂/躯干碰撞.

动作只控制右臂+腰; 左臂在过渡中保持随机初始位姿不动, 作为被动障碍.
"""
import argparse
import json
import math

import numpy as np
import mujoco

R_ARM = ["shoulder_pitch_r_joint", "shoulder_roll_r_joint",
         "shoulder_yaw_r_joint", "elbow_pitch_r_joint",
         "elbow_yaw_r_joint", "wrist_pitch_r_joint", "wrist_roll_r_joint"]
L_ARM = ["shoulder_pitch_l_joint", "shoulder_roll_l_joint",
         "shoulder_yaw_l_joint", "elbow_pitch_l_joint",
         "elbow_yaw_l_joint", "wrist_pitch_l_joint", "wrist_roll_l_joint"]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
R_BODIES = {"shoulder_pitch_r_link", "shoulder_roll_r_link",
            "shoulder_yaw_r_link", "elbow_pitch_r_link", "elbow_yaw_r_link",
            "wrist_pitch_r_link", "wrist_roll_r_link", "right_nozzle_link"}
WALL_X = 0.70
FLOOR_Z = 0.02


def min_jerk(u):
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def jid(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)


def contact_pairs(m, d):
    pairs = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = m.geom_bodyid[c.geom1]
        b2 = m.geom_bodyid[c.geom2]
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) or str(b1)
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or str(b2)
        pairs.add(frozenset((n1, n2)))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", required=True)
    ap.add_argument("--scene",
                    default="models/tiangong3_mjcf/tiangong3_scene.xml")
    ap.add_argument("--nominal-motion",
                    default="station/t3_plans/plan_20261103_hand_natural_refined/"
                            "deploy_tiangong3_20261103_natural_refined/"
                            "wall_spray_motion.npz")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--range", type=float, default=1.0,
                    help="左右臂初始 q 相对目标/零位的均匀范围(rad)")
    ap.add_argument("--full-range", action="store_true",
                    help="左右臂在各自关节限位内均匀采样(更极端的任意姿态)")
    ap.add_argument("--waist-range", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--q0", type=float, nargs=7, default=None,
                    help="只测这一个右臂初始姿态(7 个数), 不做随机")
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--min-s", type=float, default=3.0)
    ap.add_argument("--max-s", type=float, default=8.0)
    ap.add_argument("--peak", type=float, default=0.80)
    a = ap.parse_args()

    act = json.load(open(a.action, encoding="utf-8"))
    st = act["steps"][0]
    tgt_arm = np.array([float(x) for x in st["right_arm"]])
    tgt_stand = np.array([float(st["stand"][k])
                          for k in ("height", "roll", "pitch", "yaw")])
    tgt_waist = np.array([tgt_stand[3], tgt_stand[1], tgt_stand[2]])

    m = mujoco.MjModel.from_xml_path(a.scene)
    d = mujoco.MjData(m)
    qnom = np.load(a.nominal_motion)["qpos"][0].astype(float).copy()

    adr = {n: m.jnt_qposadr[jid(m, n)] for n in R_ARM + L_ARM + WAIST}
    lo = {n: float(m.jnt_range[jid(m, n)][0]) for n in R_ARM + L_ARM}
    hi = {n: float(m.jnt_range[jid(m, n)][1]) for n in R_ARM + L_ARM}
    wr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wrist_roll_r_link")

    def set_state(arm_r, arm_l, waist):
        d.qpos[:] = qnom
        for k, n in enumerate(R_ARM):
            d.qpos[adr[n]] = arm_r[k]
        for k, n in enumerate(L_ARM):
            d.qpos[adr[n]] = arm_l[k]
        for k, n in enumerate(WAIST):
            d.qpos[adr[n]] = waist[k]
        mujoco.mj_forward(m, d)

    def right_arm_contact(pairs, base):
        for p in pairs - base:
            names = list(p)
            if any(n in R_BODIES for n in names):
                return "+".join(sorted(names))
        return None

    rng = np.random.default_rng(a.seed)
    stats = {"ok": 0, "collision": 0, "wall": 0, "floor": 0,
             "initial_invalid": 0}
    examples = []
    peak_v_all = 0.0
    peak_a_all = 0.0
    T_all = []

    n_trials = 1 if a.q0 is not None else a.trials
    for trial in range(n_trials):
        if a.q0 is not None:
            q0 = np.asarray(a.q0, float)
            ql = np.zeros(7)
        elif a.full_range:
            q0 = rng.uniform([lo[n] for n in R_ARM], [hi[n] for n in R_ARM])
            ql = rng.uniform([lo[n] for n in L_ARM], [hi[n] for n in L_ARM])
        else:
            q0 = np.clip(tgt_arm + rng.uniform(-a.range, a.range, 7),
                         [lo[n] for n in R_ARM], [hi[n] for n in R_ARM])
            ql = np.clip(rng.uniform(-a.range, a.range, 7),
                         [lo[n] for n in L_ARM], [hi[n] for n in L_ARM])
        w0 = (tgt_waist.copy() if a.q0 is not None
              else tgt_waist + rng.uniform(-a.waist_range, a.waist_range, 3))

        # 目标位姿的接触集(动作首帧本身允许的接触)
        set_state(tgt_arm, ql, tgt_waist)
        base_tgt = contact_pairs(m, d)
        # 初始位姿的接触集
        set_state(q0, ql, w0)
        base_init = contact_pairs(m, d)
        # 初始就已经和躯干/腿挤在一起的姿态, 不是过渡造成的
        init_bad = right_arm_contact(base_init, base_tgt)
        if init_bad:
            stats["initial_invalid"] += 1
            continue
        # 两端都允许的接触; 过渡中不允许新增
        base = base_init | base_tgt

        dq = float(np.abs(q0 - tgt_arm).max())
        T = min(a.max_s, max(a.min_s, 1.875 * dq / max(a.peak, 1e-3)))
        n = max(2, int(round(T * a.rate)) + 1)
        peak_v = 1.875 * dq / T
        peak_a = 5.7735 * dq / (T * T)
        peak_v_all = max(peak_v_all, peak_v)
        peak_a_all = max(peak_a_all, peak_a)
        T_all.append(T)

        reason = None
        for i in range(n):
            s = min_jerk(i / (n - 1))
            arm = q0 + s * (tgt_arm - q0)
            waist = w0 + s * (tgt_waist - w0)
            set_state(arm, ql, waist)
            hit = right_arm_contact(contact_pairs(m, d), base)
            if hit:
                reason = ("collision", f"t={i / a.rate:.2f}s {hit}")
                break
            px = float(d.xpos[wr][0]); pz = float(d.xpos[wr][2])
            if px > WALL_X - 0.02:
                reason = ("wall", f"t={i / a.rate:.2f}s wrist_x={px:.3f}")
                break
            if pz < FLOOR_Z:
                reason = ("floor", f"t={i / a.rate:.2f}s wrist_z={pz:.3f}")
                break
        if reason is None:
            stats["ok"] += 1
        else:
            stats[reason[0]] += 1
            if len(examples) < 5:
                examples.append({"trial": trial, "reason": reason,
                                 "q0": [round(float(x), 4) for x in q0],
                                 "T": round(T, 2)})

    total = n_trials
    valid = total - stats["initial_invalid"]
    print(f"trials={total} full_range={a.full_range} range=±{a.range} "
          f"waist=±{a.waist_range} seed={a.seed}")
    print(f"  initial invalid {stats['initial_invalid']:4d} "
          f"(初始姿态已和躯干/腿接触, 不计入过渡)")
    print(f"  valid trials    {valid:4d}")
    if valid:
        print(f"  ok              {stats['ok']:4d}  "
              f"({100.0 * stats['ok'] / valid:.1f}% of valid)")
        for k in ("collision", "wall", "floor"):
            if stats[k]:
                print(f"  {k:<15} {stats[k]:4d}  "
                      f"({100.0 * stats[k] / valid:.1f}% of valid)")
    print(f"  T: min {min(T_all):.2f}s max {max(T_all):.2f}s; "
          f"peak v {peak_v_all:.3f} rad/s, peak a {peak_a_all:.3f} rad/s²")
    for e in examples:
        print(f"  example trial {e['trial']}: {e['reason'][0]} {e['reason'][1]} "
              f"T={e['T']}s q0={e['q0']}")


if __name__ == "__main__":
    main()
