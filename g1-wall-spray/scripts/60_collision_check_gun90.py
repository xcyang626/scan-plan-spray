# -*- coding: utf-8 -*-
"""逐帧自接触穿透核验(gun90 场景) —— 子智能体 A 不蹲方案用.

参考 43_plan_collision_aware.py 的 set_qpos/penetration, 但不改 43:
  * pelvis 用 plan 的逐帧 pelvis 字段(不蹲=0.99);
  * right_nozzle_link 的 geom contype/conaffinity 置 1(默认 0);
  * 分类报告: 右臂(含枪) vs 躯干/头/左臂/腿 的最深穿透与帧号.

用法:
  ~/miniconda3/envs/mujoco/bin/python scripts/60_collision_check_gun90.py \
      --plan <plan_t> [--mujoco <scene.xml>] [--out report.json]
"""
import argparse
import json
import os

import mujoco
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARM_KW = ("shoulder_r", "elbow_r", "wrist_r", "nozzle")
TORSO_KW = ("waist", "head", "robot_root")
LEFT_KW = ("_l_link",)
LEG_KW = ("hip_", "knee_", "ankle_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--mujoco", default=os.path.join(
        BASE, "models/tiangong3_mjcf/tiangong3_airbrush_scene_gun90.xml"))
    ap.add_argument("--out", default="")
    ap.add_argument("--tol-mm", type=float, default=2.0,
                    help="穿透告警阈值 mm(默认 2)")
    a = ap.parse_args()
    plan = os.path.abspath(a.plan)
    d = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    q = d["q"].astype(float)
    pz = d["pelvis"].astype(float)
    kind = d["kind"].astype(str)
    n = len(q)

    m = mujoco.MjModel.from_xml_path(os.path.abspath(a.mujoco))
    dd = mujoco.MjData(m)
    m.geom_margin[:] = 0.0
    gunb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_nozzle_link")
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == gunb:
            m.geom_contype[g] = 1
            m.geom_conaffinity[g] = 1

    def bname(g):
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                                 int(m.geom_bodyid[g])) or f"geom{g}"

    rest_l = [0.10, 0.40, -0.05, -0.60, 0.0, 0.0, 0.0]
    worst = {"torso": 0.0, "left": 0.0, "leg": 0.0, "other": 0.0}
    worst_info = {k: None for k in worst}
    bad = []
    for i in range(n):
        x = np.zeros(m.nq)
        x[0:3] = [0.0, 0.0, float(pz[i])]
        x[3] = 1.0
        x[19:22] = q[i, :3]
        x[31:38] = q[i, 3:]
        x[24:31] = rest_l
        dd.qpos[:] = x
        mujoco.mj_forward(m, dd)
        for c in range(dd.ncon):
            dist = float(dd.contact[c].dist)
            if dist >= 0:
                continue
            b1, b2 = bname(dd.contact[c].geom1), bname(dd.contact[c].geom2)
            if b1 == b2:
                continue
            pair = b1 + "|" + b2
            arm = any(k in pair for k in ARM_KW)
            if not arm:
                continue
            if any(k in pair for k in TORSO_KW):
                cat = "torso"
            elif any(k in pair for k in LEFT_KW):
                cat = "left"
            elif any(k in pair for k in LEG_KW):
                cat = "leg"
            else:
                cat = "other"
            if dist < worst[cat]:
                worst[cat] = dist
                worst_info[cat] = {"frame": i, "kind": str(kind[i]),
                                   "pair": pair, "dist_mm": dist * 1000}
            if dist * 1000 < -a.tol_mm:
                bad.append({"frame": i, "kind": str(kind[i]), "pair": pair,
                            "dist_mm": dist * 1000})
    overall = min(worst.values())
    rep = {"plan": plan, "n_frames": n,
           "worst_penetration_mm": overall * 1000,
           "by_category_mm": {k: v * 1000 for k, v in worst.items()},
           "worst_detail": worst_info,
           "n_frames_over_tol": len(bad),
           "tol_mm": a.tol_mm, "bad_frames": bad[:50]}
    print(f"[60] {n} 帧 最大穿透 {overall*1000:.3f} mm")
    for k, v in worst.items():
        info = worst_info[k]
        s = (f" 帧{info['frame']}({info['kind']}) {info['pair']}"
             if info else "")
        print(f"[60]   vs {k:6s}: {v*1000:8.3f} mm{s}")
    print(f"[60] 超阈值({a.tol_mm}mm)帧数 {len(bad)}")
    if a.out:
        json.dump(rep, open(a.out, "w", encoding="utf8"),
                  ensure_ascii=False, indent=1)
        print("[60] out", os.path.abspath(a.out))


if __name__ == "__main__":
    main()