# -*- coding: utf-8 -*-
"""在 MuJoCo 里全帧验证喷嘴实际落点 (不是只验证 IK 路点).

读取 <plan>/trajectory.npz + <plan>/ufo_motion/view/wall_spray_motion.npz,
用模型里的 nozzle_site 逐帧 FK, 沿 -site_z 打到墙 x=wall_x, 与规划墙面路径
在同一时间参数上比较; 同时统计喷嘴点相对腕心的实际偏移和手滚偏差.

用法:
  /home/yang/miniconda3/envs/mujoco/bin/python scripts/25_validate_nozzle_mujoco.py \
      --plan station/t3_plans/plan_20261029_nozzle_ns
输出:
  <plan>/nozzle_mujoco_validation.json + 终端摘要
"""
import argparse
import json
import os

import mujoco
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(BASE, "models/tiangong3_mjcf/tiangong3_scene.xml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--motion", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--hand", action="store_true",
                    help="手版: 用 wrist_roll_r_link 腕心作为跟踪点, 不用 nozzle_site")
    a = ap.parse_args()

    plan = os.path.abspath(a.plan)
    tj = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    wal = tj["wall_xyz"].astype(float)
    kind = (tj["kind"].astype(str) if "kind" in tj
            else np.array(["stroke"] * len(wal)))
    n_pts = len(wal)
    meta = json.load(open(os.path.join(plan, "trajectory_meta.json"), encoding="utf8"))
    base = meta.get("stations", {}).get("base", {"x": 0.0, "y": 0.0})
    bx, by = float(base.get("x", 0.0)), float(base.get("y", 0.0))
    d_wrist = float(meta.get("d_wrist", 0.40))
    motion = a.motion or os.path.join(plan, "ufo_motion", "view", "wall_spray_motion.npz")
    qpos = np.load(motion)["qpos"].astype(float)
    qpos[:, 0] += bx
    qpos[:, 1] += by

    m = mujoco.MjModel.from_xml_path(a.scene)
    d = mujoco.MjData(m)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "nozzle_site")
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wrist_roll_r_link")
    if a.hand:
        if bid < 0:
            raise SystemExit("模型里没有 wrist_roll_r_link")
    elif sid < 0:
        raise SystemExit("模型里没有 nozzle_site; 先按 2026-10-29 版 URDF/MJCF 建模")
    wall_x = float(np.median(wal[:, 0]))
    if "t_wp" in tj:
        t_wp = np.asarray(tj["t_wp"], float)
        if len(t_wp) != n_pts or np.any(np.diff(t_wp) <= 0):
            raise SystemExit("trajectory.npz 的 t_wp 长度/单调性不合法")
        t_src = "trajectory.npz:t_wp"
    else:
        dt0 = (len(qpos) / 30.0) / max(1, n_pts - 1)
        t_wp = np.arange(n_pts, dtype=float) * dt0
        t_src = "uniform"

    hit_err, noz_err, roll_err = [], [], []
    for k in range(len(qpos)):
        d.qpos[:] = qpos[k]
        mujoco.mj_forward(m, d)
        if a.hand:
            noz = d.xpos[bid].copy()
            R = d.xmat[bid].reshape(3, 3)
        else:
            noz = d.site_xpos[sid].copy()
            R = d.site_xmat[sid].reshape(3, 3)
        ax = -R[:, 2]
        # 与 22 可视化同口径: 沿实际喷雾轴打到墙
        pp = float(np.interp(k / 30.0, t_wp, np.arange(n_pts)))
        i0 = int(np.clip(np.floor(pp), 0, n_pts - 1))
        i1 = min(i0 + 1, n_pts - 1)
        # 起步/回位不是喷涂段, 不做墙面落点/手目标误差统计; 跨越
        # start->stroke 的一两帧也跳过, 避免把过渡帧算成 17mm 落点误差.
        if kind[i0] in ("start", "return", "approach") or kind[i1] in ("start", "return", "approach"):
            continue
        if ax[0] > 0.15:
            th = (wall_x - noz[0]) / ax[0]
            hit = noz + max(0.0, th) * ax
            f = float(np.clip(pp - i0, 0.0, 1.0))
            tgt = wal[i0] * (1.0 - f) + wal[i1] * f
            hit_err.append(float(np.linalg.norm(hit - tgt)))
            # 手/喷嘴目标都在墙前 d_wrist 处(0.40m 站位); 墙面点是喷雾落点.
            tgt_noz = tgt - np.array([d_wrist, 0.0, 0.0])
            noz_err.append(float(np.linalg.norm(noz - tgt_noz)))
        if not a.hand:
            roll_err.append(float(np.linalg.norm(R[:, 1] - np.array([0.0, 0.0, -1.0]))))

    hit_err = np.asarray(hit_err) * 1000.0
    noz_err = np.asarray(noz_err) * 1000.0
    roll_err = np.asarray(roll_err) if roll_err else np.zeros(1)
    res = {
        "plan": plan,
        "scene": os.path.abspath(a.scene),
        "frames_total": int(len(qpos)),
        "frames_used": int(len(hit_err)),
        "wall_hit_err_mm": {"max": float(hit_err.max()),
                            "mean": float(hit_err.mean()),
                            "p95": float(np.percentile(hit_err, 95))},
        ("hand_vs_target_mm" if a.hand else "nozzle_vs_target_mm"): {
            "max": float(noz_err.max()),
            "mean": float(noz_err.mean()),
            "p95": float(np.percentile(noz_err, 95))},
        "hand_down_err": (None if a.hand else
                          {"max": float(roll_err.max()),
                           "mean": float(roll_err.mean())}),
        "t_wp_source": t_src,
        "duration_s": float(t_wp[-1]),
        "note": ("wall_hit_err 含 05 的 30Hz 三次样条插值; IK 路点误差见 "
                 "trajectory_meta.json.nozzle_pos_err_mm"),
    }
    out = a.out or os.path.join(plan, "nozzle_mujoco_validation.json")
    json.dump(res, open(out, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"[25] 帧 {len(qpos)} (有效 {len(hit_err)})")
    print(f"[25] 墙面实际落点误差  max {hit_err.max():.3f} mm  "
          f"mean {hit_err.mean():.3f} mm  p95 {np.percentile(hit_err,95):.3f} mm")
    print(f"[25] {'手中心' if a.hand else '喷嘴点'} vs 目标  max {noz_err.max():.3f} mm  "
          f"mean {noz_err.mean():.3f} mm")
    if not a.hand:
        print(f"[25] 手滚偏差(0=正下方) max {roll_err.max():.3f} mean {roll_err.mean():.3f}")
    print(f"[25] 输出 {out}")


if __name__ == "__main__":
    main()
