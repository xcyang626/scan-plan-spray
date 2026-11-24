# -*- coding: utf-8 -*-
"""79 = 真实喷枪计划的 MuJoCo 交互回放(直接读 trajectory.npz 的 q, 不需要 05 导出的 qpos).

  python3 scripts/79_view_real_plan.py [--plan <plan_dir>] [--speed 3]

- 关节: 只驱动 腰3 + 右臂7, 其余(腿/头/左臂)保持 0;
- 站高: pelvis 按计划 pz 平移(站立 0.99 = 模型默认 1.01663); 蹲下时脚会入地, 仅示意;
- 画面: 墙面上规划点按 θ 着色; 枪口射线(橙)=枪轴, 白点=规划落点, 青点=实际枪口.
- 键: 空格 暂停/继续, [ ] 调速, R 回到起点.
"""
import argparse
import json
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(BASE, "models/tiangong3_airbrush_mjcf/tiangong3_airbrush_scene.xml")
PLAN = os.path.join(BASE, "station/t3_plans/plan_GE_6row70_upright")
TMP = os.path.join(os.path.dirname(os.path.abspath(SCENE)), "_view_real_plan_tmp.xml")
JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
          "shoulder_pitch_r_joint", "shoulder_roll_r_joint",
          "shoulder_yaw_r_joint", "elbow_pitch_r_joint", "elbow_yaw_r_joint",
          "wrist_pitch_r_joint", "wrist_roll_r_joint"]
MUZZLE_LOCAL = np.array([-0.075, 0.0, -0.0722])   # 枪网格系: 喷嘴在 -z 底部中央
AXIS_LOCAL = np.array([0.0, 0.0, -1.0])            # 枪轴 = 腕系 -z
STAND_Z = 1.01663          # 模型站立时 pelvis z (对应计划 pz=0.99)
COL = {60: (0.10, 0.75, 0.25, 1.0), 63: (0.10, 0.75, 0.25, 1.0),
       70: (1.00, 0.55, 0.10, 1.0), 80: (0.20, 0.55, 1.00, 1.0),
       90: (0.85, 0.85, 0.85, 1.0)}


def col_of(a):
    for k in sorted(COL):
        if a <= k + 1.5:
            return COL[k]
    return (1, 1, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=PLAN)
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--speed", type=float, default=2.0)
    a = ap.parse_args()
    plan = os.path.abspath(a.plan)
    tj = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    q = tj["q"].astype(float)
    t = tj["t_wp"].astype(float)
    pz = tj["pelvis"].astype(float)
    kind = tj["kind"].astype(str)
    wall = tj["wall_xyz"].astype(float)
    th = tj["spray_angle"].astype(float)
    n = len(q)
    wall_x = float(np.median(wall[:, 0]))
    u0, u1 = float(wall[:, 1].min()), float(wall[:, 1].max())
    h0, h1 = float(wall[:, 2].min()), float(wall[:, 2].max())
    yc, zc = 0.5 * (u0 + u1), 0.5 * (h0 + h1)
    hy, hz = 0.5 * (u1 - u0) + 0.10, 0.5 * (h1 - h0) + 0.12

    with open(a.scene, encoding="utf8") as f:
        xml = f.read()
    geoms = []
    # 墙
    geoms.append(f'    <geom name="view_wall" type="box" pos="{wall_x:.4f} {yc:.4f} {zc:.4f}" '
                 f'size="0.004 {hy:.4f} {hz:.4f}" rgba="0.20 0.42 0.88 0.18" '
                 f'contype="0" conaffinity="0"/>\n')
    for i in range(0, n, 2):
        if kind[i] not in ("stroke",):
            continue
        r, g, b, _ = col_of(th[i])
        geoms.append(f'    <geom type="sphere" pos="{wall[i,0]-0.005:.4f} {wall[i,1]:.4f} '
                     f'{wall[i,2]:.4f}" size="0.0032" '
                     f'rgba="{r*0.8:.3f} {g*0.8:.3f} {b*0.8:.3f} 0.75" '
                     f'contype="0" conaffinity="0"/>\n')
    NRAY = 14
    for _k in range(NRAY):
        _al = 0.95 - 0.045 * _k
        geoms.append(f'    <geom name="v_ray_{_k}" type="sphere" pos="0 0 -5" size="0.0034" '
                     f'rgba="1.0 0.42 0.05 {_al:.2f}" contype="0" conaffinity="0"/>\n')
    geoms.append('    <geom name="v_hit" type="sphere" pos="0 0 -5" size="0.010" '
                 'rgba="1.0 0.30 0.05 1" contype="0" conaffinity="0"/>\n')
    geoms.append('    <geom name="v_noz" type="sphere" pos="0 0 -5" size="0.007" '
                 'rgba="0.1 0.9 1.0 1" contype="0" conaffinity="0"/>\n')
    xml = xml.replace("</worldbody>", "".join(geoms) + "  </worldbody>")
    with open(TMP, "w", encoding="utf8") as f:
        f.write(xml)
    model = mujoco.MjModel.from_xml_path(TMP)
    data = mujoco.MjData(model)
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in JOINTS]
    adr = [int(model.jnt_qposadr[j]) for j in jids]
    gun = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "airbrush_link")
    gid = lambda nm: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)  # noqa: E731
    ray_ids = [gid(f"v_ray_{k}") for k in range(14)]
    hit_id, noz_id = gid("v_hit"), gid("v_noz")

    def apply(i):
        data.qpos[:] = 0.0
        for k, ad in enumerate(adr):
            data.qpos[ad] = q[i, k]
        model.body_pos[1][2] = pz[i]   # 计划 pz 即骨盆高度
        mujoco.mj_forward(model, data)
        pos = data.xpos[gun] + data.xmat[gun].reshape(3, 3) @ MUZZLE_LOCAL
        ax = data.xmat[gun].reshape(3, 3) @ AXIS_LOCAL
        return pos, ax

    st = {"i": 0, "paused": False, "speed": a.speed}

    def key_cb(kc):
        if kc == 32:
            st["paused"] = not st["paused"]
        elif kc == 91:
            st["speed"] = max(0.25, st["speed"] / 1.5)
        elif kc == 93:
            st["speed"] = min(16.0, st["speed"] * 1.5)
        elif kc in (82, 114):
            st["i"] = 0

    with mujoco.viewer.launch_passive(model, data, key_callback=key_cb,
                                      show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = [0.35, yc, max(1.05, zc)]
        v.cam.distance = 2.8
        v.cam.azimuth = 215.0
        v.cam.elevation = -6.0
        last = time.time()
        while v.is_running():
            now = time.time()
            dwt = min(now - last, 0.1)
            last = now
            if not st["paused"]:
                tt = t[st["i"]] + dwt * st["speed"]
                st["i"] = int(np.searchsorted(t, tt, side="right") - 1)
                if st["i"] >= n - 1:
                    st["i"] = 0          # 循环播放, 不停在末帧
            i = st["i"]
            if i != st.get("_last_logged", -1) and i % 25 == 0:
                st["_last_logged"] = i
                print(f"[79] frame {i}/{n-1} t={t[i]:.1f}s pz={pz[i]:.2f} kind={kind[i]}", flush=True)
            pos, ax = apply(i)
            # 喷束: 沿枪轴从枪口到墙面的小球串(世界 geom 的 quat 运行时无效, 故不用胶囊)
            if abs(ax[0]) > 1e-6:
                _s = (wall_x - pos[0]) / ax[0]
            else:
                _s = 0.0
            _s = min(max(_s, 0.05), 0.60)
            for _k in range(NRAY):
                _f = (_k + 0.5) / NRAY
                model.geom_pos[ray_ids[_k]] = pos + _f * _s * ax
            # 打到墙面 x=wall_x 的落点
            if abs(ax[0]) > 1e-6:
                s = (wall_x - pos[0]) / ax[0]
                if 0.0 < s < 3.0:
                    model.geom_pos[hit_id] = pos + s * ax
                else:
                    model.geom_pos[hit_id] = [0, 0, -5]
            model.geom_pos[noz_id] = pos
            # 胶囊长度/半径在模型里固定: 用 size 缩放不方便, 射线用 0.28m 视作足够
            mujoco.mj_forward(model, data)
            v.sync()
            time.sleep(0.01)
    try:
        os.remove(TMP)
    except OSError:
        pass


if __name__ == "__main__":
    main()
