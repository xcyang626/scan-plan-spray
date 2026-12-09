# -*- coding: utf-8 -*-
"""天工3 喷涂在 MuJoCo 里的交互式同步回放(不渲染视频).

用法:
  python 22_view_tiangong_spray.py --plan <plan_dir> [--speed 3] [--no-labels]

plan_dir 需包含:
  trajectory.npz                    03 产物(含 wall_xyz / spray_angle / pitch_deg / yaw_deg)
  ufo_motion/view/wall_spray_motion.npz   05 导出的 qpos(38 维)

画面约定:
  - 墙面上的小点是规划喷涂点, 颜色=该点喷涂角(绿60/橙70/蓝80/灰90);
  - 亮色拖尾 = 机械臂已经走过的墙面段; 未走的点保持半透明;
  - 橙色射线 = 当前喷嘴沿枪轴打到墙面的实际落点; 白色圆点 = 规划落点;
  - 左上 HUD 显示当前点的喷涂角/俯仰/偏航/行高, 以及实际落点与规划落点误差;
  - Space 暂停, [ ] 调速, L 显示/隐藏逐点标签, R 回到起点.
"""
import argparse
import json
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(BASE, "models/tiangong3_mjcf/tiangong3_scene.xml")
TMP_XML = os.path.join(BASE, "models/tiangong3_mjcf/_view_spray_tmp.xml")

# 喷涂角配色(与规划图/CSV 同口径)
COL = {60: (0.10, 0.75, 0.25, 1.0), 70: (1.00, 0.55, 0.10, 1.0),
       80: (0.20, 0.55, 1.00, 1.0), 90: (0.85, 0.85, 0.85, 1.0)}


def _col(angle):
    return COL.get(int(round(float(angle))), (1, 1, 1, 1))


def _quat_z_to(d):
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, d)
    c = float(np.dot(z, d))
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]) if c > 0 else np.array([0.0, 1.0, 0.0, 0.0])
    q = np.array([1.0 + c, v[0], v[1], v[2]])
    return q / np.linalg.norm(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--motion", default="")
    ap.add_argument("--speed", type=float, default=3.0)
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--hand", action="store_true",
                    help="用手腕/手中心作为目标点(不挂喷枪), 不读 nozzle_site")
    a = ap.parse_args()

    # 临时场景必须写在与 --scene 同目录, 否则 meshdir="meshes/" 解析到别的目录
    global TMP_XML
    TMP_XML = os.path.join(os.path.dirname(os.path.abspath(a.scene)),
                           "_view_spray_tmp.xml")

    plan = os.path.abspath(a.plan)
    tj = np.load(os.path.join(plan, "trajectory.npz"), allow_pickle=True)
    wall = tj["wall_xyz"].astype(float)
    kind = tj["kind"]
    n_pts = len(wall)
    ang = (tj["spray_angle"].astype(float) if "spray_angle" in tj
           else np.full(n_pts, 90.0))
    pitch = (tj["pitch_deg"].astype(float) if "pitch_deg" in tj
             else np.full(n_pts, 0.0))
    yaw = (tj["yaw_deg"].astype(float) if "yaw_deg" in tj
           else np.zeros(n_pts))
    dirs = (tj["dir"].astype(int) if "dir" in tj else np.ones(n_pts, int))
    meta = json.load(open(os.path.join(plan, "trajectory_meta.json"), encoding="utf8"))
    base = meta.get("stations", {}).get("base", {"x": 0.0, "y": 0.0})
    wall_x = float(np.median(wall[:, 0]))
    u0, u1 = float(wall[:, 1].min()), float(wall[:, 1].max())
    h0, h1 = 0.0, float(wall[:, 2].max()) + 0.10

    motion = a.motion or os.path.join(plan, "ufo_motion", "view", "wall_spray_motion.npz")
    qpos = np.load(motion)["qpos"].astype(float)
    if "qpos" not in np.load(motion):
        raise SystemExit(f"动作文件缺 qpos: {motion}")
    qpos[:, 0] += float(base.get("x", 0.0))
    qpos[:, 1] += float(base.get("y", 0.0))
    # 05 以 30Hz 从计划时间轴插值; 24 的非均匀时间轴(横慢/竖快)优先,
    # 旧计划没有 t_wp 时由帧数反推均匀 dt.
    if "t_wp" in tj:
        t_wp = np.asarray(tj["t_wp"], float)
        if len(t_wp) != n_pts or np.any(np.diff(t_wp) <= 0):
            raise SystemExit("trajectory.npz 的 t_wp 长度/单调性不合法")
        dt = float(np.mean(np.diff(t_wp)))
    else:
        dt = (len(qpos) / 30.0) / max(1, n_pts - 1)
        t_wp = np.arange(n_pts, dtype=float) * dt
    timing = meta.get("timing_law") or {}

    # 墙面 y/z 范围
    yc = 0.5 * (u0 + u1 + 0.16)
    hy = 0.5 * (u1 - u0) + 0.08
    zc = 0.5 * (h0 + h1)
    hz = 0.5 * (h1 - h0)

    # ---- 临时场景: 墙 + 全量规划点 + 动态拖尾/射线/落点池 ----
    with open(a.scene, encoding="utf8") as f:
        xml = f.read()
    old_wall = ('    <geom name="spray_wall" type="box" pos="0.90 0 0.85" size="0.006 0.55 0.85"\n'
                '          rgba="0.22 0.48 0.92 0.30" contype="0" conaffinity="0"/>\n')
    new_wall = (f'    <geom name="spray_wall" type="box" pos="{wall_x:.4f} {yc:.4f} {zc:.4f}" '
                f'size="0.004 {hy:.4f} {hz:.4f}"\n'
                f'          rgba="0.18 0.42 0.88 0.20" contype="0" conaffinity="0"/>\n')
    if old_wall not in xml:
        raise SystemExit("场景里找不到原来的 spray_wall 定义, 检查 XML")
    xml = xml.replace(old_wall, new_wall)

    geoms = []
    for i, (x, y, z) in enumerate(wall):
        r, g, b, _ = _col(ang[i])
        r *= 0.75; g *= 0.75; b *= 0.75
        geoms.append(f'    <geom type="sphere" pos="{x - 0.004:.4f} {y:.4f} {z:.4f}" '
                     f'size="0.0038" rgba="{r:.3f} {g:.3f} {b:.3f} 0.55" '
                     f'contype="0" conaffinity="0"/>\n')
    TRAIL = 36
    for k in range(TRAIL):
        geoms.append(f'    <geom name="trail_{k}" type="sphere" pos="0 0 -5" size="0.006" '
                     f'rgba="1 1 1 0" contype="0" conaffinity="0"/>\n')
    geoms.append('    <geom name="spray_ray" type="capsule" pos="0 0 -5" size="0.0035 0.01" '
                 'rgba="1.0 0.45 0.05 0.95" contype="0" conaffinity="0"/>\n')
    geoms.append('    <geom name="hit_pt" type="sphere" pos="0 0 -5" size="0.012" '
                 'rgba="1.0 0.35 0.05 1" contype="0" conaffinity="0"/>\n')
    geoms.append('    <geom name="plan_pt" type="sphere" pos="0 0 -5" size="0.008" '
                 'rgba="1 1 1 0.95" contype="0" conaffinity="0"/>\n')
    geoms.append('    <geom name="nozzle_pt" type="sphere" pos="0 0 -5" size="0.008" '
                 'rgba="0.1 0.9 1.0 1" contype="0" conaffinity="0"/>\n')
    xml = xml.replace("</worldbody>", "".join(geoms) + "  </worldbody>")
    with open(TMP_XML, "w", encoding="utf8") as f:
        f.write(xml)
    try:
        model = mujoco.MjModel.from_xml_path(TMP_XML)
    finally:
        os.remove(TMP_XML)
    data = mujoco.MjData(model)

    # 手版: 隐藏固定在腕上的喷嘴, 画面里只留腕/手中心(青色点)和喷射线
    if a.hand:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_nozzle_link")
        if bid >= 0:
            adr = int(model.body_geomadr[bid])
            num = int(model.body_geomnum[bid])
            model.geom_rgba[adr:adr + num, 3] = 0.0

    def gid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

    trail_ids = [gid(f"trail_{k}") for k in range(TRAIL)]
    ray_id, hit_id, plan_id, noz_id = (gid("spray_ray"), gid("hit_pt"),
                                       gid("plan_pt"), gid("nozzle_pt"))
    # 喷嘴: 优先用 MJCF 里刚性固定的 right_nozzle_link / nozzle_site (10cm).
    # 旧模型/旧计划才回退到 wrist_roll + 世界偏移/腕系偏移.
    site_nozzle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "nozzle_site")
    body_wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist_roll_r_link")
    if a.hand:
        if body_wrist < 0:
            raise SystemExit("--hand 需要模型里有 wrist_roll_r_link")
    elif site_nozzle < 0 and body_wrist < 0:
        raise SystemExit("模型里既没有 nozzle_site 也没有 wrist_roll_r_link, 无法计算喷嘴落点")
    _noff = (meta.get("nozzle_offset_wrist_m")
             or meta.get("nozzle_offset_wrist")
             or [0.0, 0.10, 0.0])
    nozzle_off_wrist = np.asarray(_noff, float)
    _nz = meta.get("nozzle_offset_world")
    nozzle_off_world = np.asarray(_nz, float) if _nz is not None else None

    state = {"idx": 0, "paused": False, "speed": a.speed,
             "labels": not a.no_labels, "row_labels": True}

    def key_cb(keycode):
        if keycode == 32:
            state["paused"] = not state["paused"]
        elif keycode == 91:
            state["speed"] = max(0.25, state["speed"] / 1.5)
        elif keycode == 93:
            state["speed"] = min(16.0, state["speed"] * 1.5)
        elif keycode in (76, 108):                 # L
            state["labels"] = not state["labels"]
        elif keycode in (82, 114):                 # R
            state["idx"] = 0

    data.qpos[:] = qpos[0]
    mujoco.mj_forward(model, data)

    def add_label(scn, pos, text):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LABEL, np.array([0.01, 0.01, 0.01]),
                            np.asarray(pos, float), np.eye(3).flatten(),
                            np.array([1, 1, 1, 1], np.float32))
        g.label = text
        scn.ngeom += 1

    with mujoco.viewer.launch_passive(model, data, key_callback=key_cb,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = [0.40, yc, max(0.95, zc)]
        viewer.cam.distance = 3.1
        # 从机器人右前方看: 能同时看到右臂动作与墙面(法向 -x); 225° 在 -x/-y 象限
        viewer.cam.azimuth = 225.0
        viewer.cam.elevation = -8.0
        last = time.time()
        acc = 0.0
        n_draw = 0
        while viewer.is_running():
            now = time.time()
            dt_wall = min(now - last, 0.1)
            last = now
            if not state["paused"]:
                acc += dt_wall * 30.0 * state["speed"]
                if acc >= 1.0:
                    nstep = int(acc)
                    acc -= nstep
                    state["idx"] = (state["idx"] + nstep) % len(qpos)
                    data.qpos[:] = qpos[state["idx"]]
                    mujoco.mj_forward(model, data)

            idx = state["idx"]
            t = idx / 30.0
            pos_p = float(np.interp(t, t_wp, np.arange(n_pts)))
            i0 = int(np.clip(np.floor(pos_p), 0, n_pts - 1))
            i1 = min(i0 + 1, n_pts - 1)
            frac = float(np.clip(pos_p - i0, 0.0, 1.0))
            target = wall[i0] * (1 - frac) + wall[i1] * frac
            i_cur = int(np.clip(round(pos_p), 0, n_pts - 1))

            # 当前喷嘴/手中心 -> 墙面实际落点
            if a.hand:
                R = data.xmat[body_wrist].reshape(3, 3)
                nozzle = data.xpos[body_wrist].copy()
            elif site_nozzle >= 0:
                nozzle = data.site_xpos[site_nozzle].copy()
                R = data.site_xmat[site_nozzle].reshape(3, 3)
            else:
                R = data.xmat[body_wrist].reshape(3, 3)
                if nozzle_off_world is not None:
                    nozzle = data.xpos[body_wrist] + nozzle_off_world
                else:
                    nozzle = data.xpos[body_wrist] + R @ nozzle_off_wrist
            axis = -R[:, 2]
            if axis[0] > 0.15:
                th = (wall_x - nozzle[0]) / axis[0]
                hit = nozzle + max(0.0, th) * axis
            else:
                hit = target.copy()

            # 拖尾: 已走过的最近 TRAIL 个点
            j0 = max(0, i_cur - TRAIL + 1)
            n_trail = i_cur - j0 + 1
            for k in range(TRAIL):
                if k < n_trail:
                    i = j0 + k
                    model.geom_pos[trail_ids[k]] = wall[i] + np.array([-0.006, 0, 0])
                    c = _col(ang[i])
                    model.geom_size[trail_ids[k], 0] = 0.0105
                    model.geom_rgba[trail_ids[k]] = (c[0], c[1], c[2], 0.95)
                else:
                    model.geom_pos[trail_ids[k]] = [0, 0, -5]
                    model.geom_rgba[trail_ids[k]] = (0, 0, 0, 0)

            # 射线 + 落点/规划点 + 喷嘴; 起步/回位只显示手点, 不画喷雾射线
            is_spray = kind[i_cur] not in ("start", "return", "approach")
            seg = hit - nozzle
            L = float(np.linalg.norm(seg))
            if is_spray:
                if L > 1e-6:
                    model.geom_pos[ray_id] = 0.5 * (nozzle + hit)
                    model.geom_quat[ray_id] = _quat_z_to(seg / L)
                    model.geom_size[ray_id] = [0.0035, 0.5 * L, 0]
                    model.geom_rgba[ray_id] = (1.0, 0.45, 0.05, 0.9)
                model.geom_pos[hit_id] = hit
                model.geom_pos[plan_id] = target
                err_mm = float(np.linalg.norm(hit - target) * 1000.0)
            else:
                model.geom_pos[ray_id] = [0, 0, -5]
                model.geom_pos[hit_id] = [0, 0, -5]
                model.geom_pos[plan_id] = [0, 0, -5]
                model.geom_rgba[ray_id] = (1.0, 0.45, 0.05, 0.0)
                err_mm = 0.0
            model.geom_pos[noz_id] = nozzle

            # 墙面已喷线 + 手边角度标签: 已走过的点用亮色球连成线(每2点一个,
            # 半径11mm 覆盖20mm点距), 未来点保留模型里的淡色静态点. 这样
            # "手臂走到哪里, 墙面上的线也走到哪里".
            with viewer.lock():
                scn = viewer.user_scn
                scn.ngeom = 0
                for i in range(0, i_cur + 1, 2):
                    if scn.ngeom >= scn.maxgeom:
                        break
                    c = _col(ang[i])
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(
                        g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.011, 0.0, 0.0]),
                        wall[i] + np.array([-0.006, 0.0, 0.0]),
                        np.eye(3).flatten(),
                        np.array([c[0], c[1], c[2], 1.0], np.float32))
                    scn.ngeom += 1
                if state["labels"]:
                    # 墙面上只保留手边一个角度标签(用户 2026-10-26: 字太多看不清)
                    add_label(scn, nozzle + np.array([0.0, 0.0, 0.09]),
                              f"T={ang[i_cur]:.0f}deg")

            if n_draw % 6 == 0:
                hh = wall[i_cur, 2]
                row_theta = ang[i_cur]
                viewer.set_texts([
                    (None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                     f"T3 ANGLED SPRAY   t={t:5.1f}s/{len(qpos)/30:.1f}s   "
                     f"pt {i_cur+1}/{n_pts}",
                     f"h={hh:.2f}m  T={row_theta:.0f}deg  {'HAND ' if a.hand else ''}"
                     f"p={pitch[i_cur]:.1f}  y={yaw[i_cur]:+.1f}  "
                     f"{'DOWN' if dirs[i_cur] > 0 else 'UP'}  "
                     f"{'' if is_spray else kind[i_cur].upper()}"),
                    (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                     f"{state['speed']:.2f}x{' PAUSED' if state['paused'] else ''}",
                     f"err {err_mm:4.1f}mm"),
                    (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                     "colors: 60=green 70=orange 80=blue 90=gray   |   "
                     "Space=pause  [ ]=speed  L=hand label  R=restart",
                     (f"H {timing.get('v_horizontal_mps', 0):.3f} / "
                      f"V {timing.get('v_vertical_mps', 0):.3f} m/s, "
                      if timing else "")
                     + f"{n_pts} points, avg {dt:.2f}s/point"),
                ])
            n_draw += 1
            viewer.sync()
            time.sleep(max(0.0, 1.0 / 60.0 - (time.time() - now)))


if __name__ == "__main__":
    main()
