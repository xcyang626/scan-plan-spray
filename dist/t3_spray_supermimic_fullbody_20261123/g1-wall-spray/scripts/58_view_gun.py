# -*- coding: utf-8 -*-
"""喷枪安装位姿查看: 加载场景, 摆一个喷涂姿态, 渲染右腕特写+整机, 用于核对枪朝向.

用法:
  <mujoco_py> scripts/58_view_gun.py --scene <xml> --plan <plan_dir> --out <prefix>
  # 不给 --plan 则用零位; --q 10个数 可手动指定 [wy wr wp sp sr sy ep ey wpr wrr]
渲染: <prefix>_wrist_a/b/c.png (腕部特写三视角) + <prefix>_full.png (整机).
"""
import argparse
import os
import numpy as np
import mujoco


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--q", type=float, nargs=10, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1100)
    ap.add_argument("--height", type=int, default=900)
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(os.path.abspath(a.scene))
    m.vis.global_.offwidth = a.width
    m.vis.global_.offheight = a.height
    d = mujoco.MjData(m)
    # 站立: pelvis 抬到 0.99, 腿零位
    d.qpos[0:3] = [0.0, 0.0, 0.99]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q10 = None
    if a.q is not None:
        q10 = np.asarray(a.q, float)
    elif a.plan:
        tj = np.load(os.path.join(a.plan, "trajectory.npz"), allow_pickle=True)
        qq = tj["q"].astype(float); kind = tj["kind"].astype(str)
        idx = np.where(kind == "stroke")[0]
        q10 = qq[idx[len(idx) // 2]]      # 取喷涂段中点
    if q10 is not None:
        d.qpos[19:22] = q10[:3]           # waist yaw/roll/pitch
        d.qpos[31:38] = q10[3:]           # right arm 7
        d.qpos[24:31] = [0.10, 0.40, -0.05, -0.60, 0.0, 0.0, 0.0]  # left rest
    mujoco.mj_forward(m, d)
    wid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wrist_roll_r_link")
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "nozzle_site")
    wp = d.xpos[wid].copy()
    print("wrist world", np.round(wp, 4), "nozzle world", np.round(d.site_xpos[sid], 4))
    print("nozzle axis(world) =", np.round(d.site_xmat[sid].reshape(3, 3)[:, 2], 3),
          "(site +z; 喷雾轴=-z)")
    r = mujoco.Renderer(m, height=a.height, width=a.width)

    def shot(lookat, dist, az, el, path):
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(m, cam)
        cam.lookat[:] = lookat
        cam.distance = dist
        cam.azimuth, cam.elevation = az, el
        r.update_scene(d, camera=cam)
        img = r.render()
        from PIL import Image
        Image.fromarray(img).save(path)
        print("saved", path)

    # 腕部特写三视角: 前方/外侧/3/4
    shot(wp, 0.45, 180, -10, a.out + "_wrist_a.png")   # 从 +x 前方看
    shot(wp, 0.45, 270, -10, a.out + "_wrist_b.png")   # 从 -y 外侧看
    shot(wp, 0.45, 225, -18, a.out + "_wrist_c.png")   # 3/4
    # 整机
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(m, cam)
    cam.lookat[:] = [0.0, 0.0, 0.9]
    cam.distance = 2.6
    cam.azimuth, cam.elevation = 325, -8
    r.update_scene(d, camera=cam)
    from PIL import Image
    Image.fromarray(r.render()).save(a.out + "_full.png")
    print("saved", a.out + "_full.png")


if __name__ == "__main__":
    main()