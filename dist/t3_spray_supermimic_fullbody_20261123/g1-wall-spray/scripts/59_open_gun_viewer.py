# -*- coding: utf-8 -*-
"""交互式查看喷枪安装位姿(修改后模型). 打开 MuJoCo 窗口, 右侧关节滑条可摆姿态.

用法:
  <mujoco_py> scripts/59_open_gun_viewer.py --scene <xml> [--plan <plan_dir>]
默认零位(臂自然下垂, 最直观看"手下方->外侧"); 给 --plan 则摆喷涂姿态.
Ctrl+鼠标旋转 / 双击选物体 / 右侧 Joint 滑条改关节.
"""
import argparse
import os
import time
import numpy as np
import mujoco
import mujoco.viewer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--plan", default=None)
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(os.path.abspath(a.scene))
    d = mujoco.MjData(m)
    d.qpos[0:3] = [0.0, 0.0, 0.99]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    if a.plan:
        tj = np.load(os.path.join(a.plan, "trajectory.npz"), allow_pickle=True)
        qq = tj["q"].astype(float); kind = tj["kind"].astype(str)
        idx = np.where(kind == "stroke")[0]
        q10 = qq[idx[len(idx) // 2]]
        d.qpos[19:22] = q10[:3]
        d.qpos[31:38] = q10[3:]
        d.qpos[24:31] = [0.10, 0.40, -0.05, -0.60, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)
    wid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wrist_roll_r_link")
    wp = d.xpos[wid].copy()
    print("打开窗口查看喷枪; 右腕世界pos", np.round(wp, 3))
    print("Ctrl+鼠标旋转 / 双击选物体 / 右侧 Joint 滑条摆姿态")
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = wp
        v.cam.distance = 0.6
        v.cam.azimuth, v.cam.elevation = 225, -15
        while v.is_running():
            mujoco.mj_forward(m, d)
            v.sync()
            time.sleep(1.0 / 60.0)


if __name__ == "__main__":
    main()