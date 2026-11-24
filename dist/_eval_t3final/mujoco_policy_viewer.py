#!/usr/bin/env python3
"""纯 MuJoCo(CPU) 闭环回放 t3_spray_final_policy_20261124。

不依赖 mjlab / mujoco-warp / 训练机的 .venv：只用 MuJoCo + torch（本机 conda
`unitree_rl_mjlab` 已有）。按 vendored 代码复刻训练环境的控制口径：
- 同一份 `tiangong3_training.xml`，timestep 0.005 / decimation 4（50 Hz），
  implicitfast、newton 100 迭代、pyramidal；
- 31 个原生 <position> 执行器：kp = armature*omega^2, kd = 4*armature*omega,
  omega = 2π*10，forcerange = ±effort；armature 写 dof_armature；
- 动作：target = default_q + action * (0.25*effort/kp)；
- proprio(99) = [projected_gravity(3), imu gyro(3), q-default(31), qd(31), last_action(31)]；
- goal(680) = 10 帧窗口（stride 5）[q(31), qd(31)] + 10 帧 rel_ori rot6d(60)。

用法：
  ~/miniconda3/envs/unitree_rl_mjlab/bin/python mujoco_policy_viewer.py
  ... --start-frame 8000   # 从动作库某帧开始
  ... --no-viewer          # 只打印指标（无窗口）
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn

PKG = Path("/home/yang/桌面/scan-plan-spray/dist/t3_spray_supermimic_fullbody_20261123")
NEW = Path("/home/yang/桌面/scan-plan-spray/dist/_inspect_t3final/t3_spray_final_policy_20261124")
XML = PKG / "g1-wall-spray/models/tiangong3_mjcf/tiangong3_training.xml"
MOTION = NEW / "trajectory/motion/plan_0p7x1p0_35cm.npz"
META = NEW / "trajectory/motion/plan_0p7x1p0_35cm.json"
STAND = PKG / "supermimic_t3/configs/stand_pose.json"
ACTOR = NEW / "policy/actor.pt"

WALL_X = 0.70
NOZZLE_OFFSET = np.array([0.0, 0.1, 0.0])
NOZZLE_AXIS = np.array([0.0, 0.0, -1.0])
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
HISTORY = 10
EPS_NORM = 1e-2

# ---------------------------------------------------------------- 网络结构


class EmpiricalNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("_mean", torch.zeros(1, dim))
        self.register_buffer("_var", torch.ones(1, dim))
        self.register_buffer("_std", torch.ones(1, dim))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        return (x - self._mean) / (self._std + EPS_NORM)


def mlp(i, hidden, o):
    layers = []
    cur = i
    for h in hidden:
        layers += [nn.Linear(cur, h), nn.LayerNorm(h), nn.GELU()]
        cur = h
    layers.append(nn.Linear(cur, o))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs_normalizer = EmpiricalNorm(99)
        self.goal_normalizers = nn.ModuleDict(
            {"motion": EmpiricalNorm(680), "velocity": EmpiricalNorm(3)}
        )
        self.encoders = nn.ModuleDict(
            {
                "motion": mlp(680, (2048, 1024, 512, 256), 32),
                "velocity": mlp(3, (2048, 1024, 512, 256), 32),
            }
        )
        self.decoder = mlp(32 + HISTORY * 99, (2048, 1024, 512, 256), 31)

    def forward(self, history, goal):
        z = torch.tanh(self.encoders["motion"](self.goal_normalizers["motion"](goal)))
        h = self.obs_normalizer(history).flatten(1)
        return self.decoder(torch.cat([z, h], dim=-1))


# ---------------------------------------------------------------- 数学工具


def quat_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_inv(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def rot6d(q):
    # 训练口径：旋转矩阵前两列，按 3x2 行主序展开
    return quat_mat(q)[:, :2].reshape(6)


# ---------------------------------------------------------------- 模型


def act_groups():
    return [
        (("hip_pitch_[lr]_joint", "hip_roll_[lr]_joint"), 235.0, 0.10),
        (("hip_yaw_[lr]_joint",), 150.0, 0.10),
        (("knee_pitch_[lr]_joint",), 400.0, 0.12),
        (("ankle_pitch_[lr]_joint", "ankle_roll_[lr]_joint"), 55.0, 0.03),
        (("waist_yaw_joint",), 200.0, 0.10),
        (("waist_roll_joint", "waist_pitch_joint"), 150.0, 0.08),
        (
            (
                "shoulder_pitch_[lr]_joint",
                "shoulder_roll_[lr]_joint",
                "shoulder_yaw_[lr]_joint",
            ),
            90.0,
            0.02,
        ),
        (("elbow_pitch_[lr]_joint", "elbow_yaw_[lr]_joint"), 50.0, 0.02),
        (("wrist_pitch_[lr]_joint", "wrist_roll_[lr]_joint"), 40.0, 0.02),
        (("head_yaw_joint", "head_pitch_joint"), 6.3, 0.005),
    ]


def build_model(joint_names):
    spec = mujoco.MjSpec.from_file(str(XML))
    opt = spec.option
    opt.timestep = 0.005
    opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    opt.iterations = 100
    opt.tolerance = 1e-8
    opt.ls_iterations = 50
    opt.ls_tolerance = 0.01
    opt.ccd_iterations = 50
    opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    opt.impratio = 1.0

    # 训练 CollisionCfg：关自碰撞（contype=0, conaffinity=1），脚 condim=3/friction 0.6
    foot_pat = re.compile(r"^(left|right)_foot.*_collision$")
    for g in spec.geoms:
        if g.name.endswith("_collision"):
            g.contype = 0
            g.conaffinity = 1
            if foot_pat.match(g.name):
                g.condim = 3
                g.priority = 1
                g.friction = np.array([0.6, 0.005, 0.0001])

    omega = 2.0 * math.pi * 10.0
    kp, kd, scale = {}, {}, {}
    for patterns, effort, arm in act_groups():
        for pat in patterns:
            for j in joint_names:
                if re.fullmatch(pat.replace("[lr]", "[lr]"), j):
                    kp[j] = arm * omega**2
                    kd[j] = 2.0 * 2.0 * arm * omega
                    scale[j] = 0.25 * effort / kp[j]
                    effort_of = effort
                    a = spec.add_actuator(name=j, target=j)
                    a.trntype = mujoco.mjtTrn.mjTRN_JOINT
                    a.dyntype = mujoco.mjtDyn.mjDYN_NONE
                    a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                    a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                    a.gainprm[0] = kp[j]
                    a.biasprm[1] = -kp[j]
                    a.biasprm[2] = -kd[j]
                    a.inheritrange = 0.0
                    a.ctrllimited = False
                    a.forcelimited = True
                    a.forcerange = np.array([-effort_of, effort_of])

    # 视觉墙面（无碰撞）
    wall = spec.worldbody.add_geom()
    wall.name = "wall_visual"
    wall.type = mujoco.mjtGeom.mjGEOM_BOX
    wall.size = np.array([0.001, 0.38, 0.58])
    wall.pos = np.array([WALL_X + 0.001, 0.40, 1.07])
    wall.rgba = np.array([0.25, 0.55, 0.95, 0.18])
    wall.contype = 0
    wall.conaffinity = 0
    wall.group = 2

    # 参考/实际喷嘴标记（mocap，无碰撞）
    def marker(name, rgba, size=0.018):
        body = spec.worldbody.add_body()
        body.name = name
        body.mocap = True
        body.pos = np.zeros(3)
        g = body.add_geom()
        g.name = name + "_geom"
        g.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g.size = np.array([size, 0, 0])
        g.rgba = np.array(rgba)
        g.contype = 0
        g.conaffinity = 0
        g.group = 2
        return body

    marker("ref_nozzle_marker", [0.2, 0.9, 0.3, 0.85])
    marker("sim_nozzle_marker", [1.0, 0.45, 0.05, 0.9])

    model = spec.compile()

    arm_of = {}
    for patterns, effort, arm in act_groups():
        for pat in patterns:
            for j in joint_names:
                if re.fullmatch(pat, j):
                    arm_of[j] = arm
    for j in joint_names:
        model.dof_armature[model.joint(j).dofadr[0]] = arm_of[j]

    scale_vec = np.array([scale[j] for j in joint_names], dtype=np.float64)
    return model, scale_vec


# ---------------------------------------------------------------- 主循环


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--start-stand", action="store_true", help="从站立位姿开始（root 0.99 + 默认关节角）")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0, help="实时倍速")
    ap.add_argument("--no-reset", action="store_true", help="摔倒不自动回起点")
    ap.add_argument("--steps", type=int, default=0, help="最多跑多少控制步（0=不限）")
    args = ap.parse_args()

    meta = json.loads(META.read_text(encoding="utf-8"))
    joint_names = list(meta["joint_names"])
    motion = np.load(MOTION)
    T = motion["joint_pos"].shape[0]
    ref_nozzle = motion["nozzle_pos_w"]
    ref_axis = motion["nozzle_axis_w"]
    q_ref = motion["joint_pos"]
    qd_ref = motion["joint_vel"]
    root_p = motion["root_pos_w"]
    root_q = motion["root_quat_w"]

    stand = json.loads(STAND.read_text(encoding="utf-8"))["joint_pos"]
    q_default = np.array([stand.get(n, 0.0) for n in joint_names], dtype=np.float64)

    model, scale_vec = build_model(joint_names)
    data = mujoco.MjData(model)
    qadr = np.array([model.joint(n).qposadr[0] for n in joint_names])
    vadr = np.array([model.joint(n).dofadr[0] for n in joint_names])
    assert model.joint("root_free").type == mujoco.mjtJoint.mjJNT_FREE
    free_q = model.joint("root_free").qposadr[0]
    free_v = model.joint("root_free").dofadr[0]
    wrist = model.body("wrist_roll_r_link").id
    # 执行器按分组顺序创建，和 joint_names 顺序不同；按名字取 ctrl 下标
    act_ids = np.array([model.actuator(n).id for n in joint_names])

    actor = Actor()
    actor.load_state_dict(torch.load(ACTOR, map_location="cpu", weights_only=True))
    actor.eval()
    print(f"[INFO] model nq={model.nq} nv={model.nv} nu={model.nu} "
          f"nbody={model.nbody} joints={len(joint_names)}")

    history = None
    last_action = np.zeros(31, dtype=np.float32)
    frame0 = int(np.clip(args.start_frame, 0, T - 1))

    def reset(frame):
        nonlocal history, last_action
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.qpos[free_q : free_q + 3] = root_p[frame]
        data.qpos[free_q + 3 : free_q + 7] = root_q[frame]
        data.qpos[qadr] = q_ref[frame]
        data.qvel[free_v : free_v + 3] = motion["root_lin_vel_w"][frame]
        R = quat_mat(root_q[frame])
        data.qvel[free_v + 3 : free_v + 6] = R.T @ motion["root_ang_vel_w"][frame]
        data.qvel[vadr] = qd_ref[frame]
        mujoco.mj_forward(model, data)
        history = None
        last_action = np.zeros(31, dtype=np.float32)
        print(f"[INFO] reset to motion frame {frame} ({frame/50:.2f}s)")

    if args.start_stand:
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.qpos[free_q:free_q+3] = [0.0, 0.535, 0.99]
        data.qpos[free_q+3:free_q+7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[qadr] = q_default
        mujoco.mj_forward(model, data)
        history = None
        print("[INFO] start from stand pose (root 0.99)")
    else:
        reset(frame0)
    frame = frame0

    viewer = None
    if not args.no_viewer:
        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = [0.35, 0.45, 1.0]
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = 130
        viewer.cam.elevation = -12

    def sensor_obs():
        R = quat_mat(data.qpos[free_q + 3 : free_q + 7])
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        w_b = data.sensor("imu_ang_vel").data.copy()
        q = data.qpos[qadr]
        qd = data.qvel[vadr]
        return np.concatenate(
            [g_b, w_b, q - q_default, qd, last_action]
        ).astype(np.float32)

    def goal_obs(t):
        idx = np.minimum(t + np.arange(NUM_GOAL_FRAMES) * GOAL_FRAME_STRIDE, T - 1)
        content = np.concatenate([q_ref[idx], qd_ref[idx]], axis=-1).reshape(-1)
        root_quat = data.qpos[free_q + 3 : free_q + 7]
        rel = np.concatenate(
            [rot6d(quat_mul(quat_inv(root_quat), root_q[j])) for j in idx]
        )
        return np.concatenate([content, rel]).astype(np.float32)

    dt = 0.02
    t_wall = time.perf_counter()
    steps = 0
    err_hist, alpha_hist, stand_hist = [], [], []
    try:
        while viewer is None or viewer.is_running():
            sensor = sensor_obs()
            if history is None:
                history = np.tile(sensor, (HISTORY, 1))
            else:
                history = np.concatenate([history[1:], sensor[None]], axis=0)

            goal = goal_obs(frame)
            with torch.no_grad():
                a = actor(
                    torch.from_numpy(history)[None],
                    torch.from_numpy(goal)[None],
                ).numpy()[0]
            last_action = a.copy()
            target = q_default + a * scale_vec

            for _ in range(4):
                data.ctrl[act_ids] = target
                mujoco.mj_step(model, data)

            # 指标
            wpos = data.xpos[wrist]
            wmat = data.xmat[wrist].reshape(3, 3)
            noz = wpos + wmat @ NOZZLE_OFFSET
            axis = wmat @ NOZZLE_AXIS
            alpha = 90.0 - math.degrees(
                math.acos(float(np.clip(axis @ np.array([1.0, 0, 0]), -1, 1)))
            )
            stand = WALL_X - noz[0]
            err = float(np.linalg.norm(noz - ref_nozzle[frame]))
            if model.nmocap >= 2:
                data.mocap_pos[model.body("ref_nozzle_marker").mocapid[0]] = ref_nozzle[frame]
                data.mocap_pos[model.body("sim_nozzle_marker").mocapid[0]] = noz + np.array([0, 0, 0.012])
            err_hist.append(err)
            alpha_hist.append(alpha)
            stand_hist.append(stand)

            if steps % 50 == 0:
                print(
                    f"t={frame:5d} ({frame/50:6.2f}s)  err {err*1000:6.1f}mm  "
                    f"alpha {alpha:5.1f}°  stand {stand:.3f}m  "
                    f"root_z {data.qpos[free_q+2]:.3f}",
                    flush=True,
                )

            frame += 1
            if frame >= T:
                frame = 0
                print("[INFO] motion end -> restart")
                reset(0)
            steps += 1
            if args.steps and steps >= args.steps:
                break

            if viewer is not None:
                viewer.sync()
                if not args.no_reset:
                    R = quat_mat(data.qpos[free_q + 3 : free_q + 7])
                    tilt = math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1))))
                    if data.qpos[free_q + 2] < 0.55 or tilt > 60:
                        print(f"[FALL] root_z={data.qpos[free_q+2]:.2f} tilt={tilt:.0f}°")
                        reset(frame0)
                        viewer.sync()
                        time.sleep(0.5)
                # 实时节奏
                target_t = steps * dt / max(args.speed, 1e-3)
                sleep = target_t - (time.perf_counter() - t_wall)
                if sleep > 0:
                    time.sleep(sleep)
    finally:
        if err_hist:
            e = np.array(err_hist)
            al = np.array(alpha_hist)
            print(
                f"\n[SUMMARY] steps={steps}  err mean {e.mean()*1000:.1f}mm / "
                f"p95 {np.percentile(e,95)*1000:.1f}mm / max {e.max()*1000:.1f}mm  "
                f"alpha min {al.min():.1f}°  >=60 {np.mean(al>=60)*100:.1f}%  "
                f"stand mean {np.mean(stand_hist):.3f}m"
            )
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
