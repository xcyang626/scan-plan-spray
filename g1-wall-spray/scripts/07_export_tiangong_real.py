# -*- coding: utf-8 -*-
"""步骤7: 天工3 真机动作导出 (从回放 qpos38 提取关节指令流).

设计原则 (用户 2026-11-03):
  真机下发的关节动作必须与仿真逐帧一致. 导出端**不做任何限制器**:
  - 不钳位关节角 (超限只报告, 不改 q);
  - 不按速度上限重定时/拉长时间 (不改时间轴);
  - 不做首尾渐变/插值 (动作首帧就是仿真首帧).
  控制器若跟不动, 由控制器返回异常/状态; 不能用减速、暂停、停止来"修正"动作.

输出(与 npz 同目录):
  tiangong3_motion_real.csv   首列 t_s, 后 31 列=关节名(rad), 按时间升序
  tiangong3_motion_real.json  对接元信息: 关节清单/单位/帧率/时长/限位/速度/加速度;
                              超限与峰值只作报告(action_limited=false)
用法: G1W_OUT=<run目录> MOTION_VER=v.. python 07_export_tiangong_real.py
"""
import json
import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("G1W_OUT", os.path.join(BASE, "output"))
VER = os.environ.get("MOTION_VER", "t3_v1")
FPS = 30.0

# MJCF/URDF 铰链序(qpos[7:38]); 名称=URDF joint name
JOINTS = [
    "hip_pitch_l_joint", "hip_roll_l_joint", "hip_yaw_l_joint",
    "knee_pitch_l_joint", "ankle_pitch_l_joint", "ankle_roll_l_joint",
    "hip_pitch_r_joint", "hip_roll_r_joint", "hip_yaw_r_joint",
    "knee_pitch_r_joint", "ankle_pitch_r_joint", "ankle_roll_r_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "head_yaw_joint", "head_pitch_joint",
    "shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint", "elbow_yaw_l_joint",
    "wrist_pitch_l_joint", "wrist_roll_l_joint",
    "shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint", "elbow_yaw_r_joint",
    "wrist_pitch_r_joint", "wrist_roll_r_joint",
]


def _load_limits():
    """关节限位 {name: (lo,hi)}: MuJoCo 模型优先, 退回 URDF 解析(不依赖 mujoco)."""
    try:
        import mujoco
        mm = mujoco.MjModel.from_xml_path(
            os.path.join(BASE, "models", "tiangong3_mjcf", "tiangong3_scene.xml"))
        return {mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, j):
                (float(mm.jnt_range[j][0]), float(mm.jnt_range[j][1]))
                for j in range(mm.njnt) if mm.jnt_type[j] == 3}
    except Exception:
        import xml.etree.ElementTree as ET
        cands = [os.path.join(os.path.expanduser("~"), "桌面", "tiangong3",
                              "tiangong3_web", "tiangong3.urdf"),
            os.path.join(BASE, "..", "tiangong3", "tiangong3_web", "tiangong3.urdf"),
            os.path.join(BASE, "models", "tiangong3_mjcf", "tiangong3.urdf")]
        urdf = next((c for c in cands if os.path.exists(c)), None)
        if urdf is None:
            return {}
        out = {}
        for j in ET.parse(urdf).getroot().iter("joint"):
            if j.get("type") != "revolute":
                continue
            lm = j.find("limit")
            out[j.get("name")] = (float(lm.get("lower")), float(lm.get("upper")))
        return out


UPPER_IDX = list(range(12, 31))         # 腰3+头2+左臂7+右臂7 (JOINTS 下标)


def export(npz_path, blend_s=0.0, v_max=None):
    """导出真机动作; blend_s/v_max 仅为兼容旧调用保留, 不再改变动作."""
    m = np.load(npz_path)
    qpos = m["qpos"].astype(float)
    q = qpos[:, 7:].copy()                        # (N,31) 铰链关节, 原始值
    pz = qpos[:, 2:3].copy()                      # (N,1) 骨盆高度(米), 原始值
    lim = _load_limits()
    assert lim, "关节限位表为空(mujoco 与 URDF 均不可用), 拒绝导出"

    # 时间轴: 30 Hz 均匀; 不做任何重定时/拉长.
    n = len(q)
    t = np.arange(n, dtype=float) / FPS

    # 只报告, 不改动作: 关节越限与速度/加速度峰值.
    over = []
    over_max = {}
    for name, (lo, hi) in lim.items():
        if name not in JOINTS:
            continue
        k = JOINTS.index(name)
        lo_v = float(q[:, k].min())
        hi_v = float(q[:, k].max())
        if lo_v < lo - 1e-9 or hi_v > hi + 1e-9:
            over.append(name)
            over_max[name] = [round(lo_v, 6), round(hi_v, 6)]
    dq = np.abs(np.diff(q, axis=0)) * FPS
    vmax_arr = dq.max(0) if len(q) > 1 else np.zeros(len(JOINTS))
    ddq = (np.abs(np.diff(q, n=2, axis=0)) * (FPS ** 2)
           if len(q) > 2 else np.zeros((0, len(JOINTS))))
    amax_arr = ddq.max(0) if len(ddq) else np.zeros(len(JOINTS))

    out_csv = os.path.join(os.path.dirname(npz_path), "tiangong3_motion_real.csv")
    with open(out_csv, "w", encoding="utf8") as f:
        f.write("t_s," + ",".join(JOINTS) + "\n")
        for i in range(n):
            f.write(",".join(f"{v:.6f}" for v in [t[i], *q[i]]) + "\n")
    # 上身通道(天工自带整机控制: 平衡/下蹲归控制器, 只下发腰/头/双臂 + 骨盆高参考)
    up_names = [JOINTS[k] for k in UPPER_IDX]
    out_up = os.path.join(os.path.dirname(npz_path), "tiangong3_motion_upper.csv")
    with open(out_up, "w", encoding="utf8") as f:
        f.write("t_s," + ",".join(up_names) + ",pelvis_z_m\n")
        for i in range(n):
            row = [t[i], *q[i][UPPER_IDX], pz[i, 0]]
            f.write(",".join(f"{v:.6f}" for v in row) + "\n")
    meta = dict(
        robot="tiangong3", fps=FPS, n_frames=int(n),
        duration_s=round(float(t[-1]) if n else 0.0, 3), units="rad",
        joint_order=JOINTS, n_joints=len(JOINTS),
        action_limited=False,
        retime=False,
        retiming_v_max=None,
        blend_s=0.0,
        blend_note="无首尾渐变; CSV 关节角与仿真 qpos 逐帧一致",
        frames_limit_clipped=0,
        joints_limit_over=over,
        joints_limit_over_values=over_max,
        joint_max_vel_rad_s={n_: round(float(v), 3)
                             for n_, v in zip(JOINTS, vmax_arr)},
        overall_max_vel_rad_s=round(float(vmax_arr.max()), 3),
        joint_max_accel_rad_s2={n_: round(float(v), 2)
                                for n_, v in zip(JOINTS, amax_arr)},
        overall_max_accel_rad_s2=round(float(amax_arr.max()), 2),
        speed_note=("未限幅/未重定时/未钳制; 关节角与仿真 qpos 逐帧一致. "
                    "越限/超速只报告, 不改动作; 跟踪失败由控制器回报异常."),
        channels=dict(
            full_body="tiangong3_motion_real.csv — 31关节全身位置流(含腿, 仅当天工控制器接受全身位置指令时用)",
            upper="tiangong3_motion_upper.csv — 腰3+头2+双臂14位置流 + pelvis_z_m 骨盆高度参考(米)。"
                  "天工自带整机控制(SONIC不可用): 平衡/下蹲交给自带控制器, 按同时刻 pelvis_z_m 跟踪下蹲,"
                  "臂按关节列走; 骨盆跟踪偏差会直接表现为腕落点漂移(±5cm 骨盆≈±5cm 落点)"),
        source=os.path.basename(npz_path))
    out_json = out_csv.replace(".csv", ".json")
    json.dump(meta, open(out_json, "w", encoding="utf8"),
              ensure_ascii=False, indent=1)
    print(f"[真机导出] {out_csv}\n[真机导出] 上身通道 {out_up}")
    print(f"[真机导出] 元信息 {out_json}")
    print(f"[真机导出] {n} 帧 {t[-1] if n else 0:.1f}s | 动作与仿真逐帧一致 | "
          f"限位越界 {over if over else '无'} | 速度峰值 {vmax_arr.max():.2f} rad/s "
          f"| 加速度峰值 {amax_arr.max() if len(amax_arr) else 0:.2f} rad/s^2 "
          f"(只报告, 未限幅/未重定时)")
    return out_csv, out_json


if __name__ == "__main__":
    p = os.path.join(OUT, "ufo_motion", VER, "wall_spray_motion.npz")
    assert os.path.exists(p), f"动作文件不存在: {p} (先跑 05, 或检查 MOTION_VER)"
    export(p)
