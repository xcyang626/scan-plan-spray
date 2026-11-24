#!/usr/bin/env python3
"""把规划器 trajectory.npz（q10 + 骨盆高）转成 mjlab MotionLoader 格式的全 31 关节 motion.

关键点：
- 规划器的 q 只有 10 列（腰 3 + 右臂 7）；腿由 `tiangong3_kinematics.leg_ik(pelvis)`
  生成，左臂用固定自然位，头为 0——与 05_export_tiangong.py 完全同口径。
- 输出 body 数组是**全 33 个非 world body**，顺序与 MJCF 一致；MotionLoader 按
  body_indexes 索引，不能只存被跟踪的 15 个。
- 喷嘴点/轴用 plan 的 `nozzle_offset_wrist_m`/`nozzle_axis_wrist`（默认 [0,0.1,0] /
  [0,0,-1]），不依赖 MJCF 里 gun90 的 site 几何；这样旧 10 cm 喷嘴和 gun90 V2 都能用。

用法：
    python supermimic_t3/motion/convert_plan.py \
        --plan g1-wall-spray/station/t3_plans/plan_20261029_nozzle_ns_pz099_v12_u4 \
        --out motion_lib/pilot/plan_baseline.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from supermimic_t3.paths import MJCF_TRAINING, PLANNER_DIR, PKG_ROOT

# 让 converter 能 import 现有规划器的腿 IK（不依赖 mjlab）。
sys.path.insert(0, str(PLANNER_DIR / "scripts"))

JOINT_NAMES = (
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
)

DEFAULT_LEFT_ARM = (0.10, 0.40, -0.05, -0.60, 0.0, 0.0, 0.0)


# ---------------- 四元数（wxyz） ----------------
def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], axis=-2)


def _angular_velocity(quat: np.ndarray, fps: float) -> np.ndarray:
    """quat (N,B,4) -> world angular velocity (N,B,3)，有限差分。"""
    n = len(quat)
    out = np.zeros((n, quat.shape[1], 3), dtype=np.float64)
    if n < 2:
        return out
    dq = _quat_mul(quat[1:], _quat_conj(quat[:-1]))
    # 取最短弧
    dq[dq[..., 0] < 0] *= -1.0
    w = np.clip(dq[..., 0], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    s = np.sin(angle / 2.0)
    axis = np.zeros_like(dq[..., 1:])
    mask = s > 1e-8
    axis[mask] = dq[..., 1:][mask] / s[mask, None]
    out[1:] = axis * angle[..., None] * fps
    out[0] = out[1]
    return out


# ---------------- 时间重采样 ----------------
def _resample(t_src: np.ndarray, arr: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        return np.interp(t_new, t_src, arr)
    return np.stack([np.interp(t_new, t_src, arr[:, j]) for j in range(arr.shape[1])], axis=1)


def _build_full_q(q10: np.ndarray, pelvis: np.ndarray, left_arm: tuple[float, ...]):
    """q10 (N,10) + 骨盆高 -> q31 (N,31)。与 05_export_tiangong.py 同口径。"""
    import tiangong3_kinematics as T3

    leg = T3.leg_ik(np.asarray(pelvis, dtype=np.float64))
    qleg = np.asarray(leg["q"], dtype=np.float64)       # (N,4): hip_pitch, hip_roll, knee, ankle_pitch
    ok = np.asarray(leg["ok"], dtype=bool)
    n = len(q10)
    q = np.zeros((n, 31), dtype=np.float64)

    # 左腿 0..5 / 右腿 6..11；hip_roll 左右镜像，hip_yaw/ankle_roll 为 0。
    q[:, 0] = qleg[:, 0]
    q[:, 1] = -qleg[:, 1]
    q[:, 3] = qleg[:, 2]
    q[:, 4] = qleg[:, 3]
    q[:, 6] = qleg[:, 0]
    q[:, 7] = qleg[:, 1]
    q[:, 9] = qleg[:, 2]
    q[:, 10] = qleg[:, 3]

    # 腰 12..14 = q10[0:3]；头 15..16 = 0；左臂 17..23；右臂 24..30 = q10[3:10]
    q[:, 12:15] = q10[:, 0:3]
    q[:, 17:24] = np.asarray(left_arm, dtype=np.float64)[None, :]
    q[:, 24:31] = q10[:, 3:10]
    return q, ok, leg


def convert(
    plan_dir: Path,
    out: Path,
    fps: float = 50.0,
    left_arm: tuple[float, ...] = DEFAULT_LEFT_ARM,
    mjcf: Path = MJCF_TRAINING,
    check: bool = True,
    nozzle_offset: tuple[float, ...] | None = None,
    nozzle_axis: tuple[float, ...] | None = None,
) -> dict:
    import mujoco

    plan_dir = Path(plan_dir)
    traj = np.load(plan_dir / "trajectory.npz", allow_pickle=True)
    meta_path = plan_dir / "trajectory_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    q10 = np.asarray(traj["q"], dtype=np.float64)
    if q10.ndim != 2 or q10.shape[1] != 10:
        raise ValueError(f"期望 q (N,10)，实际 {q10.shape}；这是 24_nozzle_nullspace 的输出")
    pelvis = np.asarray(traj["pelvis"], dtype=np.float64).reshape(-1)
    n = len(q10)
    if len(pelvis) != n:
        raise ValueError(f"pelvis 长度 {len(pelvis)} != q 长度 {n}")

    # 源时间轴
    if "t_wp" in traj.files:
        t_src = np.asarray(traj["t_wp"], dtype=np.float64)
        if len(t_src) != n or np.any(np.diff(t_src) <= 0):
            raise ValueError("t_wp 长度/单调性不合法")
    else:
        t_src = np.arange(n) / 30.0

    t_new = np.arange(0.0, t_src[-1], 1.0 / fps)
    q10_r = _resample(t_src, q10, t_new)
    pz_r = _resample(t_src, pelvis, t_new)

    q31, ok, leg = _build_full_q(q10_r, pz_r, left_arm)
    if not np.all(ok):
        bad = np.where(~ok)[0]
        raise ValueError(
            f"{len(bad)} 帧腿 IK 不可达（骨盆高 {pz_r[bad].min():.3f}~{pz_r[bad].max():.3f} m）"
        )

    # 根位姿：base xy / yaw + 腿 IK 实到骨盆高
    base = meta.get("stations", {}).get("base", {}) if isinstance(meta, dict) else {}
    base_x = float(base.get("x", 0.0))
    base_y = float(base.get("y", 0.535))
    yaw = np.deg2rad(float(meta.get("base_yaw_deg", 0.0) or 0.0))
    root_quat = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])
    h_fk = np.asarray(leg["q"], dtype=np.float64)  # 占位，下面用 T3 闭环值
    import tiangong3_kinematics as T3
    q6 = np.zeros((len(pz_r), 6))
    q6[:, 0] = leg["q"][:, 0]
    q6[:, 1] = leg["q"][:, 1]
    q6[:, 3] = leg["q"][:, 2]
    q6[:, 4] = leg["q"][:, 3]
    h_fk = np.asarray(T3.leg_pelvis_h_fk(q6), dtype=np.float64)

    # MuJoCo FK：全 body 世界位姿
    m = mujoco.MjModel.from_xml_path(str(mjcf))
    d = mujoco.MjData(m)
    hinge_names = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    if tuple(hinge_names) != JOINT_NAMES:
        # 允许顺序不同，但必须能映射
        idx = [hinge_names.index(name) for name in JOINT_NAMES]
    else:
        idx = list(range(31))
    body_names = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, m.nbody)
    ]
    wrist_idx = body_names.index("wrist_roll_r_link")

    meta_off = meta.get("nozzle_offset_wrist_m")
    meta_ax = meta.get("nozzle_axis_wrist")
    if meta_off is None or meta_ax is None:
        print(
            "[WARN] plan meta 缺 nozzle_offset_wrist_m / nozzle_axis_wrist；"
            "改用默认/命令行值。若 plan 不是 10 cm 喷嘴（例如 gun90 V2 或 oldgun14），"
            "FK 会偏，请用 --nozzle-offset/--nozzle-axis 指定。"
        )
    nozzle_offset = np.asarray(
        meta_off if meta_off is not None else (nozzle_offset or [0.0, 0.1, 0.0]),
        dtype=np.float64,
    )
    nozzle_axis = np.asarray(
        meta_ax if meta_ax is not None else (nozzle_axis or [0.0, 0.0, -1.0]),
        dtype=np.float64,
    )
    nozzle_axis = nozzle_axis / max(np.linalg.norm(nozzle_axis), 1e-9)

    T = len(t_new)
    body_pos = np.zeros((T, len(body_names), 3), dtype=np.float64)
    body_quat = np.zeros((T, len(body_names), 4), dtype=np.float64)
    wrist_pos = np.zeros((T, 3), dtype=np.float64)
    wrist_quat = np.zeros((T, 4), dtype=np.float64)
    nozzle_pos = np.zeros((T, 3), dtype=np.float64)
    nozzle_axis_w = np.zeros((T, 3), dtype=np.float64)
    site_pos = np.zeros((T, 3), dtype=np.float64)
    site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "nozzle_site")

    for i in range(T):
        d.qpos[:] = 0.0
        d.qpos[0:3] = (base_x, base_y, h_fk[i])
        d.qpos[3:7] = root_quat
        for k, j in enumerate(idx):
            d.qpos[7 + j] = q31[i, k]
        mujoco.mj_forward(m, d)
        body_pos[i] = d.xpos[1:]
        body_quat[i] = d.xquat[1:]
        wrist_pos[i] = d.xpos[wrist_idx + 1]
        wrist_quat[i] = d.xquat[wrist_idx + 1]
        R = _quat_to_rotmat(wrist_quat[i])
        nozzle_pos[i] = wrist_pos[i] + R @ nozzle_offset
        nozzle_axis_w[i] = R @ nozzle_axis
        if site_id >= 0:
            site_pos[i] = d.site_xpos[site_id]

    joint_vel = np.gradient(q31, axis=0) * fps
    body_lin_vel = np.gradient(body_pos, axis=0) * fps
    body_ang_vel = _angular_velocity(body_quat, fps)

    # 墙面/路径/角度元数据
    wall_x = float(meta.get("wall_x", 0.70) or 0.70)
    wall_origin = np.array([wall_x, 0.0, 0.0])
    wall_normal = np.array([1.0, 0.0, 0.0])
    path_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(nozzle_pos[:, 1:], axis=0), axis=1))])
    cos_alpha = np.clip(nozzle_axis_w @ wall_normal, -1.0, 1.0)
    angle_ref = 90.0 - np.degrees(np.arccos(cos_alpha))

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        joint_pos=q31.astype(np.float32),
        joint_vel=joint_vel.astype(np.float32),
        body_pos_w=body_pos.astype(np.float32),
        body_quat_w=body_quat.astype(np.float32),
        body_lin_vel_w=body_lin_vel.astype(np.float32),
        body_ang_vel_w=body_ang_vel.astype(np.float32),
        nozzle_pos_w=nozzle_pos.astype(np.float32),
        nozzle_axis_w=nozzle_axis_w.astype(np.float32),
        wrist_pos_w=wrist_pos.astype(np.float32),
        wrist_quat_w=wrist_quat.astype(np.float32),
        nozzle_site_pos_w=site_pos.astype(np.float32),
        wall_origin=wall_origin.astype(np.float32),
        wall_normal=wall_normal.astype(np.float32),
        path_s=path_s.astype(np.float32),
        angle_ref_deg=angle_ref.astype(np.float32),
        fps=np.float32(fps),
        nozzle_offset_wrist=nozzle_offset.astype(np.float32),
        nozzle_axis_wrist=nozzle_axis.astype(np.float32),
    )
    meta_out = {
        "source_plan": str(plan_dir),
        "mjcf": str(mjcf),
        "fps": fps,
        "frames": int(T),
        "duration_s": float(T / fps),
        "joint_names": list(JOINT_NAMES),
        "body_names": body_names,
        "root_body": "robot_root",
        "wrist_body": "wrist_roll_r_link",
        "nozzle_site": "nozzle_site" if site_id >= 0 else None,
        "wall_x": wall_x,
        "nozzle_offset_wrist": nozzle_offset.tolist(),
        "nozzle_axis_wrist": nozzle_axis.tolist(),
        "pelvis_z_range": [float(h_fk.min()), float(h_fk.max())],
        "angle_ref_deg_range": [float(angle_ref.min()), float(angle_ref.max())],
        "path_length_m": float(path_s[-1]),
    }
    out.with_suffix(".json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if check:
        # 与 plan 的 nozzle_xyz 对齐（同一时间轴）比较
        plan_nozzle = np.asarray(traj["nozzle_xyz"], dtype=np.float64) if "nozzle_xyz" in traj.files else None
        if plan_nozzle is not None:
            pn = _resample(t_src, plan_nozzle, t_new)
            err = np.linalg.norm(nozzle_pos - pn, axis=1) * 1000.0
            print(f"[CHECK] 喷嘴 FK vs plan: mean {err.mean():.2f} mm, max {err.max():.2f} mm")
            if err.mean() > 50.0:
                print(
                    "[WARN] 喷嘴 FK 偏差 > 50 mm：这个 plan 的喷嘴几何与当前 offset/axis 不一致。"
                    "检查 meta 的 nozzle_offset_wrist_m/nozzle_axis_wrist，或用 "
                    "--nozzle-offset/--nozzle-axis 覆盖。"
                )
            if "nozzle_axis" in traj.files:
                pa = _resample(t_src, np.asarray(traj["nozzle_axis"], dtype=np.float64), t_new)
                cos = np.clip((nozzle_axis_w * pa).sum(-1), -1.0, 1.0)
                ang_err = np.degrees(np.arccos(cos))
                print(f"[CHECK] 喷雾轴 vs plan: mean {ang_err.mean():.2f}°, max {ang_err.max():.2f}°")
                if ang_err.max() > 10.0:
                    print("[WARN] 喷雾轴偏差 > 10°：同上，检查 nozzle_axis_wrist。")
        print(f"[OK] {out}  frames={T}  {T/fps:.1f}s  angle=[{angle_ref.min():.1f},{angle_ref.max():.1f}]°")
    return meta_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--left-arm", type=str, default=",".join(str(x) for x in DEFAULT_LEFT_ARM))
    ap.add_argument("--mjcf", type=Path, default=MJCF_TRAINING)
    ap.add_argument("--nozzle-offset", type=float, nargs=3, default=None,
                    help="腕系喷嘴点，默认用 meta/nozzle_offset_wrist_m")
    ap.add_argument("--nozzle-axis", type=float, nargs=3, default=None,
                    help="腕系喷雾轴，默认用 meta/nozzle_axis_wrist")
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()
    left = tuple(float(x) for x in args.left_arm.split(","))
    convert(
        args.plan, args.out, args.fps, left, args.mjcf,
        check=not args.no_check,
        nozzle_offset=tuple(args.nozzle_offset) if args.nozzle_offset else None,
        nozzle_axis=tuple(args.nozzle_axis) if args.nozzle_axis else None,
    )


if __name__ == "__main__":
    main()
