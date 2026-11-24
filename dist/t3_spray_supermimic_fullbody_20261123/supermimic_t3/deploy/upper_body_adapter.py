#!/usr/bin/env python3
"""全身 motion -> 真机可执行动作（路线 B：上半身 + 骨盆高）.

真机播放器只接受：
- `/hric/robot/stand_cmd`：height/roll/pitch/yaw
- `/arm/cmd`：右臂 7 关节
- 明确禁止 `/waist/cmd`、`/leg/cmd`

本脚本把 31 关节 motion 裁成：
- 腰 3（yaw/roll/pitch）-> stand 的 yaw/roll/pitch
- 右臂 7 -> /arm/cmd
- 骨盆高 -> stand.height
- 左臂/头/腿不下发（腿由机载站立控制器保持；左臂/头需人工摆位）

输出：
- `*_upper.csv`：19 个上半身关节 + pelvis_z（与 07_export_tiangong_real 同口径）
- `*_action.json`：直接喂 `play_stand_arm_json.py` 的 v3 动作格式

用法：
    python supermimic_t3/deploy/upper_body_adapter.py \
        --motion motion_lib/pilot/plan_baseline.npz \
        --out-prefix deploy/plan_baseline \
        --check-only
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from supermimic_t3.paths import URDF_FILE  # noqa: E402

JOINTS = (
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
UPPER_IDX = list(range(12, 31))  # 腰3 + 头2 + 左臂7 + 右臂7


def _limits() -> dict[str, tuple[float, float]]:
    out = {}
    for j in ET.parse(URDF_FILE).getroot().iter("joint"):
        if j.get("type") != "revolute":
            continue
        lim = j.find("limit")
        if lim is not None:
            out[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return out


def _resample_time(t: np.ndarray, arr: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    t_new = np.arange(0.0, t[-1], 1.0 / rate)
    out = np.stack([np.interp(t_new, t, arr[:, j]) for j in range(arr.shape[1])], axis=1)
    return t_new, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, default=None)
    ap.add_argument("--rate", type=float, default=30.0)
    ap.add_argument("--max-speed", type=float, default=2.5,
                    help="rad/s，与 07_export_tiangong_real 的 v_max 一致；"
                         "vendor make_live_100_action 的生成端默认 0.9，可在那边调高")
    ap.add_argument("--no-retime", action="store_true", help="不因超速拉长时间")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    d = np.load(args.motion)
    meta_p = args.motion.with_suffix(".json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    q = np.asarray(d["joint_pos"], dtype=np.float64)
    fps = float(d["fps"]) if "fps" in d.files else 50.0
    n = len(q)
    t = np.arange(n) / fps

    body_names = meta.get("body_names", [])
    root_idx = body_names.index("robot_root") if "robot_root" in body_names else 0
    pelvis_z = np.asarray(d["body_pos_w"])[:, root_idx, 2].astype(np.float64)

    # 30 Hz 重采样
    t30, q30 = _resample_time(t, q, args.rate)
    pelvis30 = np.interp(t30, t, pelvis_z)

    waist_yaw = q30[:, 12]
    waist_roll = q30[:, 13]
    waist_pitch = q30[:, 14]
    right_arm = q30[:, 24:31]

    # 安全检查
    lim = _limits()
    problems = []
    for name, idx in (("waist_yaw_joint", 12), ("waist_roll_joint", 13),
                      ("waist_pitch_joint", 14)):
        if name in lim:
            lo, hi = lim[name]
            if q30[:, idx].min() < lo - 1e-6 or q30[:, idx].max() > hi + 1e-6:
                problems.append(f"{name} 超限: [{q30[:, idx].min():.3f},{q30[:, idx].max():.3f}] vs [{lo},{hi}]")
    for k, name in enumerate(JOINTS[24:31]):
        if name in lim:
            lo, hi = lim[name]
            if right_arm[:, k].min() < lo - 1e-6 or right_arm[:, k].max() > hi + 1e-6:
                problems.append(f"{name} 超限")
    if pelvis30.min() < 0.60 - 1e-6 or pelvis30.max() > 1.02 + 1e-6:
        problems.append(f"骨盆高 {pelvis30.min():.3f}~{pelvis30.max():.3f} 超出 stand_cmd 0.60~1.02")

    # 速度/角度/距离
    dq = np.abs(np.diff(q30[:, 12:31], axis=0)).max() * args.rate if len(q30) > 1 else 0.0
    angle = np.asarray(d["angle_ref_deg"], dtype=np.float64) if "angle_ref_deg" in d.files else None
    noz = np.asarray(d["nozzle_pos_w"], dtype=np.float64) if "nozzle_pos_w" in d.files else None
    if angle is not None:
        if angle.min() < 45.0:
            problems.append(f"角度 {angle.min():.1f}° < 45°")
        elif angle.min() < 60.0:
            print(f"[WARN] 角度最低 {angle.min():.1f}° < 60°，实机前确认")
    if noz is not None:
        dist = 0.70 - noz[:, 0]
        if dist.min() < 0.05:
            problems.append(f"喷嘴-墙距离 {dist.min():.3f} m < 0.05 m")

    print(f"[INFO] {args.motion.name}: {n} 帧 / {n/fps:.1f}s @ {fps:.0f}Hz -> {len(q30)} 帧 @ {args.rate:.0f}Hz")
    print(f"[INFO] 骨盆高 [{pelvis30.min():.3f},{pelvis30.max():.3f}] m; 最大关节速度 {dq:.3f} rad/s")
    if angle is not None:
        print(f"[INFO] 角度 [{angle.min():.1f},{angle.max():.1f}]°")
    if problems:
        print("[FAIL] 安全检查:")
        for p in problems:
            print("  -", p)
        raise SystemExit(2)
    print("[PASS] 安全检查通过")

    if args.check_only:
        return

    # 超速拉长时间（可选）
    if dq > args.max_speed and not args.no_retime:
        scale = dq / args.max_speed
        print(f"[WARN] 关节速度 {dq:.3f} > {args.max_speed}，时间轴 ×{scale:.2f}")
        t30 = t30 * scale

    out_prefix = args.out_prefix or (args.motion.parent / args.motion.stem)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # CSV：19 上半身 + pelvis
    csv_p = out_prefix.with_name(out_prefix.name + "_upper.csv")
    names = [JOINTS[i] for i in UPPER_IDX]
    with open(csv_p, "w", encoding="utf-8") as f:
        f.write("t_s," + ",".join(names) + ",pelvis_z_m\n")
        for i in range(len(t30)):
            vals = [t30[i], *q30[i, UPPER_IDX], pelvis30[i]]
            f.write(",".join(f"{v:.6f}" for v in vals) + "\n")
    print(f"[OK] {csv_p}")

    # JSON：vendor play_stand_arm_json v3
    steps = []
    for i in range(len(t30)):
        steps.append({
            "time_s": round(float(t30[i]), 6),
            "stand": {
                "height": round(float(pelvis30[i]), 6),
                "roll": round(float(waist_roll[i]), 6),
                "pitch": round(float(waist_pitch[i]), 6),
                "yaw": round(float(waist_yaw[i]), 6),
            },
            "right_arm": [round(float(x), 6) for x in right_arm[i]],
        })
    action = {
        "format": "tiangong_stand_waist3axis_right_arm_action_v3",
        "outputs": ["/hric/robot/stand_cmd", "/arm/cmd"],
        "forbidden_outputs": ["/waist/cmd", "/leg/cmd"],
        "right_arm_motor_ids": [21, 22, 23, 24, 25, 26, 27],
        "stage": "standing_100_percent",
        "fraction": 1.0,
        "source_motion": str(args.motion),
        "note": "左臂/头/腿不下发；腿由机载站立控制器保持。先 --check-only 预检。",
        "steps": steps,
    }
    json_p = out_prefix.with_name(out_prefix.name + "_action.json")
    json_p.write_text(json.dumps(action, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {json_p}")
    print("\n预检：")
    print(f"  python play_stand_arm_json.py {json_p} --check-only")
    print("执行（现场监护 + 实体急停）：")
    print(f"  python play_stand_arm_json.py {json_p} --execute")


if __name__ == "__main__":
    main()
