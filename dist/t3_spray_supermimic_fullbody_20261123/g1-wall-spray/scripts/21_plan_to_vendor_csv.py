#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 03 的天工3 规划结果转成同事部署包的关节轨迹 CSV。

03_plan_trajectories.py (G1W_ROBOT=tiangong3) 输出 trajectory.npz:
  q:(N,10) = 腰 yaw/roll/pitch + 右臂 7 关节(URDF 序)
  pelvis:(N,) 骨盆高

部署包 joint_trajectory.csv 的列序与 T3 链完全一致(见 action_math.WAIST_NAMES /
ARM_NAMES), 因此这里只做"列映射 + 时间轴 + 限位钳制":
  time_s + waist_yaw/roll/pitch + shoulder_pitch/roll/yaw_r + elbow_pitch/yaw_r
         + wrist_pitch/roll_r
限位钳制只吸收 IK 贴限位时的数值溢出(1e-3 rad 内); 超限更多仍拒绝导出.
IK 未收敛点默认严格拒绝; 实机部署可用 --max-ik-fail-frac 0.02 (或
--allow-ik-fail) 放宽为"少量点告警但仍导出", 由实机控制器/播放器兜底.

用法:
  python 21_plan_to_vendor_csv.py --traj <trajectory.npz> --out <out.csv> \
      [--meta trajectory_meta.json] [--dt 0.36] [--summary summary.json]

--dt: 每个规划路点的时间(秒)。部署包转换器会按执行端速度/加速度门限重定时,
      这里的时间轴只决定源轨迹的"名义速度", 0.36s/点与 05_export_tiangong 同口径。
纯 numpy, 不依赖 ROS。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

WAIST_NAMES = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_NAMES = ["shoulder_pitch_r_joint", "shoulder_roll_r_joint",
             "shoulder_yaw_r_joint", "elbow_pitch_r_joint",
             "elbow_yaw_r_joint", "wrist_pitch_r_joint",
             "wrist_roll_r_joint"]
COLUMNS = WAIST_NAMES + ARM_NAMES


def arguments():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj", required=True, help="03 输出的 trajectory.npz")
    p.add_argument("--out", required=True, help="输出 CSV(部署包格式)")
    p.add_argument("--meta", default="", help="可选: 03 的 trajectory_meta.json")
    p.add_argument("--summary", default="", help="可选: 摘要 JSON 输出路径")
    p.add_argument("--dt", type=float, default=0.36, help="每路点名义时间(s)")
    p.add_argument("--max-ik-fail-frac", type=float, default=0.0,
                   help="允许的 IK 未收敛点比例; 0=严格拒绝, 实机建议 0.02")
    p.add_argument("--allow-ik-fail", action="store_true",
                   help="实机放宽: 等价于 --max-ik-fail-frac 0.02")
    a = p.parse_args()
    if a.dt <= 0:
        p.error("--dt 必须 > 0")
    if a.allow_ik_fail and a.max_ik_fail_frac <= 0:
        a.max_ik_fail_frac = 0.02
    if a.max_ik_fail_frac < 0 or a.max_ik_fail_frac > 1:
        p.error("--max-ik-fail-frac 必须在 0~1 之间")
    return a


def main():
    a = arguments()
    data = np.load(a.traj)
    if "q" not in data:
        raise SystemExit(f"[plan2csv] {a.traj} 缺 q 数组")
    q = np.asarray(data["q"], dtype=float)
    if q.ndim != 2 or q.shape[1] != len(COLUMNS):
        raise SystemExit(f"[plan2csv] q 形状应为 (N,{len(COLUMNS)}), 实际 {q.shape}")
    if len(q) < 2:
        raise SystemExit(f"[plan2csv] 轨迹点太少: {len(q)}")
    if not np.all(np.isfinite(q)):
        raise SystemExit("[plan2csv] q 含 NaN/Inf, 拒绝导出")

    # 关节硬限位直接取天工3 URDF 链(单一真源): 不能用 G1 的关节限位兜底,
    # 两台机器人肩/肘限位差异很大(如 T3 肩 roll 到 -3.33, G1 只到 -2.26)。
    # 导入失败时不静默放行, 直接报错(宁可规划失败也不导出越界动作)。
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tiangong3_kinematics as T3
    limits = [(j[3], j[4]) for j in (*T3.WAIST, *T3.ARM_R)]
    # 执行检查用"配置限位"(例如腰 roll/pitch 主动收到 ±8°); 但摘要里的
    # "贴限位/关节裕量"必须按 URDF **文档限位**报, 否则 8° 配置限位会被
    # 误报成 191 个贴限位点(2026-10-27 实测). 文档限位直接从 URDF 读,
    # 不受 G1W_WAIST_RP 环境变量影响.
    import xml.etree.ElementTree as _ET
    _doc_root = _ET.parse(T3.URDF).getroot()
    _doc_lim = {}
    for _nm in COLUMNS:
        _j = _doc_root.find(f"joint[@name='{_nm}']/limit")
        if _j is not None:
            _doc_lim[_nm] = (float(_j.get("lower")), float(_j.get("upper")))
    limits_doc = [_doc_lim.get(_nm, limits[_k]) for _k, _nm in enumerate(COLUMNS)]
    # 不做限位钳制: 真机动作必须与仿真一致, 钳位会直接改 q.
    # 1e-3 rad 内的贴限位只记账/告警; 超过 1e-3 抛异常(不生成越界动作).
    CLAMP_TOL = 1e-3
    clamped = 0
    joints_over = []
    for k, (lo, hi) in enumerate(limits):
        v = q[:, k]
        if v.min() < lo - CLAMP_TOL or v.max() > hi + CLAMP_TOL:
            raise SystemExit(f"[plan2csv] 关节 {COLUMNS[k]} 越界 "
                             f"[{v.min():.3f},{v.max():.3f}] 不在 [{lo:.3f},{hi:.3f}] "
                             f"(不钳制动作, 请重解)")
        if v.min() < lo or v.max() > hi:
            joints_over.append(COLUMNS[k])

    pelvis = np.asarray(data["pelvis"], dtype=float) if "pelvis" in data else None
    meta = {}
    if a.meta:
        try:
            meta = json.load(open(a.meta, encoding="utf8"))
        except Exception:
            meta = {}
    # 质量门在写盘之前跑: 失败时不留下可被页面/后续步骤选中的坏 CSV。
    # 03 的腕心水平线/行角一致性是被控对象的基本前提, 带坏行去真机只会触发
    # 跟踪守卫或喷偏。
    if meta.get("stroke_geom_ok") is False:
        raise SystemExit("[plan2csv] 规划自检未通过(stroke_geom_ok=False: "
                         "腕心水平线/行角一致性) —— 请放宽腰限、调整站位或降低 h_top")
    if meta.get("angle_rule_ok") is False:
        raise SystemExit("[plan2csv] 规划自检未通过(angle_rule_ok=False: "
                         "行角超出喷涂质量约束)")
    # 走线点/连接段 IK 未收敛: 仿真严格模式默认拒绝; 实机允许一个很小的
    # 比例(默认上限 2%), 只告警不拦截. 真机达不到仿真毫米级精度是常态,
    # 这些点交给实机控制器/播放器兜底, 不再让规划端把整条轨迹判死.
    _sfail = int(meta.get("stroke_ik_fail") or 0)
    _ifail_raw = meta.get("ik_fail")
    _ifail = int(_ifail_raw or 0)
    # 新计划(24)的 ik_fail 覆盖全部点, 优先用它; 旧 03 轨迹没有该字段时
    # 才回退 stroke_ik_fail. 不能用 max, 免得源计划的旧计数误伤新解.
    _fail = _ifail if _ifail_raw is not None else _sfail
    _frac = _fail / max(1, len(q))
    if _fail > 0:
        if _frac > a.max_ik_fail_frac + 1e-12:
            raise SystemExit(
                f"[plan2csv] 规划自检未通过: IK 未收敛 {_fail}/{len(q)} "
                f"({_frac:.2%}) > 允许上限 {a.max_ik_fail_frac:.2%} —— "
                f"请收紧带宽/放宽腰限/调整站位后重解, 或实机用 "
                f"--max-ik-fail-frac 0.02 放宽")
        print(f"[plan2csv] 警告: IK 未收敛 {_fail}/{len(q)} ({_frac:.2%}) "
              f"≤ 实机允许上限 {a.max_ik_fail_frac:.2%}; 仍导出, "
              f"由实机控制器/播放器兜底", flush=True)
    # 相邻点大幅跳变 = IK 在两个分支之间跳(实机表现为肩 yaw/腕 roll 突然翻转,
    # 跟踪守卫很容易中止并把手臂停在半路)。新 03 会把计数写进 meta; 旧轨迹
    # 没有该字段时这里直接从关节序列重算, 保证老文件也拦得住。
    _jumps = int(meta.get("q_jumps_gt06") or 0)
    if _jumps == 0 and len(q) > 1:
        _jumps = int((np.abs(np.diff(q, axis=0)).max(1) > 0.6).sum())
    if _jumps > 0:
        raise SystemExit(
            f"[plan2csv] 规划自检未通过(q_jumps_gt06={_jumps}: 相邻轨迹点关节跳变>0.6rad) —— "
            f"请降低腰限档/收紧带宽(或改用 rp25)后重解")
    # 关节裕量: 贴限位的点不一定不能喷, 但要在摘要里明确告知(页面会显示)。
    # 按文档限位算: 配置限位(如腰 ±8°)是主动收紧, 不是"贴文档限位".
    _lo = np.array([lo for lo, hi in limits_doc])
    _hi = np.array([hi for lo, hi in limits_doc])
    _jm = np.minimum(q - _lo, _hi - q)
    _jm_min = float(_jm.min())
    _n_limit = int((_jm.min(1) < 0.01).sum())

    if "t_wp" in data:
        times = np.asarray(data["t_wp"], dtype=float)
        if len(times) != len(q) or np.any(np.diff(times) <= 0):
            raise SystemExit("[plan2csv] trajectory.npz 的 t_wp 长度/单调性不合法")
        _t_src = "trajectory.npz:t_wp"
    else:
        times = np.arange(len(q), dtype=float) * a.dt
        _t_src = f"uniform:{a.dt:.3f}s/point"
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", *COLUMNS])
        for t, row in zip(times, q):
            w.writerow([f"{t:.6f}", *[f"{float(x):.6f}" for x in row]])

    summary = {
        "csv": a.out, "points": int(len(q)), "dt_s": a.dt,
        "duration_s": round(float(times[-1]), 3),
        "t_wp_source": _t_src,
        "dt_min_max_s": [round(float(np.min(np.diff(times))), 4),
                         round(float(np.max(np.diff(times))), 4)],
        "joint_clamped": 0,
        "joints_limit_over": joints_over,
        "joint_margin_min": round(_jm_min, 4),
        "joint_limit_points": _n_limit,
        "q_jumps_gt06": _jumps,
        "joint_min": [round(float(v), 4) for v in q.min(0)],
        "joint_max": [round(float(v), 4) for v in q.max(0)],
        "pelvis_m": ([round(float(pelvis.min()), 4), round(float(pelvis.max()), 4)]
                     if pelvis is not None and len(pelvis) else None),
        "band_width_m": meta.get("band_width"),
        "band_u": meta.get("uniform_stroke_u") or meta.get("stroke_u"),
        "row_heights": meta.get("row_heights"),
        "h_top": meta.get("h_top"),
        "posture": meta.get("posture"),
        "ik_fail": meta.get("ik_fail"),
        "stroke_ik_fail": meta.get("stroke_ik_fail"),
        "ik_fail_frac": round(_frac, 5),
        "ik_policy": ("relaxed" if a.max_ik_fail_frac > 0 else "strict"),
        "ik_fail_allowed_frac": a.max_ik_fail_frac,
        "ik_strict": meta.get("ik_strict"),
        "tilt_max_deg": meta.get("tilt_max_actual"),
        "row_angle_hist": meta.get("row_angle_hist"),
        "waist_yaw_range_deg": meta.get("waist_yaw_range_deg"),
        "joint_safe_rad": meta.get("joint_safe_rad"),
    }
    if a.summary:
        json.dump(summary, open(a.summary, "w", encoding="utf8"),
                  ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))
    if not math.isfinite(summary["duration_s"]):
        raise SystemExit("[plan2csv] 时长非法")


if __name__ == "__main__":
    main()
