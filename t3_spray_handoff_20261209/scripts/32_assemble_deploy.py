# -*- coding: utf-8 -*-
"""Assemble a deploy package around the rebuilt IK trajectory."""
import argparse
import json
import os
import shutil
import subprocess
import sys

SRC_FILES = [
    "66_prepend_pose_approach.py", "30_check_deploy_action.py", "action_math.py",
    "play_stand_arm_json.py", "make_stand_arm_100_action.py", "sprayer_sdk_ctl.py",
    "spray_modbus.py", "spray_stop_all.py", "make_spray_timeline_single.py",
    "spray_timeline_glue.json", "spray_timeline_paint.json", "initial_pose_M.json",
    "run_one_pass.sh", "run_glue.sh", "run_paint.sh", "run_two_pass.sh",
    "preflight_30_check.txt",
]

IK_SH = r"""#!/usr/bin/env bash
# 天工3 · base-1.0 m · IK 重建 7 行 · 统一起始器（2026-12-02）
#   ./ik.sh [70] probe|check|dry|paint|glue|two
#   额外参数原样透传给播放器/脚本，例如 ./ik.sh 70 paint --spray-dry-run
set -eo pipefail
T="${1:-70}"
MODE="${2:-paint}"
shift $(( $# < 2 ? $# : 2 ))

DIR="colleague_base100_ik_T${T}_deploy_20261202"
if [ ! -d "$DIR" ]; then
  echo "没有 T=${T}s 的 IK 部署包（$DIR）。当前只提供 T=70。" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT/$DIR"

source /opt/ros/jazzy/setup.bash 2>/dev/null || true
if [ -f /opt/sprayer_sdk/current/bin/env.sh ]; then
  # shellcheck disable=SC1091
  source /opt/sprayer_sdk/current/bin/env.sh
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

case "$MODE" in
  probe)
    echo -n "PLC 192.168.2.1: "
    ping -c1 -W1 192.168.2.1 >/dev/null 2>&1 && echo OK || echo FAIL
    timeout 12s python3 - <<'PY'
from sprayer_client import SprayerClient
import json
s = SprayerClient("base100_ik_probe", timeout=3.0)
try:
    print(json.dumps(s.status(), ensure_ascii=False))
finally:
    s.close()
PY
    exit $?
    ;;
  check)
    exec python3 30_check_deploy_action.py \
      stand_waist3axis_live_100/stand_waist3axis_right_arm_100_percent.json \
      --stand-height 0.85
    ;;
  dry) exec ./run_paint.sh --spray-dry-run "$@" ;;
  paint|spray) exec ./run_paint.sh "$@" ;;
  glue) exec ./run_glue.sh "$@" ;;
  two) exec ./run_two_pass.sh "$@" ;;
  *) echo "模式只支持 probe / check / dry / paint / glue / two（当前 $MODE）" >&2; exit 2 ;;
esac
"""

SYNC_SH = r"""#!/usr/bin/env bash
# 一键同步 IK 重建包到机器人主机
#   ./sync_ik.sh nvidia@172.20.10.11:~/tour_dome
set -euo pipefail
DEST="${1:-}"
[ -n "$DEST" ] || { echo "用法: $0 nvidia@<IP>:~/tour_dome"; exit 2; }
RDIR="${DEST#*:}"
[ "$RDIR" != "$DEST" ] || { echo "目标要写成 user@host:/path"; exit 2; }
HOST="${DEST%%:*}"
cd "$(dirname "$0")"
rsync -a ik.sh "$DEST/"
rsync -a colleague_base100_ik_T70_deploy_20261202 "$DEST/"
ssh "$HOST" "chmod +x $RDIR/ik.sh $RDIR/colleague_base100_ik_T70_deploy_20261202/spray_stop_all.py $RDIR/colleague_base100_ik_T70_deploy_20261202/run_*.sh 2>/dev/null || true"
echo "同步完成: $DEST"
echo "下一步: ssh ${HOST} ; cd ${RDIR} ; ./ik.sh 70 probe"
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-pkg", required=True)
    ap.add_argument("--new-csv", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--compare", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    name = "colleague_base100_ik_T70_deploy_20261202"
    out_root = os.path.abspath(a.out_root)
    var = os.path.join(out_root, name)
    os.makedirs(out_root, exist_ok=True)
    if os.path.isdir(var):
        shutil.rmtree(var)
    os.makedirs(os.path.join(var, "stand_waist3axis_live_100"), exist_ok=True)
    for f in SRC_FILES:
        s = os.path.join(a.src_pkg, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(var, f))
    shutil.copy2(a.new_csv, os.path.join(var, "tiangong3_joint_trajectory_10.csv"))
    os.chmod(os.path.join(var, "run_one_pass.sh"), 0o755)
    os.chmod(os.path.join(var, "run_glue.sh"), 0o755)
    os.chmod(os.path.join(var, "run_paint.sh"), 0o755)
    os.chmod(os.path.join(var, "run_two_pass.sh"), 0o755)
    os.chmod(os.path.join(var, "spray_stop_all.py"), 0o755)

    cmd = [a.python, "make_stand_arm_100_action.py",
           "--trajectory-csv", "tiangong3_joint_trajectory_10.csv",
           "--arm-pose-json", "initial_pose_M.json",
           "--initial-stand-yaw", "0", "--initial-stand-roll", "0",
           "--initial-stand-pitch", "0",
           "--work-stand-height", "0.85",
           "--output-dir", "stand_waist3axis_live_100",
           "--pass-through"]
    print("[assemble] " + " ".join(cmd))
    subprocess.run(cmd, cwd=var, check=True)

    with open(a.validation) as f:
        val = json.load(f)
    with open(a.compare) as f:
        cmp_ = json.load(f)
    o, n = cmp_["original"], cmp_["rebuilt"]
    dep = val.get("deposition", {})
    row_t = val.get("row_times_s", [])
    row_v = val.get("row_speeds_cm_s", [])
    row_d = dep.get("row_dose_rel", [])
    timing_rows = "\n".join(
        f"| {i} | {row_t[i]:.2f} | {row_v[i]:.2f} | {row_d[i]:.3f} |"
        for i in range(min(len(row_t), len(row_v), len(row_d))))
    row_cv = [r["cv"] for r in dep.get("rows", [])] or [0.0]
    row_minmax = [r["minmax"] for r in dep.get("rows", [])] or [0.0]
    row_dose_max_min = dep.get("row_dose_max_min", 1.0)
    panel_cv = dep.get("panel_cv", 0.0)

    def rowtab(m):
        lines = []
        for r in m["rows"]:
            lines.append(
                f"| {r['i']} | {r['z_mean']:.3f} | {r['z_ptp_mm']:.1f} | "
                f"{r['z_slope_mm_per_m']:+.0f} | {r['x_ptp_mm']:.1f} | "
                f"{r['axis_mean_deg']:.1f}/{r['axis_max_deg']:.1f} |")
        return "\n".join(lines)

    readme = f"""# 天工3 · base-1.0 m · IK 重建 7 行 · 喷涂 70 s（2026-12-02）

在 `colleague_base100_s10_T70_deploy_20261126` 基础上重建：**包络、站高、时序、喷距/喷轴、
喷涂机启停全部沿用**；只把“遥操关节轨迹”换成“笛卡尔直线 + 真机 URDF 6D IK”。

## 0. 为什么重建

- 原包的 7 行在真机 URDF 下实测：行内 z 起伏 **17–49 mm**、x 起伏 **39–50 mm**、
  行倾斜 **5–12°**、喷轴偏离法向 **7–27°**，换行 0.5–1.2 s 不规则拐角；
  关节加速度峰值 **8.4 rad/s²**、jerk RMS 6.4、速度符号翻转合计 972 次——肉眼看就是抖/歪。
- 原包 README 的 56.5×60 cm 是**喷幅覆盖后的面板**；喷嘴扫掠包络实际是
  0.35 m 宽 × 0.415 m 高（喷幅 D95≈0.111 m：0.35+2×0.111≈0.57 m，0.415+2×0.111≈0.64 m）。
  所以重建保持实测扫掠包络，不放大到 0.565×0.60（放大会喷到面板外）。
- 行距：原包标称 10 cm，实测 7 行落在 0.415 m 内（平均 6.9 cm）；重建统一为 6.92 cm。

## 1. 重建口径（与原件一致）

| 项 | 值 |
|---|---|
| 基座距墙 | 1.0 m |
| 喷距 | x=0.590→0.615 m（墙 x=1.0 → 0.410→0.385 m；原件实测 0.383–0.413） |
| 行数 / 行距 | 7 行 / 0.0692 m |
| 扫掠包络 | y −0.490→−0.140 m（0.350 m），z 1.385→0.970 m（0.415 m） |
| 站高 | 逐行 0.848 / 0.836 / 0.798 / 0.771 / 0.745 / 0.707 / 0.695 m |
| 时序 | 0–7.7 接近，7.7–77.7 喷涂 70 s，77.7–85.0 收臂，85–90 站立 |
| 喷涂 | 胶水 7.7 开 / 77.7 关；涂料 4.7 开 / 77.7 关（时间轴原样） |
| 首/末帧 | 臂 [0.35,−0.18,0,−0.87,0,0,0]，腰 0，站高 0.85 |
| 频率 | 50 Hz，4501 帧 / 90.000 s |

## 2. 轨迹生成

- 每行：x 常数、z 常数、喷轴 +x、枪身横轴 +z（枪口朝墙、枪身竖直）。
- 行内：S 曲线平滑起停（起停时间随行时长等比缩放），行速按下表分配（2.9–4.6 cm/s），
  总喷涂时间仍为 70 s；行间按沉积模型做了等剂量重定时。
- 换行：1.0 s 最小 jerk 下降 0.0692 m，y 向 12 mm 平滑外凸（首末速度为 0），不甩枪。
- IK：腰 3 + 右臂 7 共 10 DoF，阻尼最小二乘；位置+喷轴为主任务、枪身滚转为次任务；
  逐帧热启动；腰 roll/pitch ±10°、yaw ±60°，其余关节按 URDF。
- 输出前 7 点 Savitzky–Golay 平滑（只作用于喷涂段），再 FK 复核。

## 2.1 行内等沉积重定时（v3）

| 行 | 行时长 (s) | 行速 (cm/s) | 行中心相对剂量 |
|---:|---:|---:|---:|
{timing_rows}

行间剂量 max/min = **{row_dose_max_min:.3f}**（均分时间为 1.38）；行内（内缩 6 cm）
CV {min(row_cv):.3f}–{max(row_cv):.3f}，行内 (max-min)/mean {min(row_minmax):.3f}–{max(row_minmax):.3f}。

## 3. 验证（重建 vs 原件）

IK 复核：位置最大 **{val['path']['max_pos_err_mm']:.3f} mm**（v3 重定时重采样误差）、
喷轴最大 **{val['path']['max_axis_deg']:.3f}°**；关节峰值
**{val['joints']['vmax_rad_s']:.3f} rad/s / {val['joints']['amax_rad_s2']:.2f} rad/s²**
（部署门 0.8 / 16）。

| 行 | z (m) | 原件 z 起伏 (mm) | 原件 z 斜率 (mm/m) | 原件 x 起伏 (mm) | 原件喷轴 mean/max (°) |
|---|---|---|---|---|---|
{rowtab(o)}

| 行 | z (m) | 重建 z 起伏 (mm) | 重建 z 斜率 (mm/m) | 重建 x 起伏 (mm) | 重建喷轴 mean/max (°) |
|---|---|---|---|---|---|
{rowtab(n)}

整体高频残差（关节 mrad / 喷嘴 mm）：

| 指标 | 原件 | 重建 |
|---|---|---|
| 关节 HF 残差 max | {max(o['hf_joint_mrad']):.2f} mrad | {max(n['hf_joint_mrad']):.2f} mrad |
| 喷嘴 HF 残差 max | {max(o['hf_nozzle_mm']):.2f} mm | {max(n['hf_nozzle_mm']):.2f} mm |
| 关节 jerk RMS | {o['jerk_rms']:.1f} | {n['jerk_rms']:.1f} |
| 速度符号翻转 | {sum(o['sign_flips'])} | {sum(n['sign_flips'])} |

## 3.1 MuJoCo 沉积验证

- 模型：喷嘴 → 墙面 x=1.0，2D 高斯（D95 半径 0.111 m，σ=45.3 mm），通量 ∝ 1/d²。
- 行间相对剂量 {dep.get('row_dose_rel', [])}，max/min {row_dose_max_min:.3f}。
- 行中心（内缩 6 cm）CV {min(row_cv):.3f}–{max(row_cv):.3f}。
- 面板 0.565×0.60 m 的 CV {panel_cv:.3f} 主要来自喷幅在面板四边的高斯衰减；
  中央平台平整，没有条纹/波浪。
- 图：`deposition_heatmap.png`（剂量图 + 垂直/行内剖面）、`still_t43.png`（MuJoCo 3D）。

## 4. 注意

- 肩 roll 在部分行到 **+0.25 rad**；URDF 标称上限 +0.192，原件本身已用到 +0.233。
  腰 roll/pitch 到 **±0.175 rad（10°）**（原件为 0）；腰 yaw −0.169…+0.124 rad（原件 −0.101…+0.085）。
  现场第一次跑请先 `./ik.sh 70 check` + `dry`，确认肩部/腰部无异响或限位报警。
- 喷距按原件实测的 0.385–0.410 m（x 0.590→0.615）；原件标称 0.43 m，重建没有强行拉到 0.43，
  因为 0.43（x=0.57）会让第 4 行肩 roll 更贴限位、直线度变差。
- 喷涂机、ROS 前置、两遍流程、停止逻辑与原包完全相同（见 `run_*.sh` 和原 README）。
- `--execute` 由现场发起；物理急停优先。

## 5. 快速开始

```bash
./sync_ik.sh nvidia@<IP>:~/tour_dome
ssh nvidia@<IP>; cd ~/tour_dome
./ik.sh 70 probe
./ik.sh 70 check
./ik.sh 70 dry
./ik.sh 70 glue
./ik.sh 70 paint
./ik.sh 70 two
```
"""
    with open(os.path.join(out_root, "README.md"), "w") as f:
        f.write(readme)
    with open(os.path.join(var, "README.md"), "w") as f:
        f.write(readme)
    with open(os.path.join(out_root, "ik.sh"), "w") as f:
        f.write(IK_SH)
    with open(os.path.join(out_root, "sync_ik.sh"), "w") as f:
        f.write(SYNC_SH)
    os.chmod(os.path.join(out_root, "ik.sh"), 0o755)
    os.chmod(os.path.join(out_root, "sync_ik.sh"), 0o755)
    print("[assemble] out:", out_root)


if __name__ == "__main__":
    main()
