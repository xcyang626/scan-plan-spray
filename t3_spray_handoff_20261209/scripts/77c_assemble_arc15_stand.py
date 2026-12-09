# -*- coding: utf-8 -*-
"""Assemble the arc-turn wide (0.90x1.04 m, 13 rows @ 8 cm) deploy package.

Side-branch of 77_assemble_tall.py: same source files / action builder /
timeline layout, but the trajectory is 52b (semicircular row turns, arc speed
2.4x the slower adjacent row) and the README documents 13 rows at 8 cm.
67/77 remain the straight-turn 0.80/1.04 m assemblers.
"""
import argparse
import json
import numpy as np
import os
import shutil
import subprocess
import sys

SRC_FILES = [
    "66_prepend_pose_approach.py", "30_check_deploy_action.py", "action_math.py",
    "play_stand_arm_json.py", "make_stand_arm_100_action.py", "sprayer_sdk_ctl.py",
    "spray_modbus.py", "spray_stop_all.py", "make_spray_timeline_single.py",
    "initial_pose_M.json", "run_one_pass.sh", "run_glue.sh", "run_paint.sh",
    "run_two_pass.sh",
]

IK_SH = r"""#!/usr/bin/env bash
# 天工3 · base-1.0 m · 斜喷广域 0.90x1.24 m（15 行 / 8cm / 半圆弧 / 站立起步）· 统一起始器（2026-12-09）
#   ./ik_wide.sh [wide] probe|check|dry|nospray|paint|glue|two
set -eo pipefail
MODE="${1:-paint}"
case "$MODE" in wide) MODE="${2:-paint}"; shift 2 || true;; *) shift || true;; esac
DIR="__NAME__"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -d "$ROOT/$DIR" ] || { echo "找不到 $ROOT/$DIR" >&2; exit 1; }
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
s = SprayerClient("base100_ik_wide_probe", timeout=3.0)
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
      --stand-height 0.99
    ;;
  dry) exec ./run_paint.sh --spray-dry-run "$@" ;;
  nospray) exec ./run_nospray.sh "$@" ;;
  paint|spray) exec ./run_paint.sh "$@" ;;
  glue) exec ./run_glue.sh "$@" ;;
  two) exec ./run_two_pass.sh "$@" ;;
  *) echo "模式只支持 probe / check / dry / nospray / paint / glue / two（当前 $MODE）" >&2; exit 2 ;;
esac
"""

NOP_SPRAY = r"""#!/usr/bin/env bash
# 空喷策略: 机器人按动作走, 完全不启动喷涂机.
# 不加载 spray timeline, 不 import/连接 sprayer SDK 或 Modbus, 不下任何喷涂命令.
set -eo pipefail
cd "$(dirname "$0")"
ACTION="stand_waist3axis_live_100/stand_waist3axis_right_arm_100_percent.json"
OUT_DIR="stand_approach_nospray"
TASK_ACTION="${OUT_DIR}/$(basename "$ACTION")"
[ -f "$ACTION" ] || { echo "找不到 $ACTION" >&2; exit 1; }
source /opt/ros/jazzy/setup.bash 2>/dev/null || true
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
echo "=== 空喷: 机器人动作, 喷涂机不下任何命令 ==="
python3 66_prepend_pose_approach.py \
  --action "$ACTION" \
  --out-dir "$OUT_DIR" \
  --duration 20 --hold 1.0 \
  --save-capture captured_before_nospray.json
python3 30_check_deploy_action.py "$TASK_ACTION" --stand-height 0.99
python3 play_stand_arm_json.py "$TASK_ACTION" --execute \
  --tracking-report-only --initial-report-only \
  --start-approach-s 0 "$@"
"""

SYNC_SH = r"""#!/usr/bin/env bash
# 一键同步斜喷广域包到机器人主机
set -euo pipefail
DEST="${1:-}"
[ -n "$DEST" ] || { echo "用法: $0 nvidia@<IP>:~/tour_dome"; exit 2; }
RDIR="${DEST#*:}"
HOST="${DEST%%:*}"
cd "$(dirname "$0")"
rsync -a ik_wide.sh "$DEST/"
rsync -a __NAME__ "$DEST/"
ssh "$HOST" "chmod +x $RDIR/ik_wide.sh $RDIR/__NAME__/spray_stop_all.py $RDIR/__NAME__/run_*.sh 2>/dev/null || true"
echo "同步完成: $DEST"
echo "下一步: ssh ${HOST} ; cd ${RDIR} ; ./ik_wide.sh probe"
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-pkg", required=True)
    ap.add_argument("--new-csv", required=True)
    ap.add_argument("--timing", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--name", default="colleague_base100_ik_wide_arc15_stand_deploy_20261209")
    a = ap.parse_args()
    name = a.name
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
    for f in ("run_one_pass.sh", "run_glue.sh", "run_paint.sh", "run_two_pass.sh",
              "spray_stop_all.py"):
        p = os.path.join(var, f)
        if os.path.exists(p):
            os.chmod(p, 0o755)
    timing = json.load(open(a.timing))
    met = json.load(open(a.metrics))
    on, off = timing["spray_window_s"]
    dur = timing["duration_s"]
    glue = dict(source="wide IK T=%.1fs lead=0" % timing["spray_s"],
                duration_s=dur, time_base="action.json:step.time_s",
                mode="single_continuous", lead_s=0.0, off_lag_s=0.0,
                stroke_window_s=[on, off], intervals=[[on, off]],
                events=[dict(t=on, state=1), dict(t=off, state=0)])
    # 涂料是絮状物，从搅拌机到喷头有输送延迟：涂料遍提前 3 s 开泵（6.7 s），
    # 让物料在 9.7 s 第一行走线时刚好到达喷嘴。胶水遍仍是 9.7 s 开（液体，无需提前）。
    # 注意 MuJoCo 沉积模型假设“开泵即出料”，所以 lead=3 的图会把输送段也当成涂料，
    # 行内 max-min 偏大；实际那 3 s 是管路预充/排空，不是有效涂料。
    lead = 3.0
    paint = dict(glue)
    paint["source"] = "wide IK T=%.1fs lead=%.1f (flocculent transport)" % (timing["spray_s"], lead)
    paint["lead_s"] = lead
    paint["intervals"] = [[on - lead, off]]
    paint["events"] = [dict(t=on - lead, state=1), dict(t=off, state=0)]
    json.dump(glue, open(os.path.join(var, "spray_timeline_glue.json"), "w"), indent=1)
    json.dump(paint, open(os.path.join(var, "spray_timeline_paint.json"), "w"), indent=1)

    cmd = [a.python, "make_stand_arm_100_action.py",
           "--trajectory-csv", "tiangong3_joint_trajectory_10.csv",
           "--arm-pose-json", "initial_pose_M.json",
           "--initial-stand-yaw", "0", "--initial-stand-roll", "0",
           "--initial-stand-pitch", "0", "--work-stand-height", "0.99",
           "--output-dir", "stand_waist3axis_live_100", "--pass-through"]
    subprocess.run(cmd, cwd=var, check=True)
    # standing plans: run_one_pass's 30_check must use the 0.99 planning base
    p = os.path.join(var, "run_one_pass.sh")
    if os.path.exists(p):
        s = open(p).read().replace("--stand-height 0.85", "--stand-height 0.99")
        open(p, "w").write(s)
    nop = os.path.join(var, "run_nospray.sh")
    with open(nop, "w") as f:
        f.write(NOP_SPRAY)
    os.chmod(nop, 0o755)
    # copy deposition assets
    for f in ("wide_deposition.png", "still.png", "gun_closeup.png", "wide_metrics.json"):
        s = os.path.join(os.path.dirname(a.metrics), f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(var, f))

    rt = timing["row_times_s"]; rv = timing["row_speeds_cm_s"]
    mrel = (np.array([r["mean"] for r in met["rows"]]) / np.mean([r["mean"] for r in met["rows"]])).round(3)
    rd = mrel.tolist(); row_dose_max_min = float(mrel.max() / mrel.min())
    timing["row_dose_rel"] = rd; timing["row_dose_max_min"] = row_dose_max_min
    rows = "\n".join(f"| {i} | {rt[i]:.2f} | {rv[i]:.2f} | {rd[i]:.3f} |" for i in range(len(rt)))
    rowcv = [r["cv"] for r in met["rows"]]
    rowmm = [r["minmax"] for r in met["rows"]]
    readme = f"""# 天工3 · base-1.0 m · 斜喷广域 0.90×1.24 m（15 行 / 8 cm / 半圆弧 / 站立起步）· IK 重建（2026-12-09）

## 0. 口径

- **站位 1.0 m**，喷距 **0.43 m（沿喷轴）**，斜喷 **α≥60°**（倾斜幅度按新面板重定标，
  最远角 30°，即 α 60–90°）；倾斜场为线性，面板中心不翻转方向。
- **墙面目标 0.90×1.24 m**：y −0.70…+0.20，z 0.58…1.82。
  喷嘴扫掠 0.86×1.12 m：y −0.68…+0.18（含弧顶），z 1.76…0.64。
- 15 行，行距 0.080 m；换行是半径 4 cm 的半圆弧（与两行相切、向带外凸）。
- 喷涂 **{timing['spray_s']:.1f} s**（{on:.1f}–{off:.1f}），任务 **{dur:.1f} s**；
  50 Hz / {timing['frames']} 帧。
- 首/末帧 folded pose，**站高 0.99（站立起步）**，逐行蹲到 0.695；与 7 行包同一套
  66/30/播放器/喷涂机脚本。
- 行内恒速、弧段峰值 2.0× 相邻较慢行速（≥2×）；等剂量重定时把弧段剂量也算进去。

## 1. 为什么这样做

- 7 行包（0.565×0.60 面板）的喷嘴扫掠只有 0.35×0.415 m，MuJoCo 沉积的平整平台也
  只有这么大；用户要求把**墙上喷涂范围扩大**。
- 站位 1.0 m + 喷距 0.43 m + 斜喷（α≥60°）时，喷嘴不必贴到面板边缘：枪轴从面板中心
  向外倾斜，喷嘴更靠身体中线，墙面落点被斜喷足迹向外拉长，可达范围显著变大。
- 可达性扫描（0.1 m 网格、α=60°、腰 ±60°/roll-pitch ±10°）显示墙面可达约
  1.2 m 宽；**站立起步把顶行从 1.56 抬到 1.76 m**（骨盆 0.99），底部仍逐行蹲到
  0.695 m；15 行 × 8 cm 验证 0 失败点（右边缘肩 roll 用到 0.300 扩展限位）；
  本包取 **0.90×1.24 m** 作为留余量的目标面板（比 1.04 m 版 +19%）。

## 2. 轨迹

- **喷枪模型**：腕系喷嘴点 **(−0.075, 0, −0.14)** = 腕心下方 **14.0 cm**（枪轴中心/枪口，
  杯底 11.6 cm + 枪管 2.4 cm）、向后 7.5 cm（旧枪，用户 2026-12-02 确认）；喷雾轴 −z。
- 每行：墙面 y 直线、z 常数；枪轴用**线性倾斜场**
  a = normalize(1, K(y−y_c), K(z−z_c))（面板中心不翻转方向，避免腕 roll 加速度尖点）；
  新面板中心 z=1.20，最远角 30°（α≥60°）；喷嘴点 = 墙面点 − a×0.43。
- 每行恒速直扫；行末用半径 4 cm 的半圆弧接到下一行（圆心在两行中间、向带外凸，
  与两行相切），弧段峰值速度 2.0× 相邻较慢行速（≥2×），弧段用时约 0.9–1.6 s（随喷涂时长档变化）。
- IK：腰 3 + 右臂 7 共 10 DoF，位置+喷轴主任务、枪身滚转次任务；腰 roll/pitch ±10°、
  yaw ±60°，肩 roll ≤0.30（URDF 标称 0.192，原 7 行包已用到 0.233）。

## 2.1 行内等沉积重定时（含弧段剂量）

| 行 | 行时长 (s) | 行速 (cm/s) | 行中心相对剂量 |
|---:|---:|---:|---:|
{rows}

行间剂量 max/min = **{timing['row_dose_max_min']:.3f}**；行内（内缩 6 cm）
CV {min(rowcv):.3f}–{max(rowcv):.3f}，(max-min)/mean {min(rowmm):.3f}–{max(rowmm):.3f}。
弧段峰值 2.0× 相邻较慢行速（≥2×），弧段用时约 0.9–1.6 s（随喷涂时长档变化）。
关节峰值 **{timing['vmax']:.3f} rad/s / {timing['amax']:.2f} rad/s²**。

## 2.2 起步/结束段（防震荡）

- **0–{timing.get('start_hold_s',2.0):.1f} s**：停在收臂站姿（stand 0.99，站立），等站立/手臂控制器稳定；
- {timing.get('start_hold_s',2.0):.1f}–{on:.1f} s：min-jerk 接近到第一行；
- {on:.1f}–{off:.1f} s：喷涂；
- {off:.1f}–{off + timing.get('pre_retract_hold_s',1.0):.1f} s：末行关喷后停
  {timing.get('pre_retract_hold_s',1.0):.1f} s；
- 然后 min-jerk 收臂回站姿，再保持 **{timing.get('end_hold_s',8.0):.1f} s**。
- 这之前 `run_one_pass.sh` 还会先跑 **66 回位段**（实测姿态 → 收臂站姿，20 s min-jerk，
  hold 1 s），所以“开机 → 初始位”不会直接跳，起喷前也有 2 s 站姿静止。
- 66 会校验实测站姿：若开机瞬间 `stand_status` 高度为 0/异常，则回位起点改用动作首帧，
  避免生成 0→站立高度的大幅蹲/站（这是实机起步震荡的常见来源）。
- 播放器对 66 回位段显式加 `--start-approach-s 0`，不再叠加播放器自带的 3–8 s 起步过渡；
  跟踪/首帧精度限制器默认关闭（`--tracking-report-only --initial-report-only`，只告警不中断）。
- 两遍喷涂：第一遍胶水（只开 A/B 泵阀，9.7 s 开），第二遍涂料（风机+搅拌机+A/B，
  **提前 3 s 即 6.7 s 开泵**），补偿絮状物从搅拌机到喷头的输送时间；第二遍不重跑 66/30。
  MuJoCo 沉积模型假设“开泵即出料”，lead=3 的图会把输送段也算成涂料；实际这 3 s
  是管路预充/排空，涂料在 9.7 s 第一行走线时才到喷嘴。
  若现场首行偏薄/偏厚，直接调 `spray_timeline_paint.json` 的 `lead_s`。

## 3. MuJoCo 沉积验证

- 模型：斜喷足迹（椭圆长轴 1/cosθ）+ 通量 cosθ/d²；D95 0.111 m @0.43 m。
- 面板 0.90×1.24 m：CV **{met['panel']['cv']:.3f}**，内缩 4 cm CV **{met['panel']['cv_inner']:.3f}**。
- 行中心 CV {min(rowcv):.3f}–{max(rowcv):.3f}；行间 {timing['row_dose_rel']}，
  max/min {timing['row_dose_max_min']:.3f}。
- 图：`wide_deposition.png`（剂量图 + 垂直/行内剖面）。

## 4. 注意

- 肩 roll 到 0.30（URDF 标称 0.192）；腰 roll/pitch ±10°（原 7 行包为 0）。
  第一次现场务必 `./ik_wide.sh check` + `dry`，确认肩/腰方向与限位。
- 喷涂时间从 70 s 延长到 {timing['spray_s']:.1f} s（面积约 3.29 倍），喷涂机时间轴已同步。
- `--execute` 由现场发起；物理急停优先。

## 5. 快速开始

```bash
./sync_ik_wide.sh nvidia@<IP>:~/tour_dome
ssh nvidia@<IP>; cd ~/tour_dome
./ik_wide.sh probe
./ik_wide.sh check
./ik_wide.sh nospray   # 空喷: 只动机器人, 完全不启动喷涂机
./ik_wide.sh dry
./ik_wide.sh glue
./ik_wide.sh paint
./ik_wide.sh two
```
"""
    with open(os.path.join(out_root, "README.md"), "w") as f:
        f.write(readme)
    with open(os.path.join(var, "README.md"), "w") as f:
        f.write(readme)
    with open(os.path.join(out_root, "ik_wide.sh"), "w") as f:
        f.write(IK_SH.replace("__NAME__", name))
    with open(os.path.join(out_root, "sync_ik_wide.sh"), "w") as f:
        f.write(SYNC_SH.replace("__NAME__", name))
    os.chmod(os.path.join(out_root, "ik_wide.sh"), 0o755)
    os.chmod(os.path.join(out_root, "sync_ik_wide.sh"), 0o755)
    print("[assemble] out:", out_root)


if __name__ == "__main__":
    main()
