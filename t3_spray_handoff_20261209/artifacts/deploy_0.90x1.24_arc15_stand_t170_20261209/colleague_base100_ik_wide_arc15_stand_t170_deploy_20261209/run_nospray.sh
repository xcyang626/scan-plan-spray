#!/usr/bin/env bash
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
