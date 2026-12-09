#!/usr/bin/env bash
# 实喷两遍：先胶水，后涂料。中间不等待人工确认、不重跑 66/30（2026-11-26 定稿）。
#   第 1 遍（胶水）：66 现场回位 -> 30 自检 -> 播放 + 只开 A/B
#   第 2 遍（涂料）：直接播原始任务动作（首帧=收臂站姿，与胶水遍末帧一致），
#                    涂料提前 3 s（6.7 s）开泵，补偿絮状物输送延迟；不再重做 66/30，避免胶水干等。
#   跟踪精度限制器两遍都关闭（只告警不中断）；起步只靠 66 的 20 s min-jerk。
set -eo pipefail
cd "$(dirname "$0")"

ACTION_RAW="stand_waist3axis_live_100/stand_waist3axis_right_arm_100_percent.json"
[ -f "$ACTION_RAW" ] || { echo "找不到 $ACTION_RAW" >&2; exit 1; }

echo "====== 第 1/2 遍：胶水（只开 A/B）======"
./run_one_pass.sh glue "$@"

echo
echo "====== 第 2/2 遍：涂料（立即开始，不等待、不重做 66）======"
source /opt/ros/jazzy/setup.bash
if [ -f /opt/sprayer_sdk/current/bin/env.sh ]; then
  # shellcheck disable=SC1091
  source /opt/sprayer_sdk/current/bin/env.sh
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
exec python3 play_stand_arm_json.py "$ACTION_RAW" --execute \
  --spray-timeline spray_timeline_paint.json --spray-backend sdk \
  --spray-on-cmds fan_start,mixer_start,a_pump_start,b_pump_start \
  --spray-off-cmds b_pump_stop,a_pump_stop,mixer_stop,fan_stop \
  --spray-lease-s 60 --spray-client-name ik_wide_paint \
  --spray-deactivate-on-exit \
  --tracking-report-only --initial-report-only \
  --start-approach-s 3 --start-approach-peak 0.25 --start-approach-max-s 8 "$@"
