#!/usr/bin/env bash
# 单遍执行：现场回位(66) -> 自检(30) -> 播放 + 喷涂机启停
#
# 用法:
#   ./run_one_pass.sh glue            # 胶水遍：只开 A/B，搅拌机/风机不启动
#   ./run_one_pass.sh paint           # 涂料遍：风机+搅拌机+A/B 全开
#   ./run_one_pass.sh paint --spray-dry-run   # 机器人照走，喷涂机不下命令（空跑）
#   ./run_one_pass.sh paint --check-only      # 只预检，不动机器人
#
# 喷涂时序（任务时间基准，66 回位段由播放器自动平移）：
#   胶水遍：第一行走线瞬间 9.70 s 开（液体，无需提前）
#   涂料遍：6.70 s 提前开（絮状物从搅拌机到喷头有约 3 s 输送延迟，9.70 s 到喷嘴）
#   两遍都在最后一行结束关喷（时刻见 spray_timeline_*.json，本弧线版 166.72 s）
set -eo pipefail
cd "$(dirname "$0")"

PASS="${1:-}"; shift || true
case "$PASS" in
  glue)
    TL=spray_timeline_glue.json
    ON_CMDS="a_pump_start,b_pump_start"
    OFF_CMDS="b_pump_stop,a_pump_stop"
    CLIENT="ik_wide_glue"
    ;;
  paint)
    TL=spray_timeline_paint.json
    ON_CMDS="fan_start,mixer_start,a_pump_start,b_pump_start"
    OFF_CMDS="b_pump_stop,a_pump_stop,mixer_stop,fan_stop"
    CLIENT="ik_wide_paint"
    ;;
  *)
    echo "用法: $0 glue|paint [播放器额外参数...]" >&2
    exit 2
    ;;
esac

ACTION="stand_waist3axis_live_100/stand_waist3axis_right_arm_100_percent.json"
OUT_DIR="stand_approach_${PASS}"
TASK_ACTION="${OUT_DIR}/$(basename "$ACTION")"

[ -f "$ACTION" ] || { echo "找不到 $ACTION" >&2; exit 1; }
[ -f "$TL" ] || { echo "找不到 $TL" >&2; exit 1; }

# 喷涂 SDK 环境（缺了会 import sprayer_interfaces 失败）
if [ -f /opt/sprayer_sdk/current/bin/env.sh ]; then
  # shellcheck disable=SC1091
  source /opt/sprayer_sdk/current/bin/env.sh
else
  echo "警告: /opt/sprayer_sdk/current/bin/env.sh 不存在，SDK 后端可能起不来" >&2
  # shellcheck disable=SC1091
  source /opt/ros/jazzy/setup.bash 2>/dev/null || true
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

echo "=== 喷${PASS}遍: ON=[$ON_CMDS] OFF=[$OFF_CMDS] timeline=$TL ==="
python3 66_prepend_pose_approach.py \
  --action "$ACTION" \
  --out-dir "$OUT_DIR" \
  --duration 20 --hold 1.0 \
  --save-capture "captured_before_${PASS}.json"
python3 30_check_deploy_action.py "$TASK_ACTION" --stand-height 0.85
# 30_check 默认 report-only（不加 --strict）；实机精度达不到规划值时只告警，不判 NO-GO。
python3 play_stand_arm_json.py "$TASK_ACTION" --execute \
  --spray-timeline "$TL" --spray-backend sdk \
  --spray-on-cmds "$ON_CMDS" --spray-off-cmds "$OFF_CMDS" \
  --spray-lease-s 60 --spray-client-name "$CLIENT" \
  --spray-deactivate-on-exit \
  --tracking-report-only --initial-report-only \
  --start-approach-s 0 "$@"
