#!/usr/bin/env bash
# 天工3 · base-1.0 m · 斜喷广域 0.90x1.24 m（15 行 / 8cm / 半圆弧 / 站立起步）· 统一起始器（2026-12-09）
#   ./ik_wide.sh [wide] probe|check|dry|nospray|paint|glue|two
set -eo pipefail
MODE="${1:-paint}"
case "$MODE" in wide) MODE="${2:-paint}"; shift 2 || true;; *) shift || true;; esac
DIR="colleague_base100_ik_wide_arc15_stand_t150_deploy_20261209"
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
