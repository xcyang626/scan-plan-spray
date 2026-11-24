#!/usr/bin/env bash
# 46: 单直线工艺测试 → 天工3 主机一键部署准备 (永不 --execute).
#
# 用法:
#   bash scripts/46_deploy_line_test.sh                     # 主用包 band_line145: 校验+状态报告
#   bash scripts/46_deploy_line_test.sh band --generate     # 追加: 生成动作+自检+预检
#   bash scripts/46_deploy_line_test.sh line145c|line08|all
#
# 前提(物理): 机器人站立 0.99、右臂在实测位 M、基座摆正; 喷涂机 SDK 已起
# (sprayer_sdk.service, ROS 域与部署一致)。--generate 会采集当前姿态, 手臂
# 不在 M 时 30_check 会 NO-GO(按提示摆回 M 或改用 --allow-approach)。
set -euo pipefail
HOST=nvidia@192.168.41.2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PLAN="${1:-band}"
GEN=0
[[ "${2:-}" == "--generate" ]] && GEN=1
case "$PLAN" in
  band)     BUNDLES=(band_line145_deploy_20261111) ;;
  line145c) BUNDLES=(line145c_deploy_20261111) ;;
  line08)   BUNDLES=(line08_deploy_20261111) ;;
  all)      BUNDLES=(band_line145_deploy_20261111 line145c_deploy_20261111 line08_deploy_20261111) ;;
  *) echo "用法: $0 [band|line145c|line08|all] [--generate]"; exit 2 ;;
esac
ROS_SRC='source /opt/ros/jazzy/setup.bash 2>/dev/null; source ~/xos/setup.bash 2>/dev/null'
ACTION=stand_waist3axis_right_arm_100_percent.json

echo "== [1/6] 本地哈希校验 =="
for b in "${BUNDLES[@]}"; do
  (cd "$ROOT/station/t3_runs/$b" && sha256sum -c SHA256SUMS --quiet) \
    && echo "  $b OK" || { echo "  $b 哈希不符, 中止"; exit 1; }
done

echo "== [2/6] 主机连通 =="
if ! timeout 12 ssh -o ConnectTimeout=8 -o BatchMode=yes "$HOST" "echo HOST_OK" 2>/dev/null; then
  echo "  主机 $HOST 不可达。机器人开机/联网后重跑本脚本。"
  echo "  本地包已就绪: station/t3_runs/{band_line145,line145c,line08}_deploy_20261111/"
  exit 1
fi

echo "== [3/6] 推送部署包 =="
for b in "${BUNDLES[@]}"; do
  scp -q -r "$ROOT/station/t3_runs/$b" "$HOST:~/tour_dome/"
  echo "  $b -> ~/tour_dome/$b"
done

echo "== [4/6] 主机侧: 补 pass-through make + 哈希校验 =="
ssh "$HOST" bash -s <<'REMOTE'
set -euo pipefail
for b in band_line145_deploy_20261111 line145c_deploy_20261111 line08_deploy_20261111; do
  d=~/tour_dome/$b
  [ -d "$d" ] || continue
  cd "$d"
  if [ ! -f make_live_100_action.py ]; then
    for src in ~/tour_dome/tiangong_external_friend_20261105 \
               ~/tour_dome/tiangong_hand_natural_refined_20261105; do
      if [ -f "$src/make_live_100_action.py" ]; then
        h=$(sha256sum "$src/make_live_100_action.py" | cut -c1-8)
        if [ "$h" = "541f4170" ] || [ "$h" = "d4bb517c" ]; then
          cp "$src/make_live_100_action.py" .
          echo "  $b: make_live 取自 $src ($h)"
          break
        fi
      fi
    done
  fi
  h=$(sha256sum make_live_100_action.py 2>/dev/null | cut -c1-8 || echo MISSING)
  [ "$h" = "541f4170" ] || [ "$h" = "d4bb517c" ] \
    || { echo "  $b: make_live 哈希 $h 不是 pass-through 版, 中止"; exit 1; }
  sha256sum -c SHA256SUMS --quiet && echo "  $b: 哈希全对 (make=$h)"
done
REMOTE

echo "== [5/6] 主机侧: 机器人/喷涂机 SDK 状态 (只读) =="
ssh "$HOST" bash -s <<REMOTE || true
$ROS_SRC
source /opt/sprayer_sdk/current/bin/env.sh 2>/dev/null
export ROS_DOMAIN_ID=\${ROS_DOMAIN_ID:-0}
echo "-- stand_status (应≈0.99) --"
timeout 5 ros2 topic echo /hric/robot/stand_status --once 2>/dev/null | head -8 || echo "  无消息(机器人未站立?)"
echo "-- stand_cmd_status (应=0.99; 全0时生成需 --stand-height-tolerance 1.0) --"
timeout 5 ros2 topic echo /hric/robot/stand_cmd_status --once 2>/dev/null | head -8 || echo "  无消息"
echo "-- /arm/cmd 冲突检查 (5s 无输出=patrol_agent 空闲, 可执行) --"
timeout 5 ros2 topic hz /arm/cmd 2>&1 | head -3 || true
echo "-- 喷涂机 SDK 服务 --"
timeout 8 ros2 service list 2>/dev/null | grep sprayer_sdk | head -6 || echo "  无 sprayer_sdk 服务 (SDK 未起?)"
timeout 20 /usr/bin/python3 ~/tour_dome/${BUNDLES[0]}/48_sprayer_sdk_test.py --status 2>&1 | head -8 || true
REMOTE

if [[ "$GEN" == 1 ]]; then
  echo "== [6/6] 生成动作 + 自检 + 预检 (机器人不动) =="
  for b in "${BUNDLES[@]}"; do
    ssh "$HOST" bash -s <<REMOTE
set -euo pipefail
$ROS_SRC
cd ~/tour_dome/$b
run=run_\$(date +%H%M)
echo "-- $b: make_live -> \$run --"
python3 make_live_100_action.py --trajectory-csv tiangong3_joint_trajectory_10.csv \
  --output-dir "\$run" --stand-height 0.99 --stand-height-tolerance 1.0
echo "-- 30_check (必须 GO) --"
python3 30_check_deploy_action.py "\$run/$ACTION"
echo "-- play --check-only --"
python3 play_stand_arm_json.py "\$run/$ACTION" --check-only
echo "-- $b 预检完成, 动作在 ~/tour_dome/$b/\$run --"
REMOTE
  done
else
  echo "== [6/6] 跳过生成 (加 --generate 执行) =="
fi

cat <<'EOF'

== 准备完成。实喷命令(人工确认后在主机跑, 脚本不会自动执行) ==
  # 终端先加载喷涂机 SDK 环境 (域与部署一致):
  source /opt/ros/jazzy/setup.bash
  source /opt/sprayer_sdk/current/bin/env.sh
  export ROS_DOMAIN_ID=0
  cd ~/tour_dome/<包名>
  # 干跑(机器人动, 喷涂命令只打印):
  python3 play_stand_arm_json.py <run>/<action>.json --execute \
    --spray-timeline spray_timeline.json --spray-backend sdk \
    --spray-on-cmds a_pump_start,b_pump_start \
    --spray-off-cmds a_pump_stop,b_pump_stop --spray-dry-run
  # 实喷(去掉 --spray-dry-run; 命令组按现场工艺改):
  python3 play_stand_arm_json.py <run>/<action>.json --execute \
    --spray-timeline spray_timeline.json --spray-backend sdk \
    --spray-on-cmds a_pump_start,b_pump_start \
    --spray-off-cmds a_pump_stop,b_pump_stop
  执行期间别碰遥控器/别触发巡逻任务; 急停在手边。
  播放器结束/中断自动 9.1 stop_all(全停+撤销控制权); 交还任务平台加
  --spray-deactivate-on-exit (9.2 停用并释放 PLC)。
EOF