#!/usr/bin/env bash
# 一键同步斜喷广域包到机器人主机
set -euo pipefail
DEST="${1:-}"
[ -n "$DEST" ] || { echo "用法: $0 nvidia@<IP>:~/tour_dome"; exit 2; }
RDIR="${DEST#*:}"
HOST="${DEST%%:*}"
cd "$(dirname "$0")"
rsync -a ik_wide.sh "$DEST/"
rsync -a colleague_base100_ik_wide_arc15_stand_t200_deploy_20261209 "$DEST/"
ssh "$HOST" "chmod +x $RDIR/ik_wide.sh $RDIR/colleague_base100_ik_wide_arc15_stand_t200_deploy_20261209/spray_stop_all.py $RDIR/colleague_base100_ik_wide_arc15_stand_t200_deploy_20261209/run_*.sh 2>/dev/null || true"
echo "同步完成: $DEST"
echo "下一步: ssh ${HOST} ; cd ${RDIR} ; ./ik_wide.sh probe"
