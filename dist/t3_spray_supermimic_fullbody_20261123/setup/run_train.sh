#!/usr/bin/env bash
# 训练入口：包根目录进 PYTHONPATH，调官方 SuperMimic train.py。
# 用法：
#   bash setup/run_train.sh SuperMimic-Spray-T3 --num-envs 512 \
#     --motion-file motion_lib/pilot/plan_baseline.npz \
#     --runner.max-iterations 30000
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
cd "$ROOT/vendor/supermimic"
exec uv run python src/supermimic/scripts/train.py "$@"
