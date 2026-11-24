#!/usr/bin/env bash
# 把 T3 任务注册挂到 vendored SuperMimic 的 tasks/__init__.py（幂等）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INIT="$ROOT/vendor/supermimic/src/supermimic/tasks/__init__.py"

if [ ! -f "$INIT" ]; then
  echo "找不到 $INIT；先确认 vendor/supermimic 完整"
  exit 1
fi

if grep -q "supermimic_t3.tasks.register" "$INIT"; then
  echo "已打过补丁，跳过"
else
  cat >> "$INIT" <<'EOF'

# T3 spray task (added by t3_spray_supermimic)
import supermimic_t3.tasks.register  # noqa: F401
EOF
  echo "已追加 import 到 $INIT"
fi

echo "提醒：运行时必须把包根目录放进 PYTHONPATH；setup/run_train.sh 已处理。"
