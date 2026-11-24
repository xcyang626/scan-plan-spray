#!/usr/bin/env bash
# 拉取官方 SuperMimic / mjlab_research（包内已有 supermimic 快照，通常只缺 mjlab_research）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/vendor"

if [ ! -d mjlab_research ]; then
  echo "clone mjlab_research ..."
  git clone --depth 1 https://github.com/HybridRobotics/mjlab_research.git
else
  echo "mjlab_research 已存在，跳过"
fi

if [ ! -d supermimic ]; then
  echo "clone supermimic ..."
  git clone --depth 1 https://github.com/HybridRobotics/supermimic.git
else
  echo "supermimic 已存在（包内快照），跳过"
fi

echo "== commit =="
git -C mjlab_research rev-parse HEAD 2>/dev/null || true
git -C supermimic rev-parse HEAD 2>/dev/null || true
