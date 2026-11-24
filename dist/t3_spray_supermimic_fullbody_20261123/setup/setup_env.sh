#!/usr/bin/env bash
# 目标机环境准备：uv + vendored SuperMimic + mjlab_research。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== 1) 检查 uv =="
if ! command -v uv >/dev/null 2>&1; then
  echo "未找到 uv。安装："
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo "或从另一台机器拷贝 ~/.local/bin/uv"
  exit 1
fi
uv --version

echo "== 2) 检查 mjlab_research =="
if [ ! -d vendor/mjlab_research ]; then
  cat <<'EOF'
缺少 vendor/mjlab_research（SuperMimic 依赖的 mjlab 扩展）。
二选一：
  A. 有网：
     cd vendor
     git clone --depth 1 https://github.com/HybridRobotics/mjlab_research.git
     # 国内可先 export https_proxy=http://127.0.0.1:7897
  B. 离线：从另一台机器把整个 vendor/mjlab_research 目录拷到 vendor/ 下。
然后重跑本脚本。
EOF
  echo "（资产/动作库检查不需要 mjlab，可先跑 python setup/verify_assets.py）"
  exit 0
fi

echo "== 3) 同步 Python 环境 =="
cd vendor/supermimic
uv sync
cd "$ROOT"

echo "== 4) 资产检查 =="
uv run python setup/verify_assets.py || true

echo "== 5) 完成 =="
echo "下一步：bash setup/apply_t3_patch.sh"
echo "训练：bash setup/run_train.sh SuperMimic-Spray-T3 --num-envs 512 ..."
