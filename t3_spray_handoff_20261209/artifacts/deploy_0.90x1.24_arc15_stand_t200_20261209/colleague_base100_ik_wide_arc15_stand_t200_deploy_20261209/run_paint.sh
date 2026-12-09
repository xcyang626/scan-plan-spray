#!/usr/bin/env bash
# 涂料遍：风机 + 搅拌机 + A/B 全开。
set -eo pipefail
cd "$(dirname "$0")"
exec ./run_one_pass.sh paint "$@"
