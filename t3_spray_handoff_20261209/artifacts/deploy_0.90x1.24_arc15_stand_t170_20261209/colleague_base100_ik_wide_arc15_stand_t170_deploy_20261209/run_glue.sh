#!/usr/bin/env bash
# 胶水遍：只开 A/B 阀/泵，搅拌机与风机不启动；时序同涂料遍。
set -eo pipefail
cd "$(dirname "$0")"
exec ./run_one_pass.sh glue "$@"
