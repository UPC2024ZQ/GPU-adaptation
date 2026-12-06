#!/usr/bin/env bash
set -euo pipefail

model_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$model_dir/../../environment/lirongfu_s5000/run-container.sh" "$model_dir" "zhangqiao-classification-s5000-unified:1.0" "$@"
