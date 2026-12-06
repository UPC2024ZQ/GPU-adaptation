#!/usr/bin/env bash
set -euo pipefail

model_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$model_dir/../../environment/pytorch-musa/run-classification.sh" "$model_dir" directory "$@"
