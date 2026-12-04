#!/usr/bin/env bash
# Train + evaluate one config (each stage in its own process).
#
#   scripts/run_experiment.sh configs/baseline.yaml
#   scripts/run_experiment.sh configs/experiments/E3_len128.yaml --set grpo.beta=0.04
#   scripts/run_experiment.sh --resume runs/20261205-101500_E3_len128
#
# Set P2_RUNS_ROOT to keep run directories elsewhere (e.g. Google Drive on Colab).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

if [[ "${1:-}" == "--resume" ]]; then
  exec python -m p2.pipeline --resume "$2"
fi
CONFIG="$1"; shift
exec python -m p2.pipeline --config "$CONFIG" "$@"
