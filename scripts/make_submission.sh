#!/usr/bin/env bash
# Build the final submission bundle from a chosen run (chosen by VALIDATION accuracy).
#
#   scripts/make_submission.sh runs/<run_dir>
#
# Copies the run's selected adapter and resolved config into final/, then runs the
# exact inference script on test.csv (and on validation as a check) from final/ only,
# so the TAs can rerun the same command. The command is saved in final/predict_command.txt.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

RUN="${1:?usage: make_submission.sh runs/<run_dir>}"
ADAPTER="$(cat "$RUN/selected_adapter.txt")"
[[ "$ADAPTER" != "none" && -f "$ADAPTER/adapter_config.json" ]] || { echo "No trained adapter in $RUN"; exit 1; }

rm -rf final/adapter
mkdir -p final
cp -r "$ADAPTER" final/adapter
cp "$RUN/config.yaml" final/config.yaml
cp "$RUN/env.json" final/train_env.json
[[ -f "$RUN/stats.json" ]] && cp "$RUN/stats.json" final/train_stats.json
echo "$RUN" > final/source_run.txt

CMD="python -m p2.predict --config final/config.yaml --adapter final/adapter --data data/test.csv --out-dir final/test_predictions --submission final/submission.csv --label FINAL-test"
echo "PYTHONPATH=src:. $CMD" > final/predict_command.txt
eval "$CMD"

python -m p2.predict --config final/config.yaml --adapter final/adapter --data data/validation.csv \
  --out-dir final/validation_predictions --label FINAL-validation
python -m p2.evaluate --traces final/validation_predictions/traces.jsonl --out final/validation_predictions

python scripts/validate_submission.py final/submission.csv data/test.csv
echo "Submission bundle ready in final/ (upload final/submission.csv to Kaggle)."
