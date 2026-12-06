#!/usr/bin/env bash
# Submit jobs to NYU HPC. Run from a login node (or OOD shell) in the repo root.
#
#   scripts/hpc/submit.sh smoke                      # 5-step pipeline check
#   scripts/hpc/submit.sh E0                         # frozen base model (64 and 128 tokens, one job)
#   scripts/hpc/submit.sh E1 | baseline              # supplied baseline
#   scripts/hpc/submit.sh E3_len128 --set grpo.beta=0.04
#   scripts/hpc/submit.sh configs/experiments/FINAL.yaml
#   scripts/hpc/submit.sh passrates                  # train-only pass rates (needed by E6)
#   scripts/hpc/submit.sh suite                      # E0-E10 (E6 waits for the pass rates)
#   scripts/hpc/submit.sh submission runs/<run>      # final/ bundle + validated submission.csv
#   scripts/hpc/submit.sh cmd python -m pytest -q    # any command on a GPU node
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HPC_DIR/../.." && pwd)"
cd "$ROOT"
source "$HPC_DIR/config.sh"
mkdir -p "$P2_SLURM_LOGS"
[[ -n "$P2_ACCOUNT" ]] || echo "WARNING: P2_ACCOUNT is empty; Torch usually requires --account (edit scripts/hpc/config.sh)." >&2
[[ -f data/train.csv ]] || { echo "data/train.csv missing: run scripts/install_starter_kit.py <starter zip>" >&2; exit 1; }

sb() {  # sb <job-name> [extra sbatch args...] -- <command...>
  local name="$1"; shift
  local extra=()
  while [[ "$1" != "--" ]]; do extra+=("$1"); shift; done
  shift
  local args=(--parsable --job-name="p2-$name" --output="$P2_SLURM_LOGS/%x-%j.out"
              --gres="$P2_GRES" --time="$P2_TIME" --mem="$P2_MEM" --cpus-per-task="$P2_CPUS")
  [[ -n "$P2_ACCOUNT" ]] && args+=(--account="$P2_ACCOUNT")
  [[ -n "$P2_PARTITION" ]] && args+=(--partition="$P2_PARTITION")
  local id
  id=$(sbatch "${args[@]}" "${extra[@]}" "$HPC_DIR/job.sbatch" "$@")
  echo "submitted $name: job $id  (log: $P2_SLURM_LOGS/p2-$name-$id.out)" >&2
  echo "$id"
}

resolve() {
  case "$1" in
    smoke) echo configs/smoke.yaml ;;
    E1|baseline) echo configs/baseline.yaml ;;
    E0_base_64|base) echo configs/base_model_eval.yaml ;;
    *.yaml) echo "$1" ;;
    *) local m=(configs/experiments/"$1"*.yaml)
       [[ -f "${m[0]}" && ${#m[@]} -eq 1 ]] || { echo "No unique config for '$1': ${m[*]}" >&2; exit 1; }
       echo "${m[0]}" ;;
  esac
}

experiment() {  # experiment <id-or-yaml> [extra sbatch args] -- [--set ...]
  local cfg; cfg=$(resolve "$1"); shift
  local name; name=$(basename "$cfg" .yaml)
  local extra=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do extra+=("$1"); shift; done
  [[ "${1:-}" == "--" ]] && shift
  sb "$name" "${extra[@]}" -- bash scripts/run_experiment.sh "$cfg" --auto-resume "$@"
}

case "${1:?usage: see the header of scripts/hpc/submit.sh}" in
  E0)
    sb E0 -- bash -c "bash scripts/run_experiment.sh configs/base_model_eval.yaml --auto-resume && \
                      bash scripts/run_experiment.sh configs/experiments/E0_base_128.yaml --auto-resume" >/dev/null ;;
  passrates)
    sb passrates -- python scripts/estimate_pass_rates.py --config configs/experiments/E6_filter.yaml >/dev/null ;;
  suite)
    sb E0 -- bash -c "bash scripts/run_experiment.sh configs/base_model_eval.yaml --auto-resume && \
                      bash scripts/run_experiment.sh configs/experiments/E0_base_128.yaml --auto-resume" >/dev/null
    for e in E1 E2_full_pass E3_len128 E3r_reppen1 E4_steps_prompt E5a_group8 E5b_temp1 E7_curriculum \
             E8_rewards E9a_qkv_r8 E9b_qv_r14 E9c_mlp_r2 E10_sft_warmstart; do
      experiment "$e" >/dev/null
    done
    pr=$(sb passrates -- python scripts/estimate_pass_rates.py --config configs/experiments/E6_filter.yaml)
    experiment E6_filter --dependency=afterok:"$pr" >/dev/null ;;
  submission)
    sb submission -- bash scripts/make_submission.sh "${2:?usage: submit.sh submission runs/<run_dir>}" >/dev/null ;;
  cmd)
    shift; sb cmd -- "$@" >/dev/null ;;
  *)
    target="$1"; shift
    experiment "$target" -- "$@" >/dev/null ;;
esac
