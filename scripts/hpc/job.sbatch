#!/bin/bash
# Generic one-GPU job: runs its arguments inside the project environment.
# Submit through scripts/hpc/submit.sh (it adds --account, --gres, --time, logs, ...).
#
# Ten minutes before the time limit SLURM sends USR1; the job then requeues itself
# (up to P2_MAX_REQUEUES times). Experiments are started with --auto-resume, so the
# requeued job continues the same run from its last checkpoint.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/hpc/config.sh

echo "=== job ${SLURM_JOB_ID} restart ${SLURM_RESTART_COUNT:-0} on $(hostname) at $(date) ==="
echo "cmd: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

trapped=0
requeue() {
  trapped=1
  if (( ${SLURM_RESTART_COUNT:-0} < P2_MAX_REQUEUES )); then
    echo "Time limit close: requeueing job ${SLURM_JOB_ID}"
    scontrol requeue "${SLURM_JOB_ID}"
  else
    echo "Reached P2_MAX_REQUEUES=${P2_MAX_REQUEUES}; not requeueing. Resubmit to continue (it auto-resumes)."
  fi
}
trap requeue USR1

scripts/hpc/in_env.sh "$@" &
pid=$!
wait $pid
status=$?
if (( trapped )); then wait $pid; status=$?; fi   # signal interrupted wait; keep waiting for the child
echo "=== exit status ${status} at $(date) ==="
exit $status
