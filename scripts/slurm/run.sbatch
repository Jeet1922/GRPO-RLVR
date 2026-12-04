#!/bin/bash
# Example NYU HPC (Greene / Torch) job: one GPU, one experiment.
#   sbatch scripts/slurm/run.sbatch configs/experiments/E3_len128.yaml
# Adjust --account / --partition / module or conda setup to your allocation.
#SBATCH --job-name=p2-grpo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch scripts/slurm/run.sbatch <config.yaml> [--set k=v ...]}"
shift

cd "${SLURM_SUBMIT_DIR}"
# Option A: a conda env created once with:
#   conda create -n p2 python=3.11 -y && conda activate p2
#   pip install torch --index-url https://download.pytorch.org/whl/cu126 && pip install -r requirements.txt
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate p2

export HF_HOME="${SCRATCH:-$HOME}/hf_cache"
nvidia-smi
bash scripts/run_experiment.sh "$CONFIG" "$@"
