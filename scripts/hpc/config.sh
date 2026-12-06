# NYU HPC (Torch) settings for this project. Sourced by every script in scripts/hpc/.
# Edit the defaults below, or export the variables before calling the scripts.
# Check your values with:  sacctmgr show assoc user=$USER format=account%40   and   sinfo -o "%P %G" | sort -u

# --- SLURM -------------------------------------------------------------------
: "${P2_ACCOUNT:=}"            # REQUIRED on Torch for most users: your project account (sbatch --account)
: "${P2_PARTITION:=}"          # leave empty to let SLURM choose
: "${P2_GRES:=gpu:1}"          # e.g. gpu:l40s:1 to pin a GPU type (use the same type for the final run!)
: "${P2_TIME:=08:00:00}"       # per job; jobs requeue themselves and resume if they hit the limit
: "${P2_MEM:=48G}"
: "${P2_CPUS:=8}"
: "${P2_MAX_REQUEUES:=5}"

# --- Storage (home quota is small: keep everything on /scratch) ---------------
: "${P2_SCRATCH:=/scratch/$USER}"
: "${P2_HOME:=$P2_SCRATCH/p2_grpo}"
export P2_RUNS_ROOT="${P2_RUNS_ROOT:-$P2_HOME/runs}"          # run dirs + checkpoints
export P2_SLURM_LOGS="${P2_SLURM_LOGS:-$P2_HOME/slurm_logs}"
export HF_HOME="${HF_HOME:-$P2_HOME/hf_cache}"                # model download cache
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$P2_HOME/pip_cache}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# P2_LEDGER is left at its default (results/results.csv inside the repo) so it can be committed.

# --- Python environment --------------------------------------------------------
# overlay: Apptainer image + ext3 overlay with miniforge inside (NYU's recommended setup; avoids inode limits)
# conda:   a plain conda env at $P2_CONDA_PREFIX (only if you already have conda on the cluster)
: "${P2_ENV_MODE:=overlay}"
: "${P2_SIF:=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}"
: "${P2_OVERLAY_TEMPLATE:=/share/apps/overlay-fs-ext3/overlay-50G-10M.ext3.gz}"   # ls /share/apps/overlay-fs-ext3/
: "${P2_OVERLAY:=$P2_HOME/p2-overlay.ext3}"
: "${P2_APPTAINER_RW_FLAGS:=--fakeroot}"    # flags for the one-time read/write install
: "${P2_BIND:=}"                             # extra bind mount(s); the repo and $P2_HOME are always bound
: "${P2_CONDA_PREFIX:=$P2_HOME/conda_env}"
# torch is not pinned by the starter. 2.7.1 + CUDA 12.8 runs on every Torch GPU type, including B200 (sm_100),
# which CUDA 12.6 wheels do not support. Override if your nodes' driver is older than R570.
: "${P2_TORCH_SPEC:=torch==2.7.1}"
: "${P2_TORCH_INDEX:=https://download.pytorch.org/whl/cu128}"

# Work offline once the model is cached (avoids depending on compute-node internet access).
if [[ -d "$HF_HOME/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi
