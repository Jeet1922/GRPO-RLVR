#!/usr/bin/env bash
# One-time environment setup on NYU HPC. Run it from a CPU compute node, not the login node:
#   srun --cpus-per-task=4 --mem=16GB --time=02:00:00 ${P2_ACCOUNT:+--account=$P2_ACCOUNT} --pty bash
#   cd /scratch/$USER/GRPO-RLVR && bash scripts/hpc/setup_env.sh
# It installs the pinned requirements, downloads Qwen2.5-0.5B-Instruct into $HF_HOME and
# registers a Jupyter kernel "P2 GRPO (HPC env)" for Open OnDemand. Safe to re-run.
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HPC_DIR/../.." && pwd)"
source "$HPC_DIR/config.sh"
mkdir -p "$P2_HOME" "$P2_RUNS_ROOT" "$P2_SLURM_LOGS" "$HF_HOME" "$PIP_CACHE_DIR"

PY_PKGS="-r $ROOT/requirements.txt pandas ipykernel"

if [[ "$P2_ENV_MODE" == "overlay" ]]; then
  if [[ ! -f "$P2_OVERLAY" ]]; then
    echo "Creating overlay $P2_OVERLAY from $P2_OVERLAY_TEMPLATE"
    cp "$P2_OVERLAY_TEMPLATE" "$P2_OVERLAY.gz"
    gunzip "$P2_OVERLAY.gz"
  fi
  cat > "$P2_HOME/install_in_overlay.sh" <<INNER
set -euo pipefail
if [[ ! -x /ext3/miniforge3/bin/python ]]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p /ext3/miniforge3
  rm /tmp/mf.sh
fi
cat > /ext3/env.sh <<'ENV'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:\$PATH
ENV
source /ext3/env.sh
python -m pip install -q --upgrade pip
python -m pip install -q "$P2_TORCH_SPEC" --index-url "$P2_TORCH_INDEX"
python -m pip install -q $PY_PKGS
INNER
  # shellcheck disable=SC2086
  apptainer exec $P2_APPTAINER_RW_FLAGS --bind "$P2_HOME" --bind "$ROOT" --overlay "$P2_OVERLAY:rw" "$P2_SIF" \
    /bin/bash "$P2_HOME/install_in_overlay.sh"
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
  [[ -d "$P2_CONDA_PREFIX" ]] || conda create -y -q -p "$P2_CONDA_PREFIX" python=3.11
  conda activate "$P2_CONDA_PREFIX"
  python -m pip install -q "$P2_TORCH_SPEC" --index-url "$P2_TORCH_INDEX"
  # shellcheck disable=SC2086
  python -m pip install -q $PY_PKGS
  conda deactivate
fi

echo "Downloading Qwen/Qwen2.5-0.5B-Instruct into $HF_HOME"
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "$HPC_DIR/in_env.sh" python -c \
  "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))"

KDIR="$HOME/.local/share/jupyter/kernels/p2-grpo"
mkdir -p "$KDIR"
cat > "$KDIR/kernel.json" <<KJSON
{
  "argv": ["$HPC_DIR/in_env.sh", "python", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
  "display_name": "P2 GRPO (HPC env)",
  "language": "python"
}
KJSON
echo "Registered Jupyter kernel at $KDIR"

"$HPC_DIR/in_env.sh" python - <<'PY'
import torch, transformers, trl, peft, accelerate, datasets, yaml
print("torch", torch.__version__, "cuda build", torch.version.cuda, "| GPU visible:", torch.cuda.is_available())
for m in (transformers, trl, peft, accelerate, datasets):
    print(m.__name__, m.__version__)
assert (trl.__version__, peft.__version__, transformers.__version__) == ("0.18.1", "0.15.2", "4.52.4"), "pins not installed"
PY
echo "Environment ready."
