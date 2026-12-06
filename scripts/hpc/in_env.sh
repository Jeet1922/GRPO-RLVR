#!/usr/bin/env bash
# Run a command inside the project Python environment, from the repo root.
#   scripts/hpc/in_env.sh python -m pytest -q
# Used by the SLURM job script and by the Jupyter kernel registered by setup_env.sh.
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HPC_DIR/../.." && pwd)"
source "$HPC_DIR/config.sh"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

if [[ "$P2_ENV_MODE" == "overlay" ]]; then
  [[ -f "$P2_OVERLAY" ]] || { echo "No overlay at $P2_OVERLAY. Run scripts/hpc/setup_env.sh first." >&2; exit 1; }
  NV=""; command -v nvidia-smi >/dev/null 2>&1 && NV="--nv"
  BIND="--bind $ROOT --bind $P2_HOME"; [[ -n "$P2_BIND" && -d "${P2_BIND%%:*}" ]] && BIND="$BIND --bind $P2_BIND"
  # shellcheck disable=SC2086
  exec apptainer exec $NV $BIND --overlay "$P2_OVERLAY:ro" "$P2_SIF" \
    /bin/bash -c 'source /ext3/env.sh && cd "$0" && exec "$@"' "$ROOT" "$@"
else
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$P2_CONDA_PREFIX"
  exec "$@"
fi
