#!/usr/bin/env bash
# Show queued jobs, run progress and the latest ledger rows.
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HPC_DIR/../.." && pwd)"
source "$HPC_DIR/config.sh"
echo "== queue =="; squeue -u "$USER" -o "%.10i %.22j %.8T %.10M %.10l %.20R" 2>/dev/null || echo "(squeue unavailable)"
echo; echo "== runs in $P2_RUNS_ROOT =="
for d in $(ls -1d "$P2_RUNS_ROOT"/*/ 2>/dev/null); do
  st=$(ls "$d/stages" 2>/dev/null | sed 's/.done//' | tr '\n' ' ')
  ck=$(ls -1d "$d"/checkpoints/*/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tail -1)
  printf "%-45s stages: %-40s last ckpt: %s\n" "$(basename "$d")" "$st" "${ck:--}"
done
echo; echo "== ledger (results/results.csv) =="
[[ -f "$ROOT/results/results.csv" ]] && cut -d, -f2,4,12,21-25 "$ROOT/results/results.csv" | column -s, -t | tail -20
