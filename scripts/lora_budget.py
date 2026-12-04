#!/usr/bin/env python
"""Print LoRA configurations (all 24 layers) that fit under the 1,000,000-parameter cap.

    python scripts/lora_budget.py            # largest rank per module set
    python scripts/lora_budget.py q_proj v_proj --r 8
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from p2.lora import candidate_configs, count_lora_params_analytic, format_param_table  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modules", nargs="*")
    ap.add_argument("--r", type=int, default=8)
    a = ap.parse_args()
    if a.modules:
        total, table = count_lora_params_analytic(a.r, a.modules)
        print(format_param_table(table, total))
        print("FITS" if total <= 1_000_000 else "OVER THE CAP")
    else:
        for c in candidate_configs():
            print(f"{'+'.join(m.replace('_proj', '') for m in c['modules']):<28} r={c['r']:<3} {c['params']:>9,}")
