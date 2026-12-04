"""LoRA construction and exact trainable-parameter counting.

Each adapted ``nn.Linear`` with input size d_in and output size d_out adds
``r * (d_in + d_out)`` parameters (A is r x d_in, B is d_out x r). The project cap
is 1,000,000 trainable parameters, including any SFT warm start (same adapter).
"""

from __future__ import annotations

import itertools
import logging
from typing import Any, Iterable, Sequence

from p2 import PARAM_CAP

log = logging.getLogger(__name__)

# (d_in, d_out) of each linear layer in one Qwen2.5-0.5B decoder block.
# hidden 896, GQA with 2 KV heads of size 64 (k/v project 896 -> 128), MLP 4864.
QWEN25_05B_SHAPES: dict[str, tuple[int, int]] = {
    "q_proj": (896, 896),
    "k_proj": (896, 128),
    "v_proj": (896, 128),
    "o_proj": (896, 896),
    "gate_proj": (896, 4864),
    "up_proj": (896, 4864),
    "down_proj": (4864, 896),
}
QWEN25_05B_LAYERS = 24
KNOWN_MODULES = tuple(QWEN25_05B_SHAPES)


class ParamCapError(ValueError):
    """Raised when a LoRA configuration exceeds the trainable-parameter cap."""


def _layers(layers_to_transform: int | Sequence[int] | None, num_layers: int) -> list[int]:
    if layers_to_transform is None:
        return list(range(num_layers))
    if isinstance(layers_to_transform, int):
        layers_to_transform = [layers_to_transform]
    layers = sorted(set(int(x) for x in layers_to_transform))
    bad = [x for x in layers if not 0 <= x < num_layers]
    if bad:
        raise ValueError(f"layers_to_transform out of range [0, {num_layers}): {bad}")
    return layers


def count_lora_params_analytic(
    r: int,
    target_modules: Iterable[str],
    layers_to_transform: int | Sequence[int] | None = None,
    shapes: dict[str, tuple[int, int]] = QWEN25_05B_SHAPES,
    num_layers: int = QWEN25_05B_LAYERS,
) -> tuple[int, list[dict[str, Any]]]:
    """Count LoRA parameters from the known Qwen2.5-0.5B shapes.

    Returns the total and a per-module table (one row per module type).
    """
    targets = list(dict.fromkeys(target_modules))
    unknown = [m for m in targets if m not in shapes]
    if unknown:
        raise ValueError(f"Unknown target modules {unknown}; allowed: {list(shapes)}")
    if r < 1:
        raise ValueError("LoRA rank must be >= 1")
    layers = _layers(layers_to_transform, num_layers)
    table, total = [], 0
    for name in targets:
        d_in, d_out = shapes[name]
        per_layer = r * (d_in + d_out)
        n = per_layer * len(layers)
        total += n
        table.append({"module": name, "d_in": d_in, "d_out": d_out, "r": r,
                      "layers": len(layers), "per_layer": per_layer, "total": n})
    return total, table


def format_param_table(table: list[dict[str, Any]], total: int) -> str:
    """Render the per-module parameter table as text."""
    lines = [f"{'module':<10} {'d_in':>5} {'d_out':>5} {'r':>3} {'layers':>6} {'per_layer':>10} {'total':>10}"]
    for row in table:
        lines.append(f"{row['module']:<10} {row['d_in']:>5} {row['d_out']:>5} {row['r']:>3} "
                     f"{row['layers']:>6} {row['per_layer']:>10,} {row['total']:>10,}")
    lines.append(f"{'TOTAL':<10} {'':>5} {'':>5} {'':>3} {'':>6} {'':>10} {total:>10,}  (cap {PARAM_CAP:,})")
    return "\n".join(lines)


def assert_under_cap(n_params: int, cap: int = PARAM_CAP) -> None:
    """Fail loudly if the trainable parameter count exceeds the cap."""
    if n_params > cap:
        raise ParamCapError(f"{n_params:,} trainable parameters exceeds the cap of {cap:,}")


def candidate_configs(cap: int = PARAM_CAP, ranks: Iterable[int] = range(1, 33),
                      module_sets: Iterable[Sequence[str]] | None = None) -> list[dict[str, Any]]:
    """List (modules, rank) configurations applied to all layers that fit under the cap.

    For each module set only the largest rank under the cap is returned.
    """
    if module_sets is None:
        module_sets = [c for k in range(1, len(KNOWN_MODULES) + 1)
                       for c in itertools.combinations(KNOWN_MODULES, k)]
    out = []
    for mods in module_sets:
        best = None
        for r in ranks:
            n, _ = count_lora_params_analytic(r, mods)
            if n <= cap:
                best = (r, n)
        if best:
            out.append({"modules": list(mods), "r": best[0], "params": best[1]})
    return sorted(out, key=lambda d: -d["params"])


# ---------------------------------------------------------------------------
# Live-model helpers (need torch / peft).
# ---------------------------------------------------------------------------

def count_lora_params_from_model(model, r: int, target_modules: Iterable[str],
                                 layers_to_transform: int | Sequence[int] | None = None) -> tuple[int, list[dict]]:
    """Count LoRA parameters from the real ``nn.Linear`` shapes of a loaded base model."""
    import torch.nn as nn

    targets = set(target_modules)
    layers = None if layers_to_transform is None else set(_layers(layers_to_transform, 10**6))
    agg: dict[str, dict[str, Any]] = {}
    total = 0
    for name, module in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf not in targets or not isinstance(module, nn.Linear):
            continue
        parts = name.split(".")
        if layers is not None:
            idx = next((int(p) for p in parts if p.isdigit()), None)
            if idx not in layers:
                continue
        n = r * (module.in_features + module.out_features)
        total += n
        row = agg.setdefault(leaf, {"module": leaf, "d_in": module.in_features, "d_out": module.out_features,
                                    "r": r, "layers": 0, "per_layer": n, "total": 0})
        row["layers"] += 1
        row["total"] += n
    return total, list(agg.values())


def count_trainable(model) -> int:
    """Number of parameters with ``requires_grad=True``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_lora_weights(model) -> int:
    """Number of LoRA adapter parameters present (trainable or not), for loaded adapters."""
    return sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)


def build_lora_config(spec) -> "Any":
    """Build a ``peft.LoraConfig`` from the ``LoraSpec`` section of the run config."""
    from peft import LoraConfig

    return LoraConfig(
        task_type="CAUSAL_LM",
        r=spec.r,
        lora_alpha=spec.alpha,
        lora_dropout=spec.dropout,
        target_modules=list(spec.target_modules),
        layers_to_transform=spec.layers_to_transform,
        use_rslora=spec.use_rslora,
        bias="none",
    )


def cast_trainable_to_fp32(model) -> None:
    """Cast trainable (LoRA) parameters to fp32, as in the starter (needed for fp16 grad scaling)."""
    import torch

    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)


def verify_trainable(model, spec, expected: int | None = None) -> int:
    """Check that only LoRA parameters train and that the count matches the analytic count and the cap."""
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    non_lora = [n for n, _ in trainable if "lora_" not in n]
    if non_lora:
        raise RuntimeError(f"Non-LoRA parameters are trainable (base must stay frozen): {non_lora[:5]}")
    n = sum(p.numel() for _, p in trainable)
    if expected is not None and n != expected:
        raise RuntimeError(f"Trainable count {n:,} != analytic count {expected:,}")
    assert_under_cap(n)
    return n
