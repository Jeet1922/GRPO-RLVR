"""Model and tokenizer loading, following the starter ``baseline.py`` logic.

* only ``Qwen/Qwen2.5-0.5B-Instruct`` (rule R1);
* bf16 on compute capability >= 8 (A100), else fp16 (T4/V100); fp32 on CPU;
* ``attn_implementation='sdpa'``; tokenizer ``padding_side='left'``;
* LoRA parameters cast to fp32 after ``get_peft_model``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from p2 import MODEL_NAME
from p2.lora import (build_lora_config, cast_trainable_to_fp32, count_lora_params_analytic,
                     count_lora_params_from_model, format_param_table, verify_trainable)

log = logging.getLogger(__name__)


def pick_dtype():
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(dtype=None):
    from transformers import AutoModelForCausalLM

    dtype = dtype or pick_dtype()
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype, attn_implementation="sdpa")
    if model.config._name_or_path != MODEL_NAME:
        raise RuntimeError(f"Loaded {model.config._name_or_path}, expected {MODEL_NAME}")
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def check_adapter_dir(path: Path | str) -> dict:
    """Read ``adapter_config.json`` and check it is a LoRA adapter for the allowed base model."""
    cfg_path = Path(path) / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"No adapter_config.json in {path}")
    with open(cfg_path) as f:
        acfg = json.load(f)
    if acfg.get("peft_type") != "LORA":
        raise RuntimeError(f"{path} is not a LoRA adapter")
    if acfg.get("base_model_name_or_path") not in (MODEL_NAME, None):
        raise RuntimeError(f"Adapter {path} was trained on {acfg.get('base_model_name_or_path')}, not {MODEL_NAME}")
    if acfg.get("modules_to_save"):
        raise RuntimeError("modules_to_save would train non-LoRA parameters; not allowed")
    return acfg


def load_for_inference(adapter: str | None):
    """Base model (+ optional LoRA adapter) in eval mode, and the tokenizer."""
    from peft import PeftModel

    from p2.lora import assert_under_cap, count_lora_weights

    tok = load_tokenizer()
    model = load_base_model()
    n_adapter = 0
    if adapter and adapter.lower() != "none":
        check_adapter_dir(adapter)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        n_adapter = count_lora_weights(model)
        assert_under_cap(n_adapter)
    model.eval()
    return model, tok, n_adapter


def load_for_training(spec, init_adapter: str | None = None):
    """Base model with a trainable LoRA adapter (new, or continued from ``init_adapter``)."""
    from peft import PeftModel, get_peft_model

    model = load_base_model()
    model.config.use_cache = False
    expected, table = count_lora_params_from_model(model, spec.r, spec.target_modules, spec.layers_to_transform)
    analytic, _ = count_lora_params_analytic(spec.r, spec.target_modules, spec.layers_to_transform)
    if expected != analytic:
        raise RuntimeError(f"Live-model LoRA count {expected:,} != analytic count {analytic:,}")
    print("LoRA parameter table (from live model shapes):")
    print(format_param_table(table, expected))
    if init_adapter:
        acfg = check_adapter_dir(init_adapter)
        if acfg["r"] != spec.r or sorted(acfg["target_modules"]) != sorted(spec.target_modules):
            raise RuntimeError("Warm-start adapter does not match the configured LoRA spec")
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, build_lora_config(spec))
    cast_trainable_to_fp32(model)
    n = verify_trainable(model, spec, expected)
    print(f"Trainable parameters: {n:,} (cap 1,000,000)")
    return model
