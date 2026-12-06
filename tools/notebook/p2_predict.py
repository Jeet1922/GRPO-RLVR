#!/usr/bin/env python
"""Exact inference script for NYU DL F26 Project 2 (LoRA + GRPO on Qwen/Qwen2.5-0.5B-Instruct).

Run from the submission bundle folder:

    python p2_predict.py --adapter adapter --config inference_config.json --data test.csv \
        --out submission.csv --traces test_traces.jsonl

Rules enforced here:
* exactly one greedy completion per question (do_sample=False, num_beams=1, num_return_sequences=1);
* at most 128 new tokens (asserted);
* a fixed prompt template built from the expression only (never the row id or the difficulty);
* the starter ``parse_answer`` from ``reward.py``, unchanged; invalid output stays -999999;
* no arithmetic, retrieval, sampling, reranking or ensembling.

``inference_config.json`` holds: template, max_new_tokens, batch_size, repetition_penalty
(null = the model's own generation default). Batched left padding can change greedy output
slightly, so the batch size is part of the config.
"""

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reward as _starter  # noqa: E402  the course starter file, kept next to this script
from reward import INVALID, parse_answer  # noqa: E402,F401

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS_CAP = 128
PARAM_CAP = 1_000_000
CONFIG_KEYS = {"template", "max_new_tokens", "batch_size", "repetition_penalty"}
FINAL_INSTRUCTION = "End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42"
STARTER_TEXT = ("Calculate {expression}. Use standard order of operations. Show brief working if helpful. "
                + FINAL_INSTRUCTION)


def starter_messages(expression):
    """The starter prompt (``reward.messages`` when the starter file provides it)."""
    if hasattr(_starter, "messages"):
        return _starter.messages(expression)
    return [{"role": "user", "content": STARTER_TEXT.format(expression=expression)}]


def steps(expression):
    """One operation per line, two-digit multiplications split into tens and ones, then FINAL."""
    return [{"role": "user", "content": (
        f"Calculate {expression}. Use standard order of operations. "
        "Work step by step, writing one operation per line in the form a op b = c. "
        "To multiply by a two-digit number, split it into tens and ones. " + FINAL_INSTRUCTION)}]


TEMPLATES = {"starter": starter_messages, "steps": steps}


def render(tokenizer, template, expression):
    """Prompt text through the chat template with add_generation_prompt=True (as the starter)."""
    return tokenizer.apply_chat_template(TEMPLATES[template](expression), tokenize=False, add_generation_prompt=True)


def pick_dtype():
    """bf16 on compute capability >= 8 (A100/L40S/H100), else fp16 (T4/V100); fp32 on CPU."""
    import torch
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16


def load_model(adapter=None):
    """Frozen base model (+ LoRA adapter) in eval mode, tokenizer, and the adapter's parameter count."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=pick_dtype(), attn_implementation="sdpa")
    n_params = 0
    if adapter:
        with open(os.path.join(adapter, "adapter_config.json")) as f:
            acfg = json.load(f)
        assert acfg.get("peft_type") == "LORA", "not a LoRA adapter"
        assert acfg.get("base_model_name_or_path") in (MODEL_NAME, None), acfg.get("base_model_name_or_path")
        assert not acfg.get("modules_to_save"), "modules_to_save would add non-LoRA weights"
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        n_params = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
        assert n_params <= PARAM_CAP, f"adapter has {n_params:,} parameters > {PARAM_CAP:,}"
    for p in model.parameters():
        p.requires_grad_(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), tok, n_params


def check_config(cfg):
    assert set(cfg) == CONFIG_KEYS, f"inference config keys must be {sorted(CONFIG_KEYS)}, got {sorted(cfg)}"
    assert cfg["template"] in TEMPLATES, cfg["template"]
    assert 1 <= int(cfg["max_new_tokens"]) <= MAX_NEW_TOKENS_CAP, "max_new_tokens must be in [1, 128]"
    assert int(cfg["batch_size"]) >= 1


def generate_greedy(model, tok, prompts, max_new_tokens, batch_size, repetition_penalty=None):
    """One greedy completion per prompt, fixed-size left-padded batches, input order preserved."""
    import torch
    assert 1 <= max_new_tokens <= MAX_NEW_TOKENS_CAP
    kw = dict(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, num_return_sequences=1,
              temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id, use_cache=True)
    if repetition_penalty is not None:
        kw["repetition_penalty"] = float(repetition_penalty)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    out = []
    try:
        for i in range(0, len(prompts), batch_size):
            enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, padding_side="left",
                      add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, **kw)
            for row in gen[:, enc["input_ids"].shape[1]:].tolist():
                n = next((j for j, t in enumerate(row) if t in eos), len(row))
                out.append({"completion": tok.decode(row[:n], skip_special_tokens=True), "new_tokens": n,
                            "truncated": n == len(row) == max_new_tokens})
    finally:
        if was_training:
            model.train()
    return out


def predict(model, tok, rows, cfg):
    """Trace records for rows with id/expression[/difficulty/answer]. prediction = parse_answer(completion)."""
    check_config(cfg)
    prompts = [render(tok, cfg["template"], r["expression"]) for r in rows]
    gens = generate_greedy(model, tok, prompts, int(cfg["max_new_tokens"]), int(cfg["batch_size"]),
                           cfg["repetition_penalty"])
    recs = []
    for r, g in zip(rows, gens):
        rec = {"id": r["id"], "expression": r["expression"], "difficulty": r.get("difficulty"), **g,
               "prediction": parse_answer(g["completion"])}
        if r.get("answer") is not None:
            rec["answer"] = int(r["answer"])
            rec["correct"] = rec["prediction"] == rec["answer"]
        recs.append(rec)
    return recs


def summarize(recs):
    n = max(len(recs), 1)
    s = {"n": len(recs), "format_failure_rate": sum(r["prediction"] == INVALID for r in recs) / n,
         "truncated_rate": sum(r["truncated"] for r in recs) / n,
         "mean_new_tokens": sum(r["new_tokens"] for r in recs) / n}
    if recs and "correct" in recs[0]:
        s["accuracy"] = sum(r["correct"] for r in recs) / n
        for d in ("easy", "medium", "hard"):
            sub = [r for r in recs if r["difficulty"] == d]
            s[f"accuracy_{d}"] = sum(r["correct"] for r in sub) / len(sub) if sub else None
    return s


def read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{"id": r["id"].strip(), "expression": " ".join(r["expression"].split()), "difficulty": r.get("difficulty"),
             "answer": r.get("answer")} for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="LoRA adapter folder, or 'none' for the frozen base model")
    ap.add_argument("--config", required=True, help="inference_config.json")
    ap.add_argument("--data", required=True, help="CSV with id,expression[,difficulty,answer]")
    ap.add_argument("--out", required=True, help="predictions CSV (id,answer)")
    ap.add_argument("--traces", default=None, help="optional JSONL with every completion")
    args = ap.parse_args()

    import torch
    torch.manual_seed(0)
    with open(args.config) as f:
        cfg = json.load(f)
    check_config(cfg)
    adapter = None if args.adapter.lower() == "none" else args.adapter
    model, tok, n_params = load_model(adapter)
    recs = predict(model, tok, read_rows(args.data), cfg)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in recs:
            w.writerow([r["id"], int(r["prediction"])])
    if args.traces:
        with open(args.traces, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    s = summarize(recs)
    print(f"model {MODEL_NAME} | adapter {adapter} | LoRA parameters {n_params:,} | "
          f"GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | dtype {pick_dtype()}")
    print(f"config {cfg}")
    print(f"{s['n']} questions | format failures {s['format_failure_rate']:.4f} | truncated {s['truncated_rate']:.4f}")
    if "accuracy" in s:
        print(f"accuracy {s['accuracy']:.4f} | easy {s['accuracy_easy']:.4f} | medium {s['accuracy_medium']:.4f} | "
              f"hard {s['accuracy_hard']:.4f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
