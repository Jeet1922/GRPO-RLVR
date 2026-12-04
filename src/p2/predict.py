"""THE exact inference script used for validation numbers and the Kaggle submission.

Rules enforced here (R6-R8):
* one greedy completion per question (``do_sample=False``, ``num_beams=1``,
  ``num_return_sequences=1``), at most 128 new tokens;
* the fixed prompt template from the run config, built from the expression only;
* the fixed starter parser; invalid output stays ``-999999``. No arithmetic, retrieval,
  sampling, reranking or ensembling. This module does not import the reward or
  training-arithmetic code (a test checks this).

Example:
    python -m p2.predict --config final/config.yaml --adapter final/adapter \
        --data data/test.csv --out-dir final/test_predictions --submission final/submission.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from p2 import MAX_NEW_TOKENS_CAP
from p2.parser import INVALID, parse_answer
from p2.prompts import render

log = logging.getLogger(__name__)


def generation_kwargs(tokenizer, max_new_tokens: int, repetition_penalty: float | None) -> dict[str, Any]:
    """Greedy generation settings. The same dict is used for periodic validation."""
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS_CAP:
        raise ValueError(f"max_new_tokens must be in [1, {MAX_NEW_TOKENS_CAP}], got {max_new_tokens}")
    kw = dict(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, num_return_sequences=1,
              temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id, use_cache=True)
    if repetition_penalty is not None:
        kw["repetition_penalty"] = float(repetition_penalty)
    return kw


def generate_greedy(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int,
                    repetition_penalty: float | None = None) -> list[dict[str, Any]]:
    """One greedy completion per prompt, in fixed-size left-padded batches, in input order."""
    import torch

    kw = generation_kwargs(tokenizer, max_new_tokens, repetition_penalty)
    assert kw["do_sample"] is False and kw["num_return_sequences"] == 1 and kw["num_beams"] == 1
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids]) | {tokenizer.eos_token_id}
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    out: list[dict[str, Any]] = []
    try:
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, padding_side="left",
                            add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, **kw)
            new = gen[:, enc["input_ids"].shape[1]:]
            for row in new.tolist():
                n = len(row)
                for j, t in enumerate(row):
                    if t in eos_ids:
                        n = j
                        break
                hit_limit = n == len(row) and len(row) == max_new_tokens
                text = tokenizer.decode(row[:n], skip_special_tokens=True)
                out.append({"completion": text, "num_new_tokens": n, "hit_token_limit": hit_limit})
    finally:
        if was_training:
            model.train()
    return out


def predict_rows(model, tokenizer, rows: list[dict], template: str, fewshot_examples: list | None,
                 max_new_tokens: int, batch_size: int, repetition_penalty: float | None) -> list[dict]:
    """Run inference on rows and return trace records (prediction = parsed model output only)."""
    prompts = [render(tokenizer, template, r["expression"], fewshot_examples) for r in rows]
    gens = generate_greedy(model, tokenizer, prompts, max_new_tokens, batch_size, repetition_penalty)
    records = []
    for r, g in zip(rows, gens):
        pred = parse_answer(g["completion"])
        rec = {"id": r["id"], "expression": r["expression"], "difficulty": r["difficulty"],
               "completion": g["completion"], "prediction": pred, "num_new_tokens": g["num_new_tokens"],
               "hit_token_limit": g["hit_token_limit"]}
        if "answer" in r:
            rec["answer"] = r["answer"]
            rec["correct"] = pred == r["answer"]
        records.append(rec)
    return records


def accuracy_summary(records: list[dict]) -> dict[str, Any]:
    """Overall and per-difficulty accuracy, plus format-failure rate."""
    n = len(records)
    out: dict[str, Any] = {"n": n, "format_failure_rate": sum(r["prediction"] == INVALID for r in records) / max(n, 1)}
    if records and "correct" in records[0]:
        out["accuracy"] = sum(r["correct"] for r in records) / n
        for d in ("easy", "medium", "hard"):
            sub = [r for r in records if r["difficulty"] == d]
            out[f"accuracy_{d}"] = sum(r["correct"] for r in sub) / len(sub) if sub else None
    out["mean_new_tokens"] = sum(r["num_new_tokens"] for r in records) / max(n, 1)
    return out


def print_summary(summary: dict[str, Any], n_params: int, label: str) -> None:
    print(f"==== {label} ====")
    print(f"LoRA trainable parameters in loaded adapter: {n_params:,}")
    if "accuracy" in summary:
        print(f"Validation accuracy overall: {summary['accuracy']:.4f}  (n={summary['n']})")
        for d in ("easy", "medium", "hard"):
            print(f"  {d:<6}: {summary[f'accuracy_{d}']:.4f}")
    print(f"Format-failure rate: {summary['format_failure_rate']:.4f}")
    print(f"Mean new tokens: {summary['mean_new_tokens']:.1f}")


def write_outputs(records: list[dict], out_dir: Path, submission: Path | None, meta: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in records:
            w.writerow([r["id"], int(r["prediction"])])
    with open(out_dir / "traces.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary = accuracy_summary(records)
    summary.update(meta)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if submission is not None:
        submission.parent.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "predictions.csv") as src, open(submission, "w") as dst:
            dst.write(src.read())
    return summary


def main(argv: list[str] | None = None) -> None:
    from p2.config import load_resolved
    from p2.data import load_split
    from p2.model import load_for_inference
    from p2.utils import gpu_info, library_versions, seed_everything, setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="resolved run config (runs/<run>/config.yaml or final/config.yaml)")
    ap.add_argument("--adapter", required=True, help="LoRA adapter dir, or 'none' for the frozen base model")
    ap.add_argument("--data", required=True, help="CSV with id,expression,difficulty[,answer]")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--submission", default=None, help="also write the Kaggle CSV here")
    ap.add_argument("--label", default="predict")
    args = ap.parse_args(argv)
    setup_logging()

    cfg = load_resolved(args.config)
    inf = cfg.inference
    assert inf.max_new_tokens <= MAX_NEW_TOKENS_CAP
    seed_everything(cfg.seed)
    rows = load_split(args.data, Path(args.data).stem, expected_size=None)
    model, tok, n_params = load_for_inference(args.adapter)
    records = predict_rows(model, tok, rows, cfg.prompt.template, cfg.prompt.fewshot_examples,
                           inf.max_new_tokens, inf.batch_size, inf.repetition_penalty)
    meta = {"adapter": args.adapter, "data": args.data, "prompt_template": cfg.prompt.template,
            "max_new_tokens": inf.max_new_tokens, "batch_size": inf.batch_size,
            "repetition_penalty": inf.repetition_penalty, "dtype": str(next(model.parameters()).dtype),
            "lora_params": n_params, "config_hash": cfg.hash(), **gpu_info(), "versions": library_versions()}
    summary = write_outputs(records, Path(args.out_dir), Path(args.submission) if args.submission else None, meta)
    print_summary(summary, n_params, args.label)
    print("Errors by type:", dict(Counter(_err(r) for r in records)))


def _err(r: dict) -> str:
    from p2.evaluate import classify

    return classify(r)


if __name__ == "__main__":
    main()
