#!/usr/bin/env python
"""Estimate base-model pass rates on TRAIN questions only (for zero-signal filtering, E6).

Samples k completions per training question at the GRPO sampling temperature and
records the fraction that the starter parser marks correct. This is a training-time
statistic: it reads train.csv labels only and never touches validation or test labels.

    python scripts/estimate_pass_rates.py --config configs/experiments/E6_filter.yaml \
        --out results/pass_rates_train.json
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def main() -> None:
    from p2.config import load_config
    from p2.data import load_split
    from p2.parser import parse_answer
    from p2.prompts import render
    from p2.utils import seed_everything, setup_logging, write_json

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None, help="default: filtering.pass_rates_path from the config")
    ap.add_argument("--limit", type=int, default=None, help="only the first N train rows (pipeline check)")
    args = ap.parse_args()
    setup_logging()

    import torch

    from p2.model import load_for_inference

    cfg = load_config(args.config, args.set)
    f = cfg.filtering
    seed_everything(cfg.seed)
    rows = load_split(cfg.data.train_path, "train", cfg.data.expected_sizes.get("train"))
    assert all(r["split"] == "train" for r in rows)
    if args.limit:
        rows = rows[: args.limit]
    model, tok, _ = load_for_inference(None)
    device = next(model.parameters()).device
    rates, t0 = {}, time.time()
    for s in range(0, len(rows), f.batch_questions):
        chunk = rows[s:s + f.batch_questions]
        prompts = [render(tok, cfg.prompt.template, r["expression"], cfg.prompt.fewshot_examples) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=f.temperature, top_p=cfg.grpo.top_p,
                                 top_k=None, repetition_penalty=cfg.grpo.repetition_penalty,
                                 max_new_tokens=f.max_new_tokens, num_return_sequences=f.k,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, r in enumerate(chunk):
            preds = [parse_answer(t) for t in texts[i * f.k:(i + 1) * f.k]]
            rates[r["id"]] = sum(p == r["answer"] for p in preds) / f.k
        print(f"{s + len(chunk)}/{len(rows)} questions, {time.time() - t0:.0f}s", flush=True)

    by_d = {}
    for d in ("easy", "medium", "hard"):
        v = [rates[r["id"]] for r in rows if r["difficulty"] == d]
        by_d[d] = {"mean": sum(v) / len(v) if v else None,
                   "zero": sum(x == 0 for x in v), "one": sum(x == 1 for x in v), "n": len(v)}
    meta = {"split": "train", "k": f.k, "temperature": f.temperature, "max_new_tokens": f.max_new_tokens,
            "prompt_template": cfg.prompt.template, "model": cfg.model_name, "seed": cfg.seed,
            "by_difficulty": by_d, "histogram": dict(Counter(rates.values()))}
    out = args.out or f.pass_rates_path
    write_json(out, {"meta": meta, "rates": rates})
    print("Pass rates by difficulty:", by_d)
    print("Wrote", out)


if __name__ == "__main__":
    main()
