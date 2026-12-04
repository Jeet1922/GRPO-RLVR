"""Optional SFT warm start of the SAME LoRA adapter on train.csv only (before GRPO).

    python -m p2.train_sft --run-dir runs/<run>

Targets:
* ``answer_only`` (default): ``FINAL: <answer>``;
* ``trace`` ([GRAY AREA], needs ``allow_gray_area``): a short step-by-step trace built
  from the training expression, then the FINAL line.

The loss covers only completion tokens and the end-of-turn token (prompt labels are -100).
Prompts use the same chat template and prompt template as GRPO and inference. The
adapter is saved to ``<run>/adapter_sft`` and is evaluated separately on validation.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from p2.config import load_resolved
from p2.data import assert_no_leakage, training_rows
from p2.prompts import render
from p2.utils import Timer, peak_memory_gb, read_json, reset_peak_memory, seed_everything, setup_logging, write_json

log = logging.getLogger(__name__)


def target_text(row: dict, style: str) -> str:
    if style == "answer_only":
        return f"FINAL: {int(row['answer'])}"
    if style == "trace":
        from p2.train_arith import trace_for  # training-only helper, gray area

        return trace_for(row["expression"], int(row["answer"]))
    raise ValueError(style)


def build_examples(rows: list[dict], tok, cfg) -> list[dict]:
    """Tokenised SFT examples with prompt tokens masked to -100."""
    end = tok.eos_token  # "<|im_end|>" for Qwen2.5-Instruct: the end-of-turn token generation stops on
    out = []
    for r in rows:
        prompt = render(tok, cfg.prompt.template, r["expression"], cfg.prompt.fewshot_examples)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(target_text(r, cfg.sft.target_style) + end, add_special_tokens=False)["input_ids"]
        ids = (p_ids + c_ids)[: cfg.sft.max_length]
        labels = ([-100] * len(p_ids) + c_ids)[: cfg.sft.max_length]
        out.append({"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)})
    return out


class PadCollator:
    """Right-pads input_ids/labels/attention_mask for teacher-forced training."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, feats):
        import torch

        n = max(len(f["input_ids"]) for f in feats)
        def pad(key, value):
            return torch.tensor([f[key] + [value] * (n - len(f[key])) for f in feats])
        return {"input_ids": pad("input_ids", self.pad_id), "labels": pad("labels", -100),
                "attention_mask": pad("attention_mask", 0)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    setup_logging()

    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    from p2.model import load_for_training, load_tokenizer

    run_dir = Path(args.run_dir)
    cfg = load_resolved(run_dir / "config.yaml")
    s = cfg.sft
    if not s.enabled:
        raise SystemExit("sft.enabled is false in this config")
    seed_everything(cfg.seed)
    tok = load_tokenizer()
    train, splits = training_rows(cfg)
    assert_no_leakage(train, splits["validation"], splits["test"])
    ds = Dataset.from_list(build_examples(train, tok, cfg))
    print(f"SFT: {len(ds)} training examples, target style {s.target_style}")
    print("Example target:", repr(target_text(train[0], s.target_style)))

    model = load_for_training(cfg.lora)
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    targs = TrainingArguments(
        output_dir=str(run_dir / "checkpoints_sft"), num_train_epochs=s.epochs, learning_rate=s.learning_rate,
        lr_scheduler_type=s.lr_scheduler_type, warmup_ratio=s.warmup_ratio, weight_decay=s.weight_decay,
        per_device_train_batch_size=s.per_device_train_batch_size,
        gradient_accumulation_steps=s.gradient_accumulation_steps, logging_steps=s.logging_steps,
        save_strategy="no", report_to="none", seed=cfg.seed, data_seed=cfg.seed, remove_unused_columns=False,
        bf16=bool(torch.cuda.is_available() and bf16), fp16=bool(torch.cuda.is_available() and not bf16),
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=PadCollator(tok.pad_token_id))
    reset_peak_memory()
    with Timer() as t:
        trainer.train()
    model.save_pretrained(run_dir / "adapter_sft")
    write_json(run_dir / "logs" / "sft_log_history.json", trainer.state.log_history)
    stats_path = run_dir / "stats.json"
    stats = read_json(stats_path) if stats_path.exists() else {}
    stats.update({"sft_seconds": t.seconds, "sft_steps": trainer.state.global_step,
                  "sft_peak_mem_gb": peak_memory_gb()})
    write_json(stats_path, stats)
    print(f"SFT done in {t.seconds / 60:.1f} min; adapter saved to {run_dir / 'adapter_sft'}")


if __name__ == "__main__":
    main()
