"""GRPO training of the LoRA adapter with TRL 0.18.1 ``GRPOTrainer``.

    python -m p2.train_grpo --run-dir runs/<run> [--resume]

Every setting comes from ``<run>/config.yaml``. Every GRPOConfig key is checked against
the installed ``GRPOConfig`` signature, so a typo or a version mismatch fails at start-up.

Notes on TRL 0.18.1 behaviour (read from ``trl/trainer/grpo_trainer.py``):
* reward functions get ``prompts, completions, completion_ids`` and every dataset column
  as keyword arguments; rewards are combined with ``reward_weights``;
* the KL reference model for a PEFT model is the base model with the adapter disabled,
  so after an SFT warm start the KL term still pulls towards the frozen base model;
* logged metrics include ``reward``, ``reward_std``, ``frac_reward_zero_std``,
  ``rewards/<fn>/mean``, ``completions/mean_length``, ``completions/clipped_ratio``,
  ``kl`` (only when beta != 0) and ``clip_ratio/region_mean``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from p2.config import RunConfig, batching_summary, load_resolved
from p2.data import apply_filter, assert_no_leakage, build_phases, load_pass_rates, stratified_subset, training_rows
from p2.parser import parse_answer
from p2.prompts import render
from p2.rewards import _text, build_rewards
from p2.utils import (Timer, git_commit, gpu_info, peak_memory_gb, read_json, reset_peak_memory, seed_everything,
                      setup_logging, write_json)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reward monitor: per-difficulty training accuracy, own zero-std fraction, samples
# ---------------------------------------------------------------------------

class RewardMonitor:
    """Wraps the first reward function to log extra statistics on each generation batch."""

    def __init__(self, fns, weights, num_generations: int, log_dir: Path, sample_every: int, num_samples: int):
        self.fns, self.weights, self.G = fns, weights, num_generations
        self.log_dir = log_dir
        self.sample_every, self.num_samples = sample_every, num_samples
        self.state = None  # set to trainer.state
        self.step_offset = 0
        self._last_sample_step = -1

    @property
    def step(self) -> int:
        return self.step_offset + (self.state.global_step if self.state is not None else 0)

    def wrap(self, fn):
        def monitored(*args, **kwargs):
            out = fn(*args, **kwargs)
            try:
                self.record(kwargs)
            except Exception:  # monitoring must never kill training, but must be visible
                log.exception("RewardMonitor failed")
            return out

        monitored.__name__ = fn.__name__
        return monitored

    def record(self, kw: dict) -> None:
        completions, answers = kw["completions"], kw["answer"]
        diffs = kw.get("difficulty", ["?"] * len(completions))
        totals = [0.0] * len(completions)
        call_kw = {k: v for k, v in kw.items() if k not in {"completions", "answer"}}
        for fn, w in zip(self.fns, self.weights):
            for i, r in enumerate(fn(completions=completions, answer=answers, **call_kw)):
                totals[i] += w * r
        preds = [parse_answer(_text(c)) for c in completions]
        correct = [int(p == int(a)) for p, a in zip(preds, answers)]
        groups = [totals[i:i + self.G] for i in range(0, len(totals), self.G)]
        zero = [statistics.pstdev(g) < 1e-8 for g in groups if len(g) == self.G]
        by_d: dict[str, list[int]] = defaultdict(list)
        for d, c in zip(diffs, correct):
            by_d[d].append(c)
        rec = {"step": self.step, "n": len(completions), "reward_mean": sum(totals) / len(totals),
               "train_acc": sum(correct) / len(correct),
               "frac_zero_std_groups": sum(zero) / len(zero) if zero else None,
               "train_acc_by_difficulty": {d: sum(v) / len(v) for d, v in by_d.items()},
               "format_rate": sum(p != -999999 for p in preds) / len(preds)}
        with open(self.log_dir / "reward_monitor.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.sample_every and self.step % self.sample_every == 0 and self.step != self._last_sample_step:
            self._last_sample_step = self.step
            with open(self.log_dir / "completion_samples.jsonl", "a") as f:
                for i in range(min(self.num_samples, len(completions))):
                    f.write(json.dumps({"step": self.step, "expression": kw.get("expression", ["?"])[i],
                                        "difficulty": diffs[i], "answer": int(answers[i]),
                                        "completion": _text(completions[i]), "reward": totals[i]}) + "\n")


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def make_callbacks(cfg: RunConfig, run_dir: Path, tokenizer, val_rows: list[dict], phase_name: str,
                   step_offset: int, monitor: RewardMonitor):
    from transformers import TrainerCallback

    from p2.predict import accuracy_summary, predict_rows

    log_dir = run_dir / "logs"

    class LogHistoryCallback(TrainerCallback):
        """Write ``trainer.state.log_history`` to disk on every log (survives disconnects)."""

        def on_log(self, args, state, control, **kwargs):
            write_json(log_dir / f"log_history_{phase_name}.json",
                       [{**e, "global_step": e.get("step", state.global_step) + step_offset, "phase": phase_name}
                        for e in state.log_history])

    class PeriodicValidation(TrainerCallback):
        """Exact greedy inference on (a fixed subset of) validation; keeps the best adapter."""

        def __init__(self):
            best_path = log_dir / "val_best.json"
            self.best = read_json(best_path)["accuracy"] if best_path.exists() else -1.0

        def _run(self, state, model):
            step = state.global_step + step_offset
            hist_path = log_dir / "val_history.json"
            hist = read_json(hist_path) if hist_path.exists() else []
            if any(h["global_step"] == step for h in hist):
                return
            inf = cfg.inference
            recs = predict_rows(model, tokenizer, val_rows, cfg.prompt.template, cfg.prompt.fewshot_examples,
                                inf.max_new_tokens, inf.batch_size, inf.repetition_penalty)
            s = accuracy_summary(recs)
            entry = {"global_step": step, "phase": phase_name, **s}
            hist.append(entry)
            write_json(hist_path, hist)
            print(f"[val step {step}] acc={s['accuracy']:.4f} easy={s['accuracy_easy']:.3f} "
                  f"medium={s['accuracy_medium']:.3f} hard={s['accuracy_hard']:.3f} "
                  f"format_fail={s['format_failure_rate']:.3f}", flush=True)
            if s["accuracy"] > self.best:
                self.best = s["accuracy"]
                model.save_pretrained(run_dir / "adapter_best")
                write_json(log_dir / "val_best.json", entry)

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step % cfg.validation.every_steps == 0:
                self._run(state, model)

        def on_train_end(self, args, state, control, model=None, **kwargs):
            self._run(state, model)

    cbs = [LogHistoryCallback()]
    if cfg.validation.enabled:
        cbs.append(PeriodicValidation())
    return cbs


# ---------------------------------------------------------------------------
# GRPOConfig construction
# ---------------------------------------------------------------------------

def grpo_config_kwargs(cfg: RunConfig, output_dir: Path, max_steps: int, reward_weights: list[float]) -> dict:
    import torch

    g = cfg.grpo
    dtype_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    kw: dict[str, Any] = dict(
        output_dir=str(output_dir), max_steps=max_steps, learning_rate=g.learning_rate,
        lr_scheduler_type=g.lr_scheduler_type, warmup_ratio=g.warmup_ratio, weight_decay=g.weight_decay,
        max_grad_norm=g.max_grad_norm, optim=g.optim,
        per_device_train_batch_size=g.per_device_train_batch_size,
        gradient_accumulation_steps=g.gradient_accumulation_steps,
        num_generations=g.num_generations, temperature=g.temperature, top_p=g.top_p, top_k=g.top_k,
        repetition_penalty=g.repetition_penalty, beta=g.beta, epsilon=g.epsilon, epsilon_high=g.epsilon_high,
        delta=g.delta, loss_type=g.loss_type, num_iterations=g.num_iterations,
        max_prompt_length=g.max_prompt_length, max_completion_length=g.max_completion_length,
        scale_rewards=g.scale_rewards, mask_truncated_completions=g.mask_truncated_completions,
        gradient_checkpointing=g.gradient_checkpointing, shuffle_dataset=g.shuffle_dataset,
        logging_steps=g.logging_steps, save_strategy="steps", save_steps=cfg.checkpoint.save_steps,
        save_total_limit=cfg.checkpoint.save_total_limit, seed=cfg.seed, data_seed=cfg.seed,
        report_to="none", reward_weights=reward_weights, remove_unused_columns=False, log_completions=False,
        bf16=bool(torch.cuda.is_available() and dtype_bf16),
        fp16=bool(torch.cuda.is_available() and not dtype_bf16),
    )
    if g.steps_per_generation is not None:
        kw["steps_per_generation"] = g.steps_per_generation
    kw.update(g.extra)
    return kw


def check_kwargs_exist(cls, kw: dict) -> None:
    """Fail loudly if any kwarg is not an argument of ``cls`` in the installed version."""
    params = set(inspect.signature(cls.__init__).parameters)
    unknown = sorted(set(kw) - params)
    if unknown:
        raise TypeError(f"{cls.__name__} in the installed TRL has no arguments {unknown}")


def load_adapter_weights(model, adapter_dir: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    res = set_peft_model_state_dict(model, load_file(str(adapter_dir / "adapter_model.safetensors")))
    if getattr(res, "unexpected_keys", None):
        raise RuntimeError(f"Unexpected keys loading {adapter_dir}: {res.unexpected_keys[:5]}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    setup_logging()

    from datasets import Dataset
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    from p2.model import load_for_training, load_tokenizer

    run_dir = Path(args.run_dir)
    cfg = load_resolved(run_dir / "config.yaml")
    seed_everything(cfg.seed)
    g = cfg.grpo
    log_dir = run_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    ckpt_root = Path(cfg.checkpoint.dir) if cfg.checkpoint.dir else run_dir / "checkpoints"

    tok = load_tokenizer()
    train, splits = training_rows(cfg)
    if cfg.filtering.enabled:
        rates = load_pass_rates(cfg.filtering.pass_rates_path, splits["train"])
        train = apply_filter(train, rates, cfg, cfg.seed)
    phases = build_phases(train, cfg)

    # Datasets: rendered prompt text, label, and metadata columns (metadata is never in the prompt).
    max_prompt = 0
    for ph in phases:
        assert_no_leakage(ph["rows"], splits["validation"], splits["test"])
        recs = []
        for r in ph["rows"]:
            prompt = render(tok, cfg.prompt.template, r["expression"], cfg.prompt.fewshot_examples)
            max_prompt = max(max_prompt, len(tok(prompt, add_special_tokens=False)["input_ids"]))
            recs.append({"prompt": prompt, "answer": int(r["answer"]), "difficulty": r["difficulty"],
                         "id": r["id"], "expression": r["expression"]})
        ph["dataset"] = Dataset.from_list(recs)
    if max_prompt > g.max_prompt_length:
        raise ValueError(f"Longest prompt is {max_prompt} tokens > grpo.max_prompt_length={g.max_prompt_length}; "
                         "TRL would silently truncate it on the left")

    b = batching_summary(g)
    print("GRPO batching (TRL 0.18.1 semantics):")
    for k, v in b.items():
        print(f"  {k}: {v:g}")
    for ph in phases:
        n = len(ph["rows"])
        print(f"  phase {ph['name']}: {n} prompts, {ph['max_steps']} optimizer steps = "
              f"{ph['max_steps'] * b['unique_prompts_per_optimizer_step'] / n:.2f} passes "
              f"({n / b['unique_prompts_per_optimizer_step']:g} steps per full pass)")
    print(f"  longest prompt: {max_prompt} tokens (limit {g.max_prompt_length})")

    init_adapter = str(run_dir / "adapter_sft") if cfg.sft.enabled else None
    if init_adapter and not Path(init_adapter).exists():
        raise FileNotFoundError(f"SFT is enabled but {init_adapter} is missing; run train_sft first")
    model = load_for_training(cfg.lora, init_adapter=init_adapter)

    fns, weights = build_rewards(cfg.rewards, tokenizer=tok, max_completion_length=g.max_completion_length)
    monitor = RewardMonitor(fns, weights, g.num_generations, log_dir,
                            cfg.logging.sample_every_steps, cfg.logging.num_samples)
    train_fns = [monitor.wrap(fns[0])] + fns[1:]
    print("Rewards:", [(f.__name__, w) for f, w in zip(fns, weights)])

    val_rows = stratified_subset(splits["validation"], cfg.validation.subset, seed=cfg.seed)

    reset_peak_memory()
    offset = 0
    stats_path = run_dir / "stats.json"
    stats = read_json(stats_path) if stats_path.exists() else {}
    with Timer() as timer:
        for ph in phases:
            name = ph["name"]
            done_adapter = run_dir / "phase_adapters" / name
            if (log_dir / f"{name}.done").exists():
                print(f"Phase {name} already complete; loading its adapter")
                load_adapter_weights(model, done_adapter)
                offset += ph["max_steps"]
                continue
            out_dir = ckpt_root / name
            kw = grpo_config_kwargs(cfg, out_dir, ph["max_steps"], weights)
            check_kwargs_exist(GRPOConfig, kw)
            gargs = GRPOConfig(**kw)
            print(f"TRL generation_batch_size={gargs.generation_batch_size} "
                  f"steps_per_generation={gargs.steps_per_generation}")
            trainer = GRPOTrainer(model=model, reward_funcs=train_fns, args=gargs, train_dataset=ph["dataset"],
                                  processing_class=tok,
                                  callbacks=make_callbacks(cfg, run_dir, tok, val_rows, name, offset, monitor))
            monitor.state, monitor.step_offset = trainer.state, offset
            resume_from = get_last_checkpoint(str(out_dir)) if (args.resume and out_dir.exists()) else None
            if resume_from:
                print(f"Resuming phase {name} from {resume_from}")
            trainer.train(resume_from_checkpoint=resume_from)
            monitor.state = None
            write_json(log_dir / f"log_history_{name}.json",
                       [{**e, "global_step": e.get("step", 0) + offset, "phase": name}
                        for e in trainer.state.log_history])
            model.save_pretrained(done_adapter)
            (log_dir / f"{name}.done").write_text("done\n")
            offset += ph["max_steps"]

    model.save_pretrained(run_dir / "adapter_final")
    # Combined log history across phases, for plotting.
    hist = []
    for ph in phases:
        p = log_dir / f"log_history_{ph['name']}.json"
        if p.exists():
            hist.extend(read_json(p))
    write_json(log_dir / "log_history.json", hist)

    stats.update({
        "grpo_seconds": stats.get("grpo_seconds", 0) + timer.seconds if args.resume else timer.seconds,
        "grpo_steps": offset, "peak_mem_gb": max(peak_memory_gb() or 0, stats.get("peak_mem_gb") or 0),
        "seed": cfg.seed, "git": git_commit(), **gpu_info(), "batching": b,
        "phases": [{"name": p["name"], "prompts": len(p["rows"]), "max_steps": p["max_steps"]} for p in phases],
        "longest_prompt_tokens": max_prompt,
    })
    write_json(stats_path, stats)
    print(f"GRPO done: {offset} steps in {timer.seconds / 60:.1f} min, peak memory {stats['peak_mem_gb']} GiB")


if __name__ == "__main__":
    main()
