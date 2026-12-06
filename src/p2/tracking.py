"""Run directories and the results ledger (``results/results.csv``).

Run layout::

    runs/<YYYYmmdd-HHMMSS>_<name>/
        config.yaml        resolved config (+ _config_hash)
        env.json           library versions, git commit, GPU
        stages/*.done      completed pipeline stages (for resume)
        adapter_sft/       SFT-only adapter (if SFT enabled)
        adapter_final/     adapter after the last GRPO step
        adapter_best/      best periodic-validation adapter (if enabled)
        selected_adapter.txt
        logs/              log_history JSON, completion samples, validation history
        stats.json         wall-clock, peak memory, GPU, seed, commit
        eval/<stage>/      predictions.csv, traces.jsonl, summary.json, metrics.json, examples.md
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Any

from p2.config import RunConfig, save_config
from p2.utils import REPO_ROOT, git_commit, gpu_info, library_versions, read_json, write_json

DEFAULT_LEDGER = Path(os.environ.get("P2_LEDGER", str(REPO_ROOT / "results" / "results.csv")))

LEDGER_COLUMNS = [
    "timestamp", "run_name", "run_dir", "stage", "config_hash", "git_commit", "seed", "prompt",
    "lora_r", "lora_alpha", "lora_targets", "trainable_params", "sft_used", "grpo_steps",
    "max_completion_length", "max_new_tokens", "num_generations", "temperature", "beta", "rewards",
    "val_acc", "val_acc_easy", "val_acc_medium", "val_acc_hard", "format_failure_rate",
    "mean_new_tokens", "train_time_min", "peak_mem_gb", "gpu",
]


def init_run(cfg: RunConfig, runs_root: Path | str = REPO_ROOT / "runs") -> Path:
    """Create a new run directory and save the resolved config and environment."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(runs_root) / f"{stamp}_{cfg.name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "stages").mkdir()
    (run_dir / "logs").mkdir()
    save_config(cfg, run_dir / "config.yaml")
    (run_dir / "config_hash.txt").write_text(cfg.hash() + "\n")
    write_json(run_dir / "env.json", {"versions": library_versions(), "git": git_commit(), **gpu_info()})
    return run_dir


def stage_done(run_dir: Path, stage: str) -> bool:
    return (Path(run_dir) / "stages" / f"{stage}.done").exists()


def mark_done(run_dir: Path, stage: str) -> None:
    p = Path(run_dir) / "stages" / f"{stage}.done"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


def find_resumable(cfg: RunConfig, runs_root: Path | str) -> Path | None:
    """Latest unfinished run with the same name AND config hash (used by SLURM requeue / --auto-resume)."""
    runs_root = Path(runs_root)
    if not runs_root.exists():
        return None
    for run_dir in sorted(runs_root.glob(f"*_{cfg.name}"), reverse=True):
        hash_file = run_dir / "config_hash.txt"
        if not hash_file.exists() or hash_file.read_text().strip() != cfg.hash():
            continue
        if stage_done(run_dir, "complete"):
            return None  # the latest matching run already finished; start a fresh one
        return run_dir
    return None


def append_ledger(run_dir: Path | str, stage: str, eval_dir: Path | str, adapter_params: int,
                  ledger: Path | str = DEFAULT_LEDGER) -> dict[str, Any]:
    """Append one evaluated stage (base / sft_only / grpo) of a run to the ledger."""
    from p2.config import load_resolved

    run_dir, ledger = Path(run_dir), Path(ledger)
    cfg = load_resolved(run_dir / "config.yaml")
    summary = read_json(Path(eval_dir) / "summary.json")
    stats_path = run_dir / "stats.json"
    stats = read_json(stats_path) if stats_path.exists() else {}
    t = stats.get("grpo_seconds", 0) + (stats.get("sft_seconds", 0) if stage != "base" else 0)
    row = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": cfg.name, "run_dir": str(run_dir), "stage": stage, "config_hash": cfg.hash(),
        "git_commit": git_commit()["commit"][:10], "seed": cfg.seed, "prompt": cfg.prompt.template,
        "lora_r": cfg.lora.r if stage != "base" else "", "lora_alpha": cfg.lora.alpha if stage != "base" else "",
        "lora_targets": "+".join(cfg.lora.target_modules) if stage != "base" else "",
        "trainable_params": adapter_params, "sft_used": cfg.sft.enabled and stage != "base",
        "grpo_steps": stats.get("grpo_steps", "") if stage == "grpo" else "",
        "max_completion_length": cfg.grpo.max_completion_length if stage == "grpo" else "",
        "max_new_tokens": cfg.inference.max_new_tokens, "num_generations": cfg.grpo.num_generations,
        "temperature": cfg.grpo.temperature, "beta": cfg.grpo.beta,
        "rewards": "+".join(f"{r.name}:{r.weight}" for r in cfg.rewards),
        "val_acc": summary.get("accuracy"), "val_acc_easy": summary.get("accuracy_easy"),
        "val_acc_medium": summary.get("accuracy_medium"), "val_acc_hard": summary.get("accuracy_hard"),
        "format_failure_rate": summary.get("format_failure_rate"),
        "mean_new_tokens": summary.get("mean_new_tokens"),
        "train_time_min": round(t / 60, 2) if t else "",
        "peak_mem_gb": stats.get("peak_mem_gb", ""), "gpu": summary.get("gpu_name") or "cpu",
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a", newline="") as f:
        _lock(f)  # several SLURM jobs may append at the same time
        try:
            new = f.tell() == 0 and ledger.stat().st_size == 0
            w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)
            f.flush()
        finally:
            _unlock(f)
    return row


def _lock(f) -> None:
    try:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
    except ImportError:  # non-POSIX
        pass


def _unlock(f) -> None:
    try:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except ImportError:
        pass


def read_ledger(ledger: Path | str = DEFAULT_LEDGER) -> list[dict]:
    ledger = Path(ledger)
    if not ledger.exists():
        return []
    with open(ledger, newline="") as f:
        return list(csv.DictReader(f))
