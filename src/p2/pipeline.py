"""Run one experiment end to end, each stage in its own subprocess (frees GPU memory).

    python -m p2.pipeline --config configs/baseline.yaml [--set grpo.beta=0.04] [--runs-root runs]
    python -m p2.pipeline --resume runs/<run>          # continue after a disconnect
    python -m p2.pipeline --config <cfg> --auto-resume # continue the latest unfinished run with the same
                                                       # name and config hash, else start a new one (SLURM requeue)

Stages: SFT (optional) -> eval SFT-only -> GRPO -> select adapter -> eval -> ledger -> plots.
If GRPO and SFT are both disabled the frozen base model is evaluated (E0).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from p2.config import load_config, load_resolved
from p2.tracking import append_ledger, find_resumable, init_run, mark_done, stage_done
from p2.utils import REPO_ROOT, read_json, setup_logging


def _run(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", f"p2.{module}", *args]
    print("+", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT), env.get("PYTHONPATH", "")])
    subprocess.run(cmd, check=True, env=env)


def _evaluate(run_dir: Path, cfg, adapter: str, stage: str) -> None:
    key = f"eval_{stage}"
    if stage_done(run_dir, key):
        return
    out = run_dir / "eval" / stage
    _run("predict", "--config", str(run_dir / "config.yaml"), "--adapter", adapter,
         "--data", cfg.data.validation_path, "--out-dir", str(out), "--label", f"{cfg.name} [{stage}] validation")
    _run("evaluate", "--traces", str(out / "traces.jsonl"), "--out", str(out))
    params = read_json(out / "summary.json")["lora_params"]
    append_ledger(run_dir, stage, out, params)
    mark_done(run_dir, key)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--resume", help="existing run directory to continue")
    ap.add_argument("--auto-resume", action="store_true",
                    help="resume the latest unfinished run with the same name and config hash, if any")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. grpo.beta=0.04")
    ap.add_argument("--runs-root", default=os.environ.get("P2_RUNS_ROOT", str(REPO_ROOT / "runs")))
    args = ap.parse_args(argv)
    setup_logging()

    if args.resume:
        run_dir = Path(args.resume)
        cfg = load_resolved(run_dir / "config.yaml")
    else:
        if not args.config:
            ap.error("--config or --resume is required")
        cfg = load_config(args.config, args.set)
        found = find_resumable(cfg, args.runs_root) if args.auto_resume else None
        if found:
            print(f"Auto-resuming unfinished run {found}", flush=True)
            run_dir, args.resume = found, str(found)
        else:
            run_dir = init_run(cfg, args.runs_root)
    print(f"RUN_DIR={run_dir}", flush=True)

    if cfg.sft.enabled:
        if not stage_done(run_dir, "sft"):
            _run("train_sft", "--run-dir", str(run_dir))
            mark_done(run_dir, "sft")
        _evaluate(run_dir, cfg, str(run_dir / "adapter_sft"), "sft_only")

    if cfg.grpo.enabled:
        if not stage_done(run_dir, "grpo"):
            _run("train_grpo", "--run-dir", str(run_dir), *(["--resume"] if args.resume else []))
            mark_done(run_dir, "grpo")
        best = run_dir / "adapter_best"
        selected = best if cfg.validation.select == "best" and best.exists() else run_dir / "adapter_final"
        (run_dir / "selected_adapter.txt").write_text(str(selected) + "\n")
        print(f"Selected adapter: {selected}")
        _evaluate(run_dir, cfg, str(selected), "grpo")
        _run("analysis", "--run-dir", str(run_dir))
    elif not cfg.sft.enabled:
        (run_dir / "selected_adapter.txt").write_text("none\n")
        _evaluate(run_dir, cfg, "none", "base")
    mark_done(run_dir, "complete")
    print(f"Done. Results in {run_dir} and the results ledger")


if __name__ == "__main__":
    main()
