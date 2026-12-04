"""Plots and tables for the report.

    python -m p2.analysis --run-dir runs/<run>        # per-run training curves -> <run>/figures
    python -m p2.analysis --compare [--runs a b ...]  # ledger comparison -> reports/figures, reports/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.utils import REPO_ROOT, read_json

TRAIN_METRICS = [
    ("reward", "Mean training reward"),
    ("reward_std", "Mean within-group reward std"),
    ("frac_reward_zero_std", "Fraction of groups with zero reward std"),
    ("completions/mean_length", "Mean completion length (tokens)"),
    ("completions/clipped_ratio", "Fraction of completions hitting the length limit"),
    ("kl", "KL to reference"),
    ("clip_ratio/region_mean", "Clip ratio"),
    ("learning_rate", "Learning rate"),
]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _smooth(y, k: int = 10):
    out, acc = [], []
    for v in y:
        acc.append(v)
        if len(acc) > k:
            acc.pop(0)
        out.append(sum(acc) / len(acc))
    return out


def plot_run(run_dir: Path, out_dir: Path | None = None) -> list[Path]:
    """Training curves (reward, std, zero-std fraction, length, KL, ...) and validation vs step."""
    plt = _plt()
    run_dir = Path(run_dir)
    out_dir = Path(out_dir or run_dir / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = run_dir / "logs" / "log_history.json"
    hist = read_json(hist_path) if hist_path.exists() else []
    written = []
    for key, title in TRAIN_METRICS:
        pts = [(e["global_step"], e[key]) for e in hist if key in e]
        if not pts:
            continue
        x, y = zip(*pts)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(x, y, alpha=0.35, label="raw")
        ax.plot(x, _smooth(list(y)), label="moving avg (10)")
        ax.set_xlabel("optimizer step")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        p = out_dir / (key.replace("/", "_") + ".png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    # per-reward-function means
    keys = sorted({k for e in hist for k in e if k.startswith("rewards/") and k.endswith("/mean")})
    if keys:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for k in keys:
            pts = [(e["global_step"], e[k]) for e in hist if k in e]
            x, y = zip(*pts)
            ax.plot(x, _smooth(list(y)), label=k.split("/")[1])
        ax.set_title("Per-reward-function mean (moving avg)")
        ax.set_xlabel("optimizer step")
        ax.legend()
        fig.tight_layout()
        p = out_dir / "rewards_per_function.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    # training accuracy by difficulty (from our monitor)
    mon = run_dir / "logs" / "reward_monitor.jsonl"
    if mon.exists():
        recs = [json.loads(l) for l in open(mon) if l.strip()]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for d in ("easy", "medium", "hard"):
            pts = [(r["step"], r["train_acc_by_difficulty"][d]) for r in recs if d in r["train_acc_by_difficulty"]]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, _smooth(list(y), 25), label=d)
        ax.set_title("Training sample accuracy by difficulty (moving avg 25)")
        ax.set_xlabel("optimizer step")
        ax.legend()
        fig.tight_layout()
        p = out_dir / "train_acc_by_difficulty.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    val = run_dir / "logs" / "val_history.json"
    if val.exists():
        vh = read_json(val)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        x = [v["global_step"] for v in vh]
        ax.plot(x, [v["accuracy"] for v in vh], "k-o", label="all")
        for d in ("easy", "medium", "hard"):
            ax.plot(x, [v[f"accuracy_{d}"] for v in vh], "--", label=d)
        ax.set_title("Validation accuracy (greedy) vs step")
        ax.set_xlabel("optimizer step")
        ax.legend()
        fig.tight_layout()
        p = out_dir / "val_accuracy_vs_step.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    return written


def compare(run_names: list[str] | None = None, out_root: Path = REPO_ROOT / "reports") -> list[Path]:
    """Per-difficulty validation accuracy bar chart and Markdown/LaTeX tables from the ledger."""
    from p2.evaluate import metrics_table
    from p2.tracking import read_ledger

    plt = _plt()
    rows = read_ledger()
    if run_names:
        rows = [r for r in rows if r["run_name"] in run_names]
    if not rows:
        print("No ledger rows to compare")
        return []
    (out_root / "figures").mkdir(parents=True, exist_ok=True)
    (out_root / "tables").mkdir(parents=True, exist_ok=True)
    labels = [f"{r['run_name']}\n[{r['stage']}]" for r in rows]
    cats = ["val_acc", "val_acc_easy", "val_acc_medium", "val_acc_hard"]
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(rows)), 4))
    w = 0.8 / len(cats)
    for i, c in enumerate(cats):
        ax.bar([j + i * w for j in range(len(rows))], [float(r[c] or 0) for r in rows], w,
               label=c.replace("val_acc_", "").replace("val_acc", "all"))
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(rows))])
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("validation accuracy")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    p = out_root / "figures" / "val_accuracy_by_difficulty.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    (out_root / "tables" / "results.md").write_text(metrics_table(rows, "markdown") + "\n")
    (out_root / "tables" / "results.tex").write_text(metrics_table(rows, "latex") + "\n")
    return [p, out_root / "tables" / "results.md", out_root / "tables" / "results.tex"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--runs", nargs="*")
    args = ap.parse_args(argv)
    if args.run_dir:
        for p in plot_run(Path(args.run_dir)):
            print("wrote", p)
    if args.compare:
        for p in compare(args.runs):
            print("wrote", p)


if __name__ == "__main__":
    main()
