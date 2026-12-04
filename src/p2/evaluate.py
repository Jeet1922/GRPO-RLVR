"""Evaluation of trace files: accuracy, format failures, error breakdown, examples.

    python -m p2.evaluate --traces runs/<run>/eval/validation/traces.jsonl --out runs/<run>/eval/validation
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from p2.parser import INVALID

ERROR_TYPES = ["correct", "wrong_number", "no_final", "multiple_final", "bad_final_line", "truncated"]


def classify(rec: dict) -> str:
    """Error category for one trace record."""
    text = rec.get("completion", "")
    pred = rec.get("prediction", INVALID)
    if pred != INVALID:
        if "answer" not in rec:
            return "valid"
        return "correct" if pred == rec["answer"] else "wrong_number"
    if rec.get("hit_token_limit"):
        return "truncated"
    n = text.count("FINAL:")
    if n == 0:
        return "no_final"
    if n > 1:
        return "multiple_final"
    return "bad_final_line"


def load_traces(path: Path | str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_metrics(records: list[dict]) -> dict[str, Any]:
    """Accuracy overall/per difficulty, format-failure rate, mean length and error breakdown."""
    from p2.predict import accuracy_summary

    m = accuracy_summary(records)
    m["errors"] = dict(Counter(classify(r) for r in records))
    m["errors_by_difficulty"] = {
        d: dict(Counter(classify(r) for r in records if r["difficulty"] == d)) for d in ("easy", "medium", "hard")
    }
    return m


def pick_examples(records: list[dict], k: int = 2, seed: int = 0) -> dict[str, dict[str, list[dict]]]:
    """Deterministic representative successes and failures per difficulty."""
    rng = random.Random(seed)
    out: dict[str, dict[str, list[dict]]] = {}
    for d in ("easy", "medium", "hard"):
        sub = [r for r in records if r["difficulty"] == d]
        succ = [r for r in sub if r.get("correct")]
        fail = [r for r in sub if not r.get("correct")]
        # Prefer one failure of each error type before repeating a type.
        by_type: dict[str, list[dict]] = {}
        for r in fail:
            by_type.setdefault(classify(r), []).append(r)
        fail_pick = [rng.choice(v) for _, v in sorted(by_type.items())][:k]
        out[d] = {"successes": rng.sample(succ, min(k, len(succ))), "failures": fail_pick}
    return out


def examples_markdown(ex: dict) -> str:
    lines = ["# Representative successes and failures", ""]
    for d, groups in ex.items():
        lines.append(f"## {d}")
        for kind, recs in groups.items():
            for r in recs:
                label = {"successes": "success", "failures": "failure"}.get(kind, kind)
                lines.append(f"**{label}** `{r['id']}`: `{r['expression']}` "
                             f"label={r.get('answer')} pred={r['prediction']} ({classify(r)})")
                lines.append("```")
                lines.append(r["completion"])
                lines.append("```")
        lines.append("")
    return "\n".join(lines)


def metrics_table(rows: list[dict], fmt: str = "markdown") -> str:
    """Comparison table of runs (rows from results.csv) in Markdown or LaTeX."""
    cols = ["run_name", "stage", "trainable_params", "val_acc", "val_acc_easy", "val_acc_medium",
            "val_acc_hard", "format_failure_rate", "train_time_min", "gpu"]
    def cell(r, c):
        v = r.get(c, "")
        try:
            return f"{float(v):.3f}" if c.startswith("val_acc") or c == "format_failure_rate" else str(v)
        except ValueError:
            return str(v)
    if fmt == "markdown":
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        out += ["| " + " | ".join(cell(r, c) for c in cols) + " |" for r in rows]
        return "\n".join(out)
    esc = lambda s: s.replace("_", r"\_")
    out = [r"\begin{tabular}{" + "l" * 2 + "r" * (len(cols) - 2) + "}", r"\toprule",
           " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    out += [" & ".join(esc(cell(r, c)) for c in cols) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=2)
    args = ap.parse_args(argv)
    recs = load_traces(args.traces)
    m = compute_metrics(recs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    if recs and "answer" in recs[0]:
        (out / "examples.md").write_text(examples_markdown(pick_examples(recs, args.k)))
    print(json.dumps({k: v for k, v in m.items() if not isinstance(v, dict)}, indent=2))
    print("Errors:", m["errors"])


if __name__ == "__main__":
    main()
