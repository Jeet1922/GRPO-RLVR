"""Data loading, leakage guard, overlap removal, zero-signal filtering and curriculum.

Only ``train.csv`` rows (questions and answers) ever reach a trainer (rules R4, R5).
Validation and test are read for evaluation and for the leakage guard only.
"""

from __future__ import annotations

import csv
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from p2.config import DIFFICULTIES, RunConfig, steps_for_epochs

log = logging.getLogger(__name__)

LABELED_COLUMNS = ["id", "expression", "difficulty", "answer"]
TEST_COLUMNS = ["id", "expression", "difficulty"]


class LeakageError(RuntimeError):
    """A validation or test question reached a training dataset."""


class DataError(ValueError):
    """A CSV does not have the expected structure."""


def normalize_expression(expr: str) -> str:
    return " ".join(str(expr).split())


def load_split(path: Path | str, split: str, expected_size: int | None = None,
               check_balance: bool = True) -> list[dict[str, Any]]:
    """Load one CSV split with type and structure checks."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Copy the starter CSVs into data/ (see data/README.md).")
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)
    labeled = "answer" in cols
    need = LABELED_COLUMNS if labeled else TEST_COLUMNS
    if [c for c in need if c not in cols]:
        raise DataError(f"{path}: expected columns {need}, got {cols}")
    if split in {"train", "validation"} and not labeled:
        raise DataError(f"{path}: {split} split must have an answer column")
    out = []
    for i, row in enumerate(rows):
        if row["difficulty"] not in DIFFICULTIES:
            raise DataError(f"{path} row {i}: bad difficulty {row['difficulty']!r}")
        rec = {"id": row["id"].strip(), "expression": normalize_expression(row["expression"]),
               "difficulty": row["difficulty"]}
        if labeled:
            try:
                rec["answer"] = int(row["answer"])
            except ValueError as e:
                raise DataError(f"{path} row {i}: answer {row['answer']!r} is not an integer") from e
        out.append(rec)
    ids = [r["id"] for r in out]
    if len(set(ids)) != len(ids):
        raise DataError(f"{path}: duplicate ids")
    if expected_size is not None and len(out) != expected_size:
        raise DataError(f"{path}: expected {expected_size} rows, got {len(out)}")
    if check_balance:
        counts = Counter(r["difficulty"] for r in out)
        if len(set(counts[d] for d in DIFFICULTIES)) != 1:
            raise DataError(f"{path}: difficulties not balanced: {dict(counts)}")
    for r in out:
        r["split"] = split
    return out


def load_splits(cfg: RunConfig, need_test: bool = True) -> dict[str, list[dict]]:
    """Load train/validation(/test) with the configured expected sizes."""
    sizes = cfg.data.expected_sizes or {}
    out = {
        "train": load_split(cfg.data.train_path, "train", sizes.get("train")),
        "validation": load_split(cfg.data.validation_path, "validation", sizes.get("validation")),
    }
    if need_test:
        out["test"] = load_split(cfg.data.test_path, "test", sizes.get("test"))
    return out


def assert_no_leakage(train_rows: Iterable[dict], *forbidden: Iterable[dict]) -> None:
    """Raise if any validation/test id or expression is present in a training dataset (rule R5)."""
    train_rows = list(train_rows)
    bad_ids, bad_exprs = set(), set()
    for rows in forbidden:
        for r in rows:
            bad_ids.add(r["id"])
            bad_exprs.add(normalize_expression(r["expression"]))
    for r in train_rows:
        if r.get("split", "train") != "train":
            raise LeakageError(f"Row {r['id']} comes from split {r['split']}")
        if r["id"] in bad_ids:
            raise LeakageError(f"Validation/test id {r['id']} in training data")
        if normalize_expression(r["expression"]) in bad_exprs:
            raise LeakageError(f"Validation/test expression {r['expression']!r} in training data")


def remove_overlap(train: list[dict], *forbidden: list[dict], policy: str = "drop_from_train") -> list[dict]:
    """Drop training rows whose expression also appears in validation/test (logged), or raise."""
    bad = {normalize_expression(r["expression"]) for rows in forbidden for r in rows}
    kept = [r for r in train if normalize_expression(r["expression"]) not in bad]
    dropped = len(train) - len(kept)
    if dropped:
        if policy == "error":
            raise LeakageError(f"{dropped} training expressions also appear in validation/test")
        log.warning("Dropped %d training rows whose expression also appears in validation/test", dropped)
    return kept


def training_rows(cfg: RunConfig) -> tuple[list[dict], dict[str, list[dict]]]:
    """Train rows after overlap removal, plus all splits (for the leakage guard)."""
    splits = load_splits(cfg, need_test=True)
    train = remove_overlap(splits["train"], splits["validation"], splits["test"],
                           policy=cfg.data.on_expression_overlap)
    assert_no_leakage(train, splits["validation"], splits["test"])
    return train, splits


# ---------------------------------------------------------------------------
# Zero-signal filtering
# ---------------------------------------------------------------------------

def load_pass_rates(path: Path | str, train_rows: list[dict]) -> dict[str, float]:
    """Load pass rates produced by scripts/estimate_pass_rates.py and check they are TRAIN only."""
    from p2.utils import read_json

    blob = read_json(path)
    if blob.get("meta", {}).get("split") != "train":
        raise LeakageError(f"{path}: pass rates must be computed on the train split only")
    rates = blob["rates"]
    train_ids = {r["id"] for r in train_rows}
    foreign = set(rates) - train_ids - set(blob["meta"].get("excluded_ids", []))
    if foreign:
        raise LeakageError(f"{path}: pass rates contain non-train ids, e.g. {sorted(foreign)[:3]}")
    return {k: float(v) for k, v in rates.items()}


def apply_filter(rows: list[dict], rates: dict[str, float], cfg: RunConfig, seed: int) -> list[dict]:
    """Drop (or keep only a fraction of) questions whose base pass rate is 0 or 1."""
    f = cfg.filtering
    missing = [r["id"] for r in rows if r["id"] not in rates]
    if missing:
        raise DataError(f"{len(missing)} training rows have no pass rate (e.g. {missing[:3]}); rerun the estimate")
    rng = random.Random(seed)
    kept = []
    for r in rows:
        p = rates[r["id"]]
        zero_signal = p <= f.drop_at_or_below or p >= f.drop_at_or_above
        if not zero_signal:
            kept.append(r)
        elif f.mode == "downweight" and rng.random() < f.downweight_keep_fraction:
            kept.append(r)
    log.info("Filtering (%s): kept %d / %d rows; by difficulty %s", f.mode, len(kept), len(rows),
             dict(Counter(r["difficulty"] for r in kept)))
    if not kept:
        raise DataError("Filtering removed every training row")
    return kept


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------

def weighted_resample(rows: list[dict], weights: dict[str, float], seed: int) -> list[dict]:
    """Resample (with replacement) ``len(rows)`` rows with per-difficulty weights."""
    rng = random.Random(seed)
    w = [float(weights.get(r["difficulty"], 0.0)) for r in rows]
    if sum(w) <= 0:
        raise DataError("All curriculum weights are zero")
    return rng.choices(rows, weights=w, k=len(rows))


def build_phases(rows: list[dict], cfg: RunConfig) -> list[dict[str, Any]]:
    """Return GRPO phases ``[{"name", "rows", "max_steps"}]`` for the configured curriculum."""
    c, g = cfg.curriculum, cfg.grpo

    def steps(n_rows: int, spec: dict) -> int:
        if spec.get("steps") is not None:
            return int(spec["steps"])
        return steps_for_epochs(g, n_rows, float(spec["epochs"]))

    if c.mode == "staged":
        phases = []
        for i, ph in enumerate(c.phases):
            sub = [r for r in rows if r["difficulty"] in ph["difficulties"]]
            if not sub:
                raise DataError(f"Curriculum phase {i} has no rows")
            phases.append({"name": f"phase{i}_{'+'.join(ph['difficulties'])}", "rows": sub,
                           "max_steps": steps(len(sub), ph)})
        return phases
    if c.mode == "weighted":
        rows = weighted_resample(rows, c.weights, cfg.seed)
    spec = {"steps": g.max_steps} if g.max_steps is not None else {"epochs": g.epochs}
    return [{"name": "phase0_all", "rows": rows, "max_steps": steps(len(rows), spec)}]


def stratified_subset(rows: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    """Fixed difficulty-stratified subset (for periodic validation); ``None`` returns all rows."""
    if n is None or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    per = n // len(DIFFICULTIES)
    out = []
    for d in DIFFICULTIES:
        sub = [r for r in rows if r["difficulty"] == d]
        out.extend(rng.sample(sub, min(per, len(sub))))
    return sorted(out, key=lambda r: r["id"])
