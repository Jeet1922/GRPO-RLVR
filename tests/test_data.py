from pathlib import Path

import pytest

from p2.config import load_config
from p2.data import (DataError, LeakageError, apply_filter, assert_no_leakage, build_phases, load_pass_rates,
                     load_split, remove_overlap, stratified_subset, training_rows)

ROOT = Path(__file__).resolve().parents[1]


def cfg_for(tmp, *extra):
    return load_config(ROOT / "configs/baseline.yaml", [
        f"data.train_path={tmp}/train.csv", f"data.validation_path={tmp}/validation.csv",
        f"data.test_path={tmp}/test.csv", "data.expected_sizes={train: 6, validation: 3, test: 3}", *extra])


def test_load_and_sizes(tiny_data):
    tmp, *_ = tiny_data
    rows = load_split(tmp / "train.csv", "train", 6)
    assert len(rows) == 6 and rows[0]["answer"] == 3 and rows[0]["split"] == "train"
    with pytest.raises(DataError, match="expected 7"):
        load_split(tmp / "train.csv", "train", 7)
    test = load_split(tmp / "test.csv", "test", 3)
    assert "answer" not in test[0]


def test_unbalanced_rejected(tiny_data, tmp_path):
    from conftest import write_csv
    _, train, *_ = tiny_data
    write_csv(tmp_path / "bad.csv", train[:5])
    with pytest.raises(DataError, match="balanced"):
        load_split(tmp_path / "bad.csv", "train")


def test_leakage_guard_catches_injected_validation_row(tiny_data):
    tmp, *_ = tiny_data
    cfg = cfg_for(tmp)
    train, splits = training_rows(cfg)
    assert_no_leakage(train, splits["validation"], splits["test"])
    with pytest.raises(LeakageError):
        assert_no_leakage(train + [splits["validation"][0]], splits["validation"], splits["test"])
    # Same expression, relabelled as a train row with a new id: still caught.
    sneaky = dict(splits["validation"][1], id="train_99", split="train")
    with pytest.raises(LeakageError, match="expression"):
        assert_no_leakage(train + [sneaky], splits["validation"], splits["test"])
    # Test id reused.
    with pytest.raises(LeakageError):
        assert_no_leakage(train + [dict(train[0], id="test_0")], splits["validation"], splits["test"])


def test_overlap_removal(tiny_data):
    _, train, val, test = tiny_data
    train = [dict(r, split="train") for r in train] + [dict(val[0], id="train_x", split="train")]
    kept = remove_overlap(train, val, test)
    assert len(kept) == 6
    with pytest.raises(LeakageError):
        remove_overlap(train, val, test, policy="error")


def test_filter_and_passrate_provenance(tiny_data, tmp_path):
    import json
    tmp, *_ = tiny_data
    cfg = cfg_for(tmp, "filtering.enabled=true")
    train, _ = training_rows(cfg)
    rates = {"train_0": 1.0, "train_1": 0.5, "train_2": 0.0, "train_3": 0.25, "train_4": 0.0, "train_5": 0.125}
    kept = apply_filter(train, rates, cfg, 0)
    assert sorted(r["id"] for r in kept) == ["train_1", "train_3", "train_5"]
    p = tmp_path / "pr.json"
    p.write_text(json.dumps({"meta": {"split": "validation"}, "rates": rates}))
    with pytest.raises(LeakageError):
        load_pass_rates(p, train)
    p.write_text(json.dumps({"meta": {"split": "train"}, "rates": {**rates, "val_0": 0.5}}))
    with pytest.raises(LeakageError):
        load_pass_rates(p, train)


def test_curriculum_phases(tiny_data):
    tmp, *_ = tiny_data
    cfg = cfg_for(tmp, "curriculum.mode=staged",
                  "curriculum.phases=[{difficulties: [easy], steps: 3}, {difficulties: [easy, medium, hard], epochs: 1.0}]")
    train, _ = training_rows(cfg)
    ph = build_phases(train, cfg)
    assert [len(p["rows"]) for p in ph] == [2, 6]
    assert ph[0]["max_steps"] == 3 and ph[1]["max_steps"] == 3  # 6 prompts / 2 prompts per step
    assert all(r["difficulty"] == "easy" for r in ph[0]["rows"])


def test_weighted_curriculum(tiny_data):
    tmp, *_ = tiny_data
    cfg = cfg_for(tmp, "curriculum.mode=weighted", "curriculum.weights={easy: 0, medium: 0, hard: 1}")
    train, _ = training_rows(cfg)
    ph = build_phases(train, cfg)
    assert all(r["difficulty"] == "hard" for r in ph[0]["rows"])


def test_stratified_subset(tiny_data):
    _, train, *_ = tiny_data
    sub = stratified_subset(train, 3, seed=1)
    assert sorted(r["difficulty"] for r in sub) == ["easy", "hard", "medium"]
    assert stratified_subset(train, 3, seed=1) == sub


@pytest.mark.skipif(not (ROOT / "data/train.csv").exists(), reason="starter CSVs not copied into data/")
def test_real_data():
    cfg = load_config(ROOT / "configs/baseline.yaml")
    train, splits = training_rows(cfg)
    assert len(splits["train"]) == 1800 and len(splits["validation"]) == 300 and len(splits["test"]) == 600
    assert_no_leakage(train, splits["validation"], splits["test"])
