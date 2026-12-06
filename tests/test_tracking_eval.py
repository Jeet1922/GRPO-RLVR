import json
from pathlib import Path

from p2.config import load_config
from p2.evaluate import classify, compute_metrics, examples_markdown, metrics_table, pick_examples
from p2.predict import accuracy_summary, write_outputs
from p2.tracking import append_ledger, init_run, read_ledger

ROOT = Path(__file__).resolve().parents[1]


def recs():
    return [
        {"id": "v0", "expression": "1 + 2", "difficulty": "easy", "completion": "FINAL: 3", "prediction": 3,
         "answer": 3, "correct": True, "num_new_tokens": 4, "hit_token_limit": False},
        {"id": "v1", "expression": "3 * 4", "difficulty": "medium", "completion": "FINAL: 11", "prediction": 11,
         "answer": 12, "correct": False, "num_new_tokens": 4, "hit_token_limit": False},
        {"id": "v2", "expression": "(9 - 4) * 3", "difficulty": "hard", "completion": "9 - 4 = 5\n5 * 3",
         "prediction": -999999, "answer": 15, "correct": False, "num_new_tokens": 64, "hit_token_limit": True},
        {"id": "v3", "expression": "(9 - 5) * 3", "difficulty": "hard", "completion": "FINAL: 1\nFINAL: 12",
         "prediction": -999999, "answer": 12, "correct": False, "num_new_tokens": 9, "hit_token_limit": False},
    ]


def test_classify_and_metrics():
    r = recs()
    assert [classify(x) for x in r] == ["correct", "wrong_number", "truncated", "multiple_final"]
    m = compute_metrics(r)
    assert m["accuracy"] == 0.25 and m["accuracy_easy"] == 1.0 and m["accuracy_hard"] == 0.0
    assert m["format_failure_rate"] == 0.5
    ex = pick_examples(r, k=2)
    assert ex["easy"]["successes"][0]["id"] == "v0"
    assert "failure" in examples_markdown(ex)


def test_run_dir_and_ledger(tmp_path):
    cfg = load_config(ROOT / "configs/baseline.yaml")
    run = init_run(cfg, tmp_path / "runs")
    assert (run / "config.yaml").exists() and (run / "env.json").exists()
    summary = write_outputs(recs(), run / "eval" / "grpo", None, {"gpu_name": "TestGPU", "lora_params": 540672})
    assert summary["accuracy"] == accuracy_summary(recs())["accuracy"]
    assert (run / "eval/grpo/predictions.csv").read_text().splitlines()[0] == "id,answer"
    (run / "stats.json").write_text(json.dumps({"grpo_seconds": 120, "grpo_steps": 150, "peak_mem_gb": 5.0}))
    ledger = tmp_path / "results.csv"
    row = append_ledger(run, "grpo", run / "eval" / "grpo", 540672, ledger=ledger)
    append_ledger(run, "grpo", run / "eval" / "grpo", 540672, ledger=ledger)
    rows = read_ledger(ledger)
    assert len(rows) == 2 and rows[0]["trainable_params"] == "540672" and rows[0]["grpo_steps"] == "150"
    assert row["train_time_min"] == 2.0
    assert "E1\\_baseline" in metrics_table(rows, "latex")


def test_find_resumable(tmp_path):
    import time

    from p2.tracking import find_resumable, mark_done

    cfg = load_config(ROOT / "configs/baseline.yaml")
    other = load_config(ROOT / "configs/baseline.yaml", ["grpo.beta=0.05"])
    assert find_resumable(cfg, tmp_path) is None
    run = init_run(cfg, tmp_path)
    assert find_resumable(cfg, tmp_path) == run           # unfinished, same name + hash
    assert find_resumable(other, tmp_path) is None         # same name, different config
    mark_done(run, "complete")
    assert find_resumable(cfg, tmp_path) is None           # finished: start a new run
    time.sleep(1.1)
    run2 = init_run(cfg, tmp_path)
    assert find_resumable(cfg, tmp_path) == run2


def test_ledger_header_written_once(tmp_path):
    cfg = load_config(ROOT / "configs/baseline.yaml")
    run = init_run(cfg, tmp_path / "runs")
    write_outputs(recs(), run / "eval" / "base", None, {"lora_params": 0})
    ledger = tmp_path / "l.csv"
    for _ in range(3):
        append_ledger(run, "base", run / "eval" / "base", 0, ledger=ledger)
    lines = ledger.read_text().splitlines()
    assert len(lines) == 4 and lines[0].startswith("timestamp,")
