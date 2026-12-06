"""The standalone notebook: built from tools/notebook, and its CPU cells run on synthetic data."""
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "P2_GRPO_full.ipynb"


def test_notebook_is_up_to_date(tmp_path):
    before = NB.read_text()
    subprocess.run([sys.executable, str(ROOT / "tools/notebook/build_nb.py"), str(ROOT)], check=True, capture_output=True)
    assert NB.read_text() == before, "rebuild the notebook: python tools/notebook/build_nb.py"


def _synthetic(work: Path):
    rng = random.Random(0)
    shapes = {"easy": [lambda a, b, c: (f"{a} + {b}", a + b)], "medium": [lambda a, b, c: (f"{a} * {c}", a * c)],
              "hard": [lambda a, b, c: (f"({max(a, b)} - {min(a, b)}) * {c}", abs(a - b) * c)]}
    for split, n, pre in [("train", 1800, "train"), ("validation", 300, "val"), ("test", 600, "test")]:
        with open(work / f"{split}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "expression", "difficulty"] + (["answer"] if split != "test" else []))
            i = 0
            for d in ("easy", "medium", "hard"):
                for _ in range(n // 3):
                    e, a = shapes[d][0](rng.randint(10, 99), rng.randint(10, 99), rng.randint(2, 9))
                    w.writerow([f"{pre}_{i:04d}", e, d] + ([a] if split != "test" else []))
                    i += 1
    (work / "sample_submission.csv").write_text("id,answer\n")


def test_cpu_cells_run(tmp_path, monkeypatch):
    _synthetic(tmp_path)
    monkeypatch.setenv("P2_WORK", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))   # the notebook adds its code folder
    sys.modules.pop("reward", None)
    sys.modules.pop("p2_predict", None)
    g = {"__name__": "__main__"}
    for i, c in enumerate(json.loads(NB.read_text())["cells"]):
        if c["cell_type"] == "code" and "cpu" in c["metadata"].get("tags", []):
            exec(compile("".join(c["source"]), f"cell{i}", "exec"), g)
    assert g["lora_params"](7, g["FINAL"]["lora"]["targets"]) <= 1_000_000
    g["validate"](g["E1"])
    g["validate"](g["FINAL"])
    with pytest.raises(ValueError):
        g["validate"](g["variant"](g["E1"], "bad", {"infer.max_new_tokens": 129}))
    with pytest.raises(AssertionError):
        g["assert_no_leakage"](g["train"] + [g["val"][0]])
    sub = tmp_path / "s.csv"
    sub.write_text("id,answer\n" + "".join(f"{r['id']},1\n" for r in g["test"]))
    assert g["validate_submission"](sub, tmp_path / "data" / "test.csv")["rows"] == 600
    sys.modules.pop("reward", None)
    sys.modules.pop("p2_predict", None)
