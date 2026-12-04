import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def write_csv(path, rows, labeled=True):
    cols = ["id", "expression", "difficulty"] + (["answer"] if labeled else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})


@pytest.fixture
def tiny_data(tmp_path):
    """Balanced synthetic splits (2 per difficulty for train, 1 for val/test)."""
    train = [
        {"id": "train_0", "expression": "1 + 2", "difficulty": "easy", "answer": 3},
        {"id": "train_1", "expression": "5 - 4", "difficulty": "easy", "answer": 1},
        {"id": "train_2", "expression": "3 * 4", "difficulty": "medium", "answer": 12},
        {"id": "train_3", "expression": "2 + 3 * 4", "difficulty": "medium", "answer": 14},
        {"id": "train_4", "expression": "12 * 13 - 5", "difficulty": "hard", "answer": 151},
        {"id": "train_5", "expression": "(9 - 4) * 3", "difficulty": "hard", "answer": 15},
    ]
    val = [
        {"id": "val_0", "expression": "7 + 8", "difficulty": "easy", "answer": 15},
        {"id": "val_1", "expression": "6 * 7", "difficulty": "medium", "answer": 42},
        {"id": "val_2", "expression": "(8 - 3) * 2", "difficulty": "hard", "answer": 10},
    ]
    test = [
        {"id": "test_0", "expression": "9 + 9", "difficulty": "easy"},
        {"id": "test_1", "expression": "8 * 8", "difficulty": "medium"},
        {"id": "test_2", "expression": "11 * 12 - 3", "difficulty": "hard"},
    ]
    write_csv(tmp_path / "train.csv", train)
    write_csv(tmp_path / "validation.csv", val)
    write_csv(tmp_path / "test.csv", test, labeled=False)
    return tmp_path, train, val, test
