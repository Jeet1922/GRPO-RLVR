"""Kaggle submission validation: header, 600 rows, ids identical to test.csv and in order, integer answers."""

from __future__ import annotations

import csv
import re
from pathlib import Path

_INT = re.compile(r"^[+-]?\d+$")


class SubmissionError(ValueError):
    pass


def validate_submission(submission: Path | str, test_csv: Path | str, expected_rows: int | None = 600) -> dict:
    """Raise ``SubmissionError`` on any problem; return simple stats if valid."""
    with open(test_csv, newline="") as f:
        test_ids = [r["id"] for r in csv.DictReader(f)]
    with open(submission, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        rows = list(reader)
    if header != ["id", "answer"]:
        raise SubmissionError(f"Header must be ['id', 'answer'], got {header}")
    if expected_rows is not None and len(rows) != expected_rows:
        raise SubmissionError(f"Expected {expected_rows} rows, got {len(rows)}")
    if len(rows) != len(test_ids):
        raise SubmissionError(f"Submission has {len(rows)} rows, test.csv has {len(test_ids)}")
    invalid = 0
    for i, row in enumerate(rows):
        if len(row) != 2:
            raise SubmissionError(f"Row {i + 2}: expected 2 columns, got {row}")
        rid, ans = row
        if rid != test_ids[i]:
            raise SubmissionError(f"Row {i + 2}: id {rid!r} != test.csv id {test_ids[i]!r} (same order required)")
        if not _INT.match(ans.strip()):
            raise SubmissionError(f"Row {i + 2}: answer {ans!r} is not an integer")
        invalid += int(int(ans) == -999999)
    return {"rows": len(rows), "invalid_sentinel": invalid}
