#!/usr/bin/env python
"""Validate a Kaggle submission CSV against test.csv.

    python scripts/validate_submission.py final/submission.csv data/test.csv
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from p2.submission import SubmissionError, validate_submission  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        stats = validate_submission(sys.argv[1], sys.argv[2])
    except SubmissionError as e:
        sys.exit(f"INVALID SUBMISSION: {e}")
    print(f"Submission OK: {stats['rows']} rows, {stats['invalid_sentinel']} invalid (-999999) answers")
