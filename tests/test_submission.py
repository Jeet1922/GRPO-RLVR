import pytest

from p2.submission import SubmissionError, validate_submission


def make(tmp_path, n=600):
    test = tmp_path / "test.csv"
    test.write_text("id,expression,difficulty\n" + "".join(f"test_{i:04d},1 + 1,easy\n" for i in range(n)))
    return test


def sub(tmp_path, lines, header="id,answer"):
    p = tmp_path / "sub.csv"
    p.write_text(header + "\n" + "\n".join(lines) + "\n")
    return p


def test_valid(tmp_path):
    test = make(tmp_path)
    lines = [f"test_{i:04d},{i if i % 2 else -999999}" for i in range(600)]
    s = validate_submission(sub(tmp_path, lines), test)
    assert s == {"rows": 600, "invalid_sentinel": 300}


def test_wrong_row_count(tmp_path):
    test = make(tmp_path)
    with pytest.raises(SubmissionError, match="600"):
        validate_submission(sub(tmp_path, [f"test_{i:04d},1" for i in range(599)]), test)


def test_wrong_ids(tmp_path):
    test = make(tmp_path)
    lines = [f"test_{i:04d},1" for i in range(600)]
    lines[0], lines[1] = lines[1], lines[0]
    with pytest.raises(SubmissionError, match="id"):
        validate_submission(sub(tmp_path, lines), test)


@pytest.mark.parametrize("bad", ["1.5", "abc", "", "1e3"])
def test_non_integer(tmp_path, bad):
    test = make(tmp_path)
    lines = [f"test_{i:04d},1" for i in range(600)]
    lines[5] = f"test_0005,{bad}"
    with pytest.raises(SubmissionError, match="integer"):
        validate_submission(sub(tmp_path, lines), test)


def test_bad_header(tmp_path):
    test = make(tmp_path)
    with pytest.raises(SubmissionError, match="Header"):
        validate_submission(sub(tmp_path, [f"test_{i:04d},1" for i in range(600)], "id,prediction"), test)
