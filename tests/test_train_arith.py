import pytest

from p2.train_arith import check_step_lines, trace_for


@pytest.mark.parametrize("expr,ans", [("47 + 38", 85), ("83 - 56", 27), ("17 * 6", 102), ("36 + 7 * 8", 92),
                                      ("(43 - 17) * 6", 156), ("23 * 14 - 37", 285), ("67 * 87 - 41", 5788)])
def test_traces_are_correct_and_parse(expr, ans):
    from p2.parser import parse_answer
    t = trace_for(expr, ans)
    assert parse_answer(t) == ans
    total, correct = check_step_lines(t)
    assert total == correct


def test_trace_rejects_wrong_label():
    with pytest.raises(ValueError):
        trace_for("(43 - 17) * 6", 155)
