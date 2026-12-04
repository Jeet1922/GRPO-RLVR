from p2.parser import INVALID, parse_answer
from starter import reward


def test_reexport_is_identical():
    assert parse_answer is reward.parse_answer
    assert INVALID == reward.INVALID == -999999


def test_starter_self_tests():
    assert parse_answer("43 - 17 = 26\n26 * 6 = 156\nFINAL: 156") == 156
    assert parse_answer("FINAL: 12\nFINAL: 13") == INVALID
    assert parse_answer("FINAL: 12\nmore text") == INVALID
    assert parse_answer("no answer") == INVALID
    assert parse_answer("FINAL: -5") == -5


def test_edge_cases():
    assert parse_answer("") == INVALID
    assert parse_answer("   \n\n") == INVALID
    assert parse_answer(None) == INVALID
    assert parse_answer("FINAL: 42\n\n  ") == 42          # trailing blank lines are fine
    assert parse_answer("FINAL:42") == 42
    assert parse_answer("FINAL: +7") == 7
    assert parse_answer("FINAL: 1234567") == INVALID      # more than 6 digits
    assert parse_answer("FINAL: 12.5") == INVALID
    assert parse_answer("FINAL: 12 apples") == INVALID
    assert parse_answer("The answer is FINAL: 12") == INVALID  # marker not at line start
    assert parse_answer("final: 12") == INVALID
    assert parse_answer("FINAL: 9644") == 9644
