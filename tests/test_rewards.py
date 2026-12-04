import pytest

from p2.config import RewardSpec
from p2.rewards import REWARD_REGISTRY, build_rewards, combined
from starter import reward as starter_reward

CASES = [
    "26 * 6 = 156\nFINAL: 156",      # correct
    "FINAL: 155",                     # valid, wrong
    "FINAL: 156\nFINAL: 156",         # two FINAL lines
    "26 * 6 = 156",                   # missing FINAL
    "FINAL: 156\nbecause",            # trailing text
    "FINAL: -156",                    # negative, wrong
    "",                               # empty
]
ANS = [156] * len(CASES)


def r(name, **params):
    return REWARD_REGISTRY[name](**params)


def test_starter_matches_original():
    assert r("starter")(CASES, ANS) == starter_reward.reward_func(CASES, ANS)
    assert r("starter")(CASES, ANS) == [1.0, 0.1, 0.0, 0.0, 0.0, 0.1, 0.0]
    assert r("starter").__name__ == "starter"


def test_correctness():
    assert r("correctness")(CASES, ANS) == [1.0, 0, 0, 0, 0, 0, 0]


def test_negative_label():
    assert r("correctness")(["FINAL: -3"], [-3]) == [1.0]


def test_format():
    assert r("format", value=0.1)(CASES, ANS) == [0.1, 0.1, 0, 0, 0, 0.1, 0]


def test_conversational_completions():
    conv = [[{"role": "assistant", "content": c}] for c in CASES]
    assert r("correctness")(conv, ANS) == r("correctness")(CASES, ANS)
    assert r("starter")(conv, ANS) == r("starter")(CASES, ANS)


def test_length_penalty_uses_completion_ids():
    fn = r("length_penalty", max_tokens=100, start_frac=0.5, penalty=0.2)
    out = fn(["a", "b", "c"], [1, 1, 1], completion_ids=[[0] * 10, [0] * 75, [0] * 100])
    assert out[0] == 0.0
    assert out[1] == pytest.approx(-0.1)
    assert out[2] == pytest.approx(-0.2)


def test_length_penalty_char_fallback():
    fn = r("length_penalty", max_tokens=10, start_frac=0.5, penalty=1.0)
    assert fn(["x" * 1000], [1])[0] == pytest.approx(-1.0)
    assert fn([""], [1])[0] == 0.0


def test_partial_credit():
    fn = r("partial_credit", scale=0.5)
    out = fn(["FINAL: 100", "FINAL: 90", "FINAL: 0", "nothing", "FINAL: 300"], [100] * 5)
    assert out[0] == 0.0          # correct gets nothing extra
    assert out[1] == pytest.approx(0.45)
    assert out[2] == 0.0
    assert out[3] == 0.0
    assert out[4] == 0.0          # too far


def test_step_check():
    fn = r("step_check", value=1.0)
    out = fn(["43 - 17 = 26\n26 * 6 = 156\nFINAL: 156", "43 - 17 = 25\n25 * 6 = 150\nFINAL: 150",
              "FINAL: 1", ""], [156] * 4)
    assert out == [1.0, 0.5, 0.0, 0.0]


def test_build_and_combine():
    specs = [RewardSpec("correctness", 1.0), RewardSpec("format", 2.0, {"value": 0.1})]
    fns, w = build_rewards(specs)
    assert [f.__name__ for f in fns] == ["correctness", "format"] and w == [1.0, 2.0]
    assert combined(fns, w, CASES[:2], ANS[:2]) == pytest.approx([1.2, 0.2])
