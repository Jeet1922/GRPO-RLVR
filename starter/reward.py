"""Starter reward, prompt and answer parser for NYU DL Fall 2026 Project 2.

!!! RECONSTRUCTED FILE !!!
The official ``reward.py`` from ``mp2_fall26_student.zip`` was not available when
this repository was built. This file was rebuilt from the project specification:

* parser: exactly one ``FINAL:`` marker, on the last nonempty line, matching
  ``FINAL:\\s*([+-]?[0-9]{1,6})``; anything else returns ``INVALID = -999999``;
* reward: 1.0 correct, 0.1 valid format but wrong, 0.0 otherwise;
* prompt: a single user message (text below).

BEFORE THE FINAL SUBMISSION, replace this file with the official starter
``reward.py`` (keep the path ``starter/reward.py``) and run ``pytest``. If the
official file differs, the official file wins; ``src/p2/parser.py`` re-exports
whatever is here unchanged.
"""

from __future__ import annotations

import re

INVALID = -999999

_FINAL_RE = re.compile(r"FINAL:\s*([+-]?[0-9]{1,6})")

PROMPT_TEMPLATE = (
    "Calculate {expression}. Use standard order of operations. Show brief working if helpful. "
    "End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42"
)


def messages(expression: str) -> list[dict]:
    """Return the fixed chat messages for one question."""
    return [{"role": "user", "content": PROMPT_TEMPLATE.format(expression=expression)}]


def parse_answer(text) -> int:
    """Parse the integer after the single ``FINAL:`` marker on the last nonempty line."""
    if not isinstance(text, str):
        return INVALID
    if text.count("FINAL:") != 1:
        return INVALID
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return INVALID
    match = _FINAL_RE.fullmatch(lines[-1])
    if match is None:
        return INVALID
    return int(match.group(1))


def _text(completion) -> str:
    if isinstance(completion, list):  # conversational format
        return completion[0]["content"] if completion else ""
    return completion


def reward_func(completions, answer, **kwargs) -> list[float]:
    """1.0 for a correct answer, 0.1 for a valid but wrong answer, 0.0 otherwise."""
    rewards = []
    for completion, target in zip(completions, answer):
        pred = parse_answer(_text(completion))
        if pred == INVALID:
            rewards.append(0.0)
        elif pred == int(target):
            rewards.append(1.0)
        else:
            rewards.append(0.1)
    return rewards


if __name__ == "__main__":
    assert parse_answer("43 - 17 = 26\n26 * 6 = 156\nFINAL: 156") == 156
    assert parse_answer("FINAL: 12\nFINAL: 13") == INVALID
    assert parse_answer("FINAL: 12\nmore text") == INVALID
    assert parse_answer("no answer") == INVALID
    assert parse_answer("FINAL: -5") == -5
    assert reward_func(["FINAL: 3", "FINAL: 4", "x"], [3, 3, 3]) == [1.0, 0.1, 0.0]
    print("reward.py self-tests passed")
