"""Reward registry with the TRL 0.18.1 reward signature.

TRL 0.18.1 calls each reward as ``f(prompts=..., completions=..., completion_ids=..., **dataset_columns)``
(see ``GRPOTrainer._generate_and_score_completions``), so every function here takes
``completions, answer, **kwargs``. Completions may be strings or conversational lists.
Several rewards are combined by TRL with ``GRPOConfig.reward_weights`` (present in 0.18.1).
"""

from __future__ import annotations

import functools
from typing import Callable

from p2.parser import INVALID, parse_answer
from starter import reward as starter_reward

RewardFn = Callable[..., list[float]]


def _text(completion) -> str:
    if isinstance(completion, list):
        return completion[0]["content"] if completion else ""
    return completion if isinstance(completion, str) else ""


def _named(fn: RewardFn, name: str) -> RewardFn:
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper.__name__ = name
    wrapper.__qualname__ = name
    return wrapper


def make_starter(**_) -> RewardFn:
    """The starter reward itself (1.0 correct / 0.1 valid but wrong / 0.0 invalid)."""
    return _named(starter_reward.reward_func, "starter")


def make_correctness(**_) -> RewardFn:
    """1.0 if the parsed answer equals the label, else 0.0."""

    def correctness(completions, answer, **kwargs):
        return [float(parse_answer(_text(c)) == int(a)) for c, a in zip(completions, answer)]

    return correctness


def make_format(value: float = 0.1, **_) -> RewardFn:
    """``value`` for any parsable ``FINAL:`` line (right or wrong), else 0."""

    def format(completions, answer=None, **kwargs):  # noqa: A001 - name shows up in TRL logs
        return [value if parse_answer(_text(c)) != INVALID else 0.0 for c in completions]

    return format


def make_length_penalty(max_tokens: int = 128, start_frac: float = 0.75, penalty: float = 0.2,
                        tokenizer=None, **_) -> RewardFn:
    """Linear penalty from 0 at ``start_frac * max_tokens`` to ``-penalty`` at ``max_tokens``.

    Length is the completion token count (``completion_ids`` from TRL when available,
    else the tokenizer, else characters / 3.5). Completions that hit the limit never
    reach a FINAL line, so this pushes the policy away from rambling and truncation.
    """
    start = start_frac * max_tokens

    def _len(i, text, completion_ids):
        if completion_ids is not None:
            return len(completion_ids[i])
        if tokenizer is not None:
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])
        return len(text) / 3.5

    def length_penalty(completions, answer=None, completion_ids=None, **kwargs):
        out = []
        for i, c in enumerate(completions):
            n = _len(i, _text(c), completion_ids)
            frac = 0.0 if n <= start else min(1.0, (n - start) / max(1e-9, max_tokens - start))
            out.append(-penalty * frac)
        return out

    return length_penalty


def make_partial_credit(scale: float = 0.3, **_) -> RewardFn:
    """For valid but wrong answers: ``scale * max(0, 1 - |pred - label| / max(|label|, 1))``.

    Reward-hacking risk: the policy can learn to output a cheap estimate (e.g. a
    rounded product) and collect most of this reward without doing exact arithmetic.
    Keep ``scale`` well below the correctness reward.
    """

    def partial_credit(completions, answer, **kwargs):
        out = []
        for c, a in zip(completions, answer):
            p, a = parse_answer(_text(c)), int(a)
            if p == INVALID or p == a:
                out.append(0.0)
            else:
                out.append(scale * max(0.0, 1.0 - abs(p - a) / max(abs(a), 1)))
        return out

    return partial_credit


def make_step_check(value: float = 0.2, **_) -> RewardFn:
    """[GRAY AREA] ``value * (fraction of correct 'a op b = c' lines)``, checked with Python (training only)."""
    from p2.train_arith import check_step_lines

    def step_check(completions, answer=None, **kwargs):
        out = []
        for c in completions:
            total, correct = check_step_lines(_text(c))
            out.append(value * correct / total if total else 0.0)
        return out

    return step_check


REWARD_REGISTRY: dict[str, Callable[..., RewardFn]] = {
    "starter": make_starter,
    "correctness": make_correctness,
    "format": make_format,
    "length_penalty": make_length_penalty,
    "partial_credit": make_partial_credit,
    "step_check": make_step_check,
}


def build_rewards(specs, tokenizer=None, max_completion_length: int | None = None) -> tuple[list[RewardFn], list[float]]:
    """Build reward functions and weights from config ``RewardSpec`` entries."""
    fns, weights = [], []
    for spec in specs:
        params = dict(spec.params)
        if spec.name == "length_penalty":
            params.setdefault("max_tokens", max_completion_length or 128)
            params["tokenizer"] = tokenizer
        fns.append(REWARD_REGISTRY[spec.name](**params))
        weights.append(float(spec.weight))
    return fns, weights


def combined(fns: list[RewardFn], weights: list[float], completions, answer, **kwargs) -> list[float]:
    """Weighted sum of rewards (same as TRL's aggregation), used for logging and pass-rate stats."""
    total = [0.0] * len(completions)
    for fn, w in zip(fns, weights):
        for i, r in enumerate(fn(completions=completions, answer=answer, **kwargs)):
            total[i] += w * r
    return total
