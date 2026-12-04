"""TRAINING-ONLY arithmetic helpers for the [GRAY AREA] ``step_check`` reward and SFT ``trace`` targets.

This module must never be imported by the inference path (``predict.py``); a test
enforces that. It is only reachable when ``allow_gray_area: true`` is set.
"""

from __future__ import annotations

import re

_BINOP = re.compile(r"^\s*(-?\d+)\s*([+\-*x×])\s*(-?\d+)\s*=\s*(-?\d+)\s*$")
_SHAPES = [
    (re.compile(r"^\s*(\d+)\s*\+\s*(\d+)\s*$"), "add"),
    (re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$"), "sub"),
    (re.compile(r"^\s*(\d+)\s*\*\s*(\d+)\s*$"), "mul"),
    (re.compile(r"^\s*(\d+)\s*\+\s*(\d+)\s*\*\s*(\d+)\s*$"), "add_mul"),
    (re.compile(r"^\s*(\d+)\s*\*\s*(\d+)\s*-\s*(\d+)\s*$"), "mul_sub"),
    (re.compile(r"^\s*\(\s*(\d+)\s*-\s*(\d+)\s*\)\s*\*\s*(\d+)\s*$"), "paren_sub_mul"),
]


def _apply(a: int, op: str, b: int) -> int:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    return a * b


def check_step_lines(text: str) -> tuple[int, int]:
    """Return (number of ``a op b = c`` lines, number of those that are arithmetically correct)."""
    total = correct = 0
    for line in text.splitlines():
        m = _BINOP.match(line)
        if not m:
            continue
        a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        total += 1
        correct += int(_apply(a, op, b) == c)
    return total, correct


def _mul_lines(a: int, b: int) -> list[str]:
    """``a * b`` with the larger two-digit factor split into tens and ones."""
    if a < b:
        a, b = b, a
    if b < 10 or a < 10:
        return [f"{a} * {b} = {a * b}"]
    tens, ones = (b // 10) * 10, b % 10
    lines = [f"{a} * {tens} = {a * tens}"]
    if ones:
        lines += [f"{a} * {ones} = {a * ones}", f"{a * tens} + {a * ones} = {a * b}"]
    return lines


def trace_for(expression: str, answer: int) -> str:
    """Step-by-step target text for one training expression, ending with the FINAL line."""
    for pattern, kind in _SHAPES:
        m = pattern.match(expression)
        if not m:
            continue
        x = [int(v) for v in m.groups()]
        if kind in {"add", "sub"}:
            lines = []
        elif kind == "mul":
            lines = _mul_lines(x[0], x[1]) if x[0] >= 10 and x[1] >= 10 else []
        elif kind == "add_mul":
            p = x[1] * x[2]
            lines = [f"{x[1]} * {x[2]} = {p}", f"{x[0]} + {p} = {x[0] + p}"]
        elif kind == "mul_sub":
            p = x[0] * x[1]
            lines = _mul_lines(x[0], x[1]) + [f"{p} - {x[2]} = {p - x[2]}"]
        else:  # paren_sub_mul
            d = x[0] - x[1]
            lines = [f"{x[0]} - {x[1]} = {d}", f"{d} * {x[2]} = {d * x[2]}"]
        result = int(lines[-1].split("=")[-1]) if lines else None
        if result is not None and result != int(answer):
            raise ValueError(f"Trace for {expression!r} gives {result}, label is {answer}")
        return "\n".join(lines + [f"FINAL: {int(answer)}"])
    raise ValueError(f"Unrecognised expression shape: {expression!r}")
