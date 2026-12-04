"""Registry of fixed prompt templates.

Every template is a function of the expression only (rule R7: the prompt never
depends on the row id or the difficulty label). The template name used for training
is stored in the run config, and ``predict.py`` reads it from there.
"""

from __future__ import annotations

import inspect
from typing import Callable

from starter import reward as starter_reward

_FINAL_INSTRUCTION = "End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42"


def starter(expression: str) -> list[dict]:
    """Exactly the starter prompt (``reward.messages``)."""
    return starter_reward.messages(expression)


def steps(expression: str) -> list[dict]:
    """One operation per line, two-digit products split into tens and ones, then FINAL."""
    content = (
        f"Calculate {expression}. Use standard order of operations. "
        "Work step by step, writing one operation per line in the form a op b = c. "
        "To multiply a two-digit number, split it into tens and ones. "
        + _FINAL_INSTRUCTION
    )
    return [{"role": "user", "content": content}]


def concise(expression: str) -> list[dict]:
    """Minimal working, then FINAL."""
    content = (
        f"Calculate {expression}. Use standard order of operations. "
        "Keep the working very short. " + _FINAL_INSTRUCTION
    )
    return [{"role": "user", "content": content}]


def system(expression: str) -> list[dict]:
    """A system message describing the task, plus the starter user message."""
    return [
        {"role": "system", "content": "You are a careful calculator. You solve integer arithmetic exactly, "
                                      "one operation at a time, and always finish with a line FINAL: <integer>."},
        *starter_reward.messages(expression),
    ]


def fewshot(expression: str, examples: list | tuple = ()) -> list[dict]:
    """[GRAY AREA] Fixed worked examples (from train.csv, answer-only) before the question."""
    msgs: list[dict] = []
    for ex_expr, ex_ans in examples:
        msgs.extend(starter_reward.messages(ex_expr))
        msgs.append({"role": "assistant", "content": f"FINAL: {int(ex_ans)}"})
    msgs.extend(starter_reward.messages(expression))
    return msgs


TEMPLATES: dict[str, Callable[..., list[dict]]] = {
    "starter": starter,
    "steps": steps,
    "concise": concise,
    "system": system,
    "fewshot": fewshot,
}


def build_messages(template: str, expression: str, fewshot_examples: list | None = None) -> list[dict]:
    """Chat messages for one question. Only the expression varies between questions."""
    if template not in TEMPLATES:
        raise KeyError(f"Unknown prompt template {template}")
    if template == "fewshot":
        return fewshot(expression, fewshot_examples or [])
    return TEMPLATES[template](expression)


def render(tokenizer, template: str, expression: str, fewshot_examples: list | None = None) -> str:
    """Prompt text through the tokenizer chat template with ``add_generation_prompt=True`` (as the starter)."""
    return tokenizer.apply_chat_template(
        build_messages(template, expression, fewshot_examples), tokenize=False, add_generation_prompt=True
    )


def template_parameters(template: str) -> list[str]:
    """Parameter names of a template function (used by the tests)."""
    return list(inspect.signature(TEMPLATES[template]).parameters)
