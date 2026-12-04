import inspect

import pytest

from p2 import prompts
from starter import reward as starter_reward


class FakeTok:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return "|".join(f"{m['role']}:{m['content']}" for m in msgs) + "|assistant:"


def test_starter_matches_reward_messages():
    for e in ["47 + 38", "(43 - 17) * 6", "23 * 14 - 37"]:
        assert prompts.build_messages("starter", e) == starter_reward.messages(e)
    assert prompts.build_messages("starter", "1 + 2")[0]["content"] == (
        "Calculate 1 + 2. Use standard order of operations. Show brief working if helpful. "
        "End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42")


@pytest.mark.parametrize("name", sorted(prompts.TEMPLATES))
def test_templates_take_only_the_expression(name):
    params = prompts.template_parameters(name)
    assert params[0] == "expression"
    assert all(p in {"expression", "examples"} for p in params)
    src = inspect.getsource(prompts.TEMPLATES[name])
    for banned in ["difficulty", "row_id", "['id']", '["id"]', ".id"]:
        assert banned not in src, f"{name} references {banned}"


@pytest.mark.parametrize("name", sorted(prompts.TEMPLATES))
def test_rendering_depends_only_on_expression(name):
    tok = FakeTok()
    ex = [["1 + 1", 2]] if name == "fewshot" else None
    a = prompts.render(tok, name, "12 * 13 - 5", ex)
    assert "12 * 13 - 5" in a and "FINAL:" in a
    for leak in ["hard", "train_", "test_", "val_"]:
        assert leak not in a
    assert a == prompts.render(tok, name, "12 * 13 - 5", ex)


def test_build_messages_signature_has_no_metadata():
    assert list(inspect.signature(prompts.build_messages).parameters) == ["template", "expression", "fewshot_examples"]
