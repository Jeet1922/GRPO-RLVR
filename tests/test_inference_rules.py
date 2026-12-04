"""Static checks on the inference path (rules R6-R8)."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INFERENCE_FILES = ["src/p2/predict.py", "src/p2/prompts.py", "src/p2/parser.py", "src/p2/model.py"]
FORBIDDEN_IMPORTS = {"p2.rewards", "p2.train_arith", "sympy", "numexpr", "openai", "anthropic"}


def imports(path):
    tree = ast.parse((ROOT / path).read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


@pytest.mark.parametrize("path", INFERENCE_FILES)
def test_no_forbidden_imports(path):
    assert not imports(path) & FORBIDDEN_IMPORTS


@pytest.mark.parametrize("path", INFERENCE_FILES)
def test_no_eval(path):
    tree = ast.parse((ROOT / path).read_text())
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not calls & {"eval", "exec"}


def test_generation_is_greedy_and_capped():
    pytest.importorskip("torch")
    from p2.predict import generation_kwargs

    class Tok:
        pad_token_id = 0
    kw = generation_kwargs(Tok(), 128, None)
    assert kw["do_sample"] is False and kw["num_beams"] == 1 and kw["num_return_sequences"] == 1
    with pytest.raises(ValueError):
        generation_kwargs(Tok(), 129, None)


def test_generation_kwargs_without_torch():
    from p2.predict import generation_kwargs

    class Tok:
        pad_token_id = 0
    kw = generation_kwargs(Tok(), 64, 1.0)
    assert kw["max_new_tokens"] == 64 and kw["repetition_penalty"] == 1.0 and kw["do_sample"] is False
    with pytest.raises(ValueError):
        generation_kwargs(Tok(), 200, None)
