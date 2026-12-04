from pathlib import Path

import pytest

from p2.config import ConfigError, batching_summary, load_config, steps_for_epochs

ROOT = Path(__file__).resolve().parents[1]
GRAY = ROOT / "configs/experiments/GRAY_examples_disabled.yaml"
ALL = sorted(p for p in (ROOT / "configs").rglob("*.yaml") if p != GRAY)


@pytest.mark.parametrize("path", ALL, ids=lambda p: p.name)
def test_every_config_loads(path):
    cfg = load_config(path)
    assert cfg.inference.max_new_tokens <= 128


def test_max_new_tokens_cap():
    with pytest.raises(ConfigError, match="max_new_tokens"):
        load_config(ROOT / "configs/baseline.yaml", ["inference.max_new_tokens=129"])


@pytest.mark.parametrize("override", ["prompt.template=fewshot", "sft.enabled=true sft.target_style=trace"])
def test_gray_area_needs_flag(override):
    with pytest.raises(ConfigError, match="GRAY AREA"):
        load_config(ROOT / "configs/baseline.yaml", override.split())
    load_config(ROOT / "configs/baseline.yaml", override.split() + ["allow_gray_area=true"])


def test_gray_reward_needs_flag():
    with pytest.raises(ConfigError, match="GRAY AREA"):
        load_config(GRAY)
    load_config(GRAY, ["allow_gray_area=true"])


def test_unknown_key_rejected():
    with pytest.raises(ConfigError, match="Unknown config keys"):
        load_config(ROOT / "configs/baseline.yaml", ["grpo.betaa=0.1"])


def test_other_model_rejected():
    with pytest.raises(ConfigError, match="R1"):
        load_config(ROOT / "configs/baseline.yaml", ["model_name=Qwen/Qwen2.5-1.5B-Instruct"])


def test_batch_divisibility():
    with pytest.raises(ConfigError, match="divisible"):
        load_config(ROOT / "configs/baseline.yaml", ["grpo.num_generations=3"])


def test_baseline_batching_matches_starter_readme():
    cfg = load_config(ROOT / "configs/baseline.yaml")
    b = batching_summary(cfg.grpo)
    assert b["completions_per_optimizer_step"] == 8          # "two groups of four"
    assert b["unique_prompts_per_optimizer_step"] == 2
    assert 150 * b["unique_prompts_per_optimizer_step"] == 300  # "300 training prompts in one pass"
    assert steps_for_epochs(cfg.grpo, 1800, 1.0) == 900


def test_num_iterations_reuses_generations():
    cfg = load_config(ROOT / "configs/baseline.yaml", ["grpo.num_iterations=2"])
    assert batching_summary(cfg.grpo)["unique_prompts_per_optimizer_step"] == 1


def test_inheritance_and_hash():
    e3 = load_config(ROOT / "configs/experiments/E3_len128.yaml")
    assert e3.grpo.max_completion_length == 128 and e3.grpo.epochs == 1.0 and e3.lora.r == 8
    a = load_config(ROOT / "configs/baseline.yaml")
    b = load_config(ROOT / "configs/baseline.yaml", ["name=other"])
    c = load_config(ROOT / "configs/baseline.yaml", ["grpo.beta=0.04"])
    assert a.hash() == b.hash() != c.hash()


def test_save_and_reload(tmp_path):
    from p2.config import load_resolved, save_config
    cfg = load_config(ROOT / "configs/experiments/E8_rewards.yaml")
    save_config(cfg, tmp_path / "c.yaml")
    again = load_resolved(tmp_path / "c.yaml")
    assert again == cfg and again.hash() == cfg.hash()
