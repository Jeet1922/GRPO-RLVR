import os
from pathlib import Path

import pytest

from p2.config import ConfigError, load_config
from p2.lora import ParamCapError, assert_under_cap, candidate_configs, count_lora_params_analytic

REFERENCE = [
    (["q_proj", "v_proj"], 8, 540_672),
    (["q_proj", "v_proj"], 14, 946_176),
    (["q_proj", "k_proj", "v_proj"], 8, 737_280),
    (["q_proj", "k_proj", "v_proj", "o_proj"], 6, 811_008),
    (["q_proj", "v_proj"], 16, 1_081_344),
]


@pytest.mark.parametrize("mods,r,expected", REFERENCE)
def test_reference_counts(mods, r, expected):
    assert count_lora_params_analytic(r, mods)[0] == expected


def test_over_cap_rejected():
    n, _ = count_lora_params_analytic(16, ["q_proj", "v_proj"])
    with pytest.raises(ParamCapError):
        assert_under_cap(n)
    assert_under_cap(1_000_000)


def test_config_rejects_over_cap(tmp_path):
    with pytest.raises(ConfigError, match="cap"):
        load_config(Path(__file__).resolve().parents[1] / "configs/baseline.yaml", ["lora.r=16"])


def test_layers_to_transform():
    assert count_lora_params_analytic(8, ["q_proj", "v_proj"], [0, 1])[0] == 540_672 // 12


def test_candidates_all_fit():
    c = candidate_configs()
    assert c and all(x["params"] <= 1_000_000 for x in c)


@pytest.mark.skipif(os.environ.get("P2_LIVE_MODEL") != "1", reason="set P2_LIVE_MODEL=1 to load the real model")
@pytest.mark.parametrize("mods,r,expected", REFERENCE)
def test_live_model_counts(mods, r, expected):
    from p2.lora import count_lora_params_from_model
    from p2.model import load_base_model

    import torch
    model = load_base_model(torch.float32)
    assert count_lora_params_from_model(model, r, mods)[0] == expected
