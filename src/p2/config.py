"""Run configuration: dataclasses, YAML loading with inheritance, CLI overrides, validation.

A YAML file may start with ``inherit: <relative path>``; the parent is loaded first
and the child is deep-merged over it (dicts merge, lists and scalars replace). This
keeps each experiment a one-change diff against its parent.

Overrides use dotted keys, e.g. ``--set grpo.beta=0.04 lora.r=6``. Values are parsed
as YAML, so ``[q_proj, v_proj]`` and ``null`` work.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from p2 import MAX_NEW_TOKENS_CAP, MODEL_NAME, PARAM_CAP
from p2.lora import KNOWN_MODULES, count_lora_params_analytic

log = logging.getLogger(__name__)

DIFFICULTIES = ("easy", "medium", "hard")


class ConfigError(ValueError):
    """Invalid or rule-violating configuration."""


@dataclass
class DataConfig:
    train_path: str = "data/train.csv"
    validation_path: str = "data/validation.csv"
    test_path: str = "data/test.csv"
    expected_sizes: dict = field(default_factory=lambda: {"train": 1800, "validation": 300, "test": 600})
    # What to do when a training expression also appears in validation or test:
    # "drop_from_train" (remove those training rows, logged) or "error".
    on_expression_overlap: str = "drop_from_train"


@dataclass
class PromptConfig:
    template: str = "starter"
    # Only for the [GRAY AREA] "fewshot" template: [[expression, answer], ...] taken from train.csv.
    fewshot_examples: list = field(default_factory=list)


@dataclass
class LoraSpec:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: list = field(default_factory=lambda: ["q_proj", "v_proj"])
    layers_to_transform: Optional[list] = None
    use_rslora: bool = False


@dataclass
class SFTConfig:
    enabled: bool = False
    target_style: str = "answer_only"  # "answer_only" | "trace" ([GRAY AREA])
    epochs: float = 1.0
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    per_device_train_batch_size: int = 16
    gradient_accumulation_steps: int = 1
    max_length: int = 256
    logging_steps: int = 10


@dataclass
class GRPOSettings:
    enabled: bool = True
    # Training length: exactly one of max_steps / epochs (epochs over the unique training prompts).
    max_steps: Optional[int] = 150
    epochs: Optional[float] = None
    learning_rate: float = 2e-5
    lr_scheduler_type: str = "linear"
    warmup_ratio: float = 0.0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    steps_per_generation: Optional[int] = None
    num_generations: int = 4
    temperature: float = 0.9
    top_p: float = 1.0
    top_k: Optional[int] = None
    repetition_penalty: float = 1.0
    beta: float = 0.02
    epsilon: float = 0.2
    epsilon_high: Optional[float] = None
    delta: Optional[float] = None
    loss_type: str = "grpo"
    num_iterations: int = 1
    max_prompt_length: int = 128
    max_completion_length: int = 64
    scale_rewards: bool = True
    mask_truncated_completions: bool = False
    gradient_checkpointing: bool = True
    shuffle_dataset: bool = True
    logging_steps: int = 1
    # Extra GRPOConfig kwargs; every key is checked against the installed GRPOConfig signature.
    extra: dict = field(default_factory=dict)


@dataclass
class RewardSpec:
    name: str = "starter"
    weight: float = 1.0
    params: dict = field(default_factory=dict)


@dataclass
class CurriculumConfig:
    mode: str = "none"  # "none" | "staged" | "weighted"
    # staged: [{difficulties: [easy], epochs: 1.0} or {..., steps: 200}, ...]
    phases: list = field(default_factory=list)
    # weighted: relative sampling weights per difficulty, e.g. {easy: 1, medium: 1, hard: 2}
    weights: dict = field(default_factory=dict)


@dataclass
class FilterConfig:
    enabled: bool = False
    pass_rates_path: str = "results/pass_rates_train.json"
    mode: str = "drop"  # "drop" | "downweight"
    drop_at_or_below: float = 0.0  # pass rate <= this is "always wrong"
    drop_at_or_above: float = 1.0  # pass rate >= this is "always right"
    downweight_keep_fraction: float = 0.25  # downweight: keep this fraction of zero-signal rows
    # Settings for scripts/estimate_pass_rates.py (TRAIN ONLY).
    k: int = 8
    temperature: float = 0.9
    max_new_tokens: int = 128
    batch_questions: int = 16


@dataclass
class CheckpointConfig:
    dir: Optional[str] = None  # default: <run_dir>/checkpoints (point at Google Drive on Colab)
    save_steps: int = 50
    save_total_limit: int = 2


@dataclass
class ValidationConfig:
    enabled: bool = False
    every_steps: int = 100
    subset: Optional[int] = None  # None = all 300; else a fixed, difficulty-stratified subset
    select: str = "final"  # "final" | "best" (best periodic validation accuracy)


@dataclass
class InferenceConfig:
    max_new_tokens: int = 64
    batch_size: int = 8
    # None = use the model's own generation_config value (as the starter does); set 1.0 to match GRPO sampling.
    repetition_penalty: Optional[float] = None


@dataclass
class LoggingConfig:
    sample_every_steps: int = 25
    num_samples: int = 8


@dataclass
class RunConfig:
    name: str = "unnamed"
    description: str = ""
    model_name: str = MODEL_NAME
    seed: int = 42
    allow_gray_area: bool = False
    data: DataConfig = field(default_factory=DataConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    lora: LoraSpec = field(default_factory=LoraSpec)
    sft: SFTConfig = field(default_factory=SFTConfig)
    grpo: GRPOSettings = field(default_factory=GRPOSettings)
    rewards: list = field(default_factory=lambda: [RewardSpec()])
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    filtering: FilterConfig = field(default_factory=FilterConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def hash(self) -> str:
        """Stable short hash of the resolved config (excluding name/description)."""
        d = self.to_dict()
        d.pop("name", None)
        d.pop("description", None)
        blob = json.dumps(d, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml_with_inherit(path: Path | str, _seen: tuple = ()) -> dict:
    path = Path(path).resolve()
    if path in _seen:
        raise ConfigError(f"Circular inherit: {path}")
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping")
    parent = raw.pop("inherit", None)
    if parent is None:
        return raw
    base = load_yaml_with_inherit(path.parent / parent, _seen + (path,))
    return deep_merge(base, raw)


def parse_overrides(overrides: list[str] | None) -> dict:
    """Turn ``["a.b=1", "c=[x, y]"]`` into a nested dict."""
    out: dict = {}
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Override must look like key.path=value, got {item!r}")
        key, value = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def _build(cls, data: Any, path: str):
    """Recursively construct dataclass ``cls`` from ``data``, rejecting unknown keys."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'} must be a mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ConfigError(f"Unknown config keys at {path or 'top level'}: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        f = fields[name]
        sub = f"{path}.{name}" if path else name
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), value or {}, sub)
        elif name == "rewards":
            if not isinstance(value, list):
                raise ConfigError("rewards must be a list")
            kwargs[name] = [_build(RewardSpec, r, f"rewards[{i}]") for i, r in enumerate(value)]
        else:
            kwargs[name] = value
    return cls(**kwargs)


def config_from_dict(d: dict) -> RunConfig:
    cfg = _build(RunConfig, d, "")
    validate(cfg)
    return cfg


def load_config(path: Path | str, overrides: list[str] | None = None) -> RunConfig:
    """Load a YAML config (with inheritance), apply CLI overrides and validate."""
    d = load_yaml_with_inherit(path)
    d = deep_merge(d, parse_overrides(overrides))
    return config_from_dict(d)


def save_config(cfg: RunConfig, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = cfg.to_dict()
    d["_config_hash"] = cfg.hash()
    with open(path, "w") as f:
        yaml.safe_dump(d, f, sort_keys=False)


def load_resolved(path: Path | str) -> RunConfig:
    """Load a config saved by ``save_config`` (resolved, no inheritance)."""
    with open(path) as f:
        d = yaml.safe_load(f)
    d.pop("_config_hash", None)
    return config_from_dict(d)


# ---------------------------------------------------------------------------
# Batching arithmetic (TRL 0.18.1 semantics, read from grpo_config.py / grpo_trainer.py)
# ---------------------------------------------------------------------------

def batching_summary(g: GRPOSettings, num_processes: int = 1) -> dict[str, float]:
    """How many prompts/completions one optimizer step consumes in TRL 0.18.1.

    TRL 0.18.1: ``steps_per_generation`` defaults to ``gradient_accumulation_steps``;
    ``generation_batch_size = per_device_bs * num_processes * steps_per_generation``
    completions are generated at once (``generation_batch_size / G`` unique prompts)
    and reused for ``steps_per_generation * num_iterations`` micro-steps.
    """
    spg = g.steps_per_generation or g.gradient_accumulation_steps
    gen_bs = g.per_device_train_batch_size * num_processes * spg
    micro_per_step = g.gradient_accumulation_steps
    completions_per_step = g.per_device_train_batch_size * num_processes * micro_per_step
    prompts_per_generation = gen_bs / g.num_generations
    generations_per_step = micro_per_step / (spg * g.num_iterations)
    return {
        "generation_batch_size": gen_bs,
        "prompts_per_generation": prompts_per_generation,
        "completions_per_optimizer_step": completions_per_step,
        "unique_prompts_per_optimizer_step": prompts_per_generation * generations_per_step,
    }


def steps_for_epochs(g: GRPOSettings, n_prompts: int, epochs: float, num_processes: int = 1) -> int:
    per_step = batching_summary(g, num_processes)["unique_prompts_per_optimizer_step"]
    return max(1, math.ceil(epochs * n_prompts / per_step))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

GRAY_PROMPTS = {"fewshot"}
GRAY_REWARDS = {"step_check"}
GRAY_SFT_STYLES = {"trace"}


def gray_area_features(cfg: RunConfig) -> list[str]:
    feats = []
    if cfg.prompt.template in GRAY_PROMPTS:
        feats.append(f"prompt.template={cfg.prompt.template}")
    for r in cfg.rewards:
        if r.name in GRAY_REWARDS and r.weight != 0:
            feats.append(f"reward={r.name}")
    if cfg.sft.enabled and cfg.sft.target_style in GRAY_SFT_STYLES:
        feats.append(f"sft.target_style={cfg.sft.target_style}")
    return feats


def validate(cfg: RunConfig) -> None:
    """Fail loudly on any rule violation or inconsistent setting."""
    from p2.prompts import TEMPLATES
    from p2.rewards import REWARD_REGISTRY

    errs: list[str] = []
    if cfg.model_name != MODEL_NAME:
        errs.append(f"model_name must be {MODEL_NAME} (rule R1), got {cfg.model_name}")

    # LoRA / parameter cap
    bad = [m for m in cfg.lora.target_modules if m not in KNOWN_MODULES]
    if bad:
        errs.append(f"lora.target_modules {bad} not in {KNOWN_MODULES}")
    else:
        n, _ = count_lora_params_analytic(cfg.lora.r, cfg.lora.target_modules, cfg.lora.layers_to_transform)
        if n > PARAM_CAP:
            errs.append(f"LoRA config has {n:,} trainable params > cap {PARAM_CAP:,} (rule R2)")

    # Inference
    inf = cfg.inference
    if not 1 <= inf.max_new_tokens <= MAX_NEW_TOKENS_CAP:
        errs.append(f"inference.max_new_tokens must be in [1, {MAX_NEW_TOKENS_CAP}] (rule R6), got {inf.max_new_tokens}")
    if inf.batch_size < 1:
        errs.append("inference.batch_size must be >= 1")

    # Prompt
    if cfg.prompt.template not in TEMPLATES:
        errs.append(f"Unknown prompt template {cfg.prompt.template}; have {sorted(TEMPLATES)}")
    if cfg.prompt.template != "fewshot" and cfg.prompt.fewshot_examples:
        errs.append("prompt.fewshot_examples is only used by the fewshot template")

    # Rewards
    if cfg.grpo.enabled and not cfg.rewards:
        errs.append("At least one reward is required")
    for r in cfg.rewards:
        if r.name not in REWARD_REGISTRY:
            errs.append(f"Unknown reward {r.name}; have {sorted(REWARD_REGISTRY)}")
        if not isinstance(r.weight, (int, float)) or not math.isfinite(r.weight):
            errs.append(f"Reward {r.name} weight must be a finite number")

    # GRPO
    g = cfg.grpo
    if g.enabled:
        if (g.max_steps is None) == (g.epochs is None) and cfg.curriculum.mode != "staged":
            errs.append("Set exactly one of grpo.max_steps / grpo.epochs")
        if g.num_generations < 2:
            errs.append("grpo.num_generations must be >= 2")
        spg = g.steps_per_generation or g.gradient_accumulation_steps
        gen_bs = g.per_device_train_batch_size * spg
        if gen_bs % g.num_generations != 0:
            errs.append(f"generation batch (per_device_train_batch_size*steps_per_generation = {gen_bs}) "
                        f"must be divisible by num_generations={g.num_generations} (TRL 0.18.1)")
        if g.loss_type not in {"grpo", "bnpo", "dr_grpo"}:
            errs.append(f"grpo.loss_type {g.loss_type} not supported by TRL 0.18.1")
        if g.max_completion_length > MAX_NEW_TOKENS_CAP:
            log.warning("grpo.max_completion_length=%d exceeds the inference cap of %d; training on "
                        "completions longer than inference can use is wasted.", g.max_completion_length,
                        MAX_NEW_TOKENS_CAP)

    # Curriculum
    c = cfg.curriculum
    if c.mode not in {"none", "staged", "weighted"}:
        errs.append(f"curriculum.mode {c.mode} invalid")
    if c.mode == "staged":
        if not c.phases:
            errs.append("staged curriculum needs phases")
        for i, ph in enumerate(c.phases):
            if not isinstance(ph, dict) or set(ph) - {"difficulties", "steps", "epochs"}:
                errs.append(f"curriculum.phases[{i}] must have keys difficulties and steps|epochs")
                continue
            if ("steps" in ph) == ("epochs" in ph):
                errs.append(f"curriculum.phases[{i}] needs exactly one of steps / epochs")
            if not ph.get("difficulties") or set(ph["difficulties"]) - set(DIFFICULTIES):
                errs.append(f"curriculum.phases[{i}].difficulties must be a subset of {DIFFICULTIES}")
    if c.mode == "weighted":
        if set(c.weights) - set(DIFFICULTIES) or not c.weights or any(w < 0 for w in c.weights.values()):
            errs.append("curriculum.weights must map difficulties to non-negative weights")

    # Filtering
    f = cfg.filtering
    if f.mode not in {"drop", "downweight"}:
        errs.append("filtering.mode must be drop or downweight")
    if not 0.0 <= f.downweight_keep_fraction <= 1.0:
        errs.append("filtering.downweight_keep_fraction must be in [0, 1]")

    # SFT
    if cfg.sft.target_style not in {"answer_only", "trace"}:
        errs.append("sft.target_style must be answer_only or trace")

    # Validation / selection
    if cfg.validation.select not in {"final", "best"}:
        errs.append("validation.select must be final or best")
    if cfg.validation.select == "best" and not cfg.validation.enabled:
        errs.append("validation.select=best requires validation.enabled")

    if cfg.data.on_expression_overlap not in {"drop_from_train", "error"}:
        errs.append("data.on_expression_overlap must be drop_from_train or error")

    # Gray area
    gray = gray_area_features(cfg)
    if gray and not cfg.allow_gray_area:
        errs.append(f"[GRAY AREA] features {gray} require allow_gray_area: true, which must only be set "
                    "after the course staff confirm they are allowed")

    if errs:
        raise ConfigError("Invalid config:\n  - " + "\n  - ".join(errs))
    if gray:
        log.warning("[GRAY AREA] features enabled: %s", gray)
