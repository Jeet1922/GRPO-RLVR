"""LoRA + GRPO (RLVR) arithmetic reasoning for NYU DL Fall 2026 Project 2.

Built on the course starter kit (``starter/reward.py``; model-loading logic from
``baseline.py``) with Hugging Face ``transformers``, ``peft`` and ``trl``.
"""

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_CAP = 1_000_000
MAX_NEW_TOKENS_CAP = 128
