"""The fixed answer parser: the starter ``parse_answer`` re-exported unchanged.

Do not reimplement or loosen this. All evaluation and the submission use it.
"""

from starter.reward import INVALID, parse_answer  # noqa: F401

__all__ = ["INVALID", "parse_answer"]
