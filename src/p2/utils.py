"""Seeding, timing, GPU memory, git and environment helpers."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once for a CLI entry point."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (if installed)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    try:
        from transformers import set_seed

        set_seed(seed)
    except ImportError:
        pass


def git_commit(repo: Path = REPO_ROOT) -> dict[str, Any]:
    """Return the current commit hash and whether the tree has uncommitted changes."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit, "dirty": dirty}


def gpu_info() -> dict[str, Any]:
    """GPU name, compute capability and total memory, or CPU."""
    try:
        import torch
    except ImportError:
        return {"device": "cpu", "gpu_name": None}
    if not torch.cuda.is_available():
        return {"device": "cpu", "gpu_name": None}
    props = torch.cuda.get_device_properties(0)
    return {
        "device": "cuda",
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_gb": round(props.total_memory / 1024**3, 2),
    }


def reset_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def peak_memory_gb() -> float | None:
    """Peak allocated CUDA memory in GiB since the last reset."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1024**3, 3)


def library_versions() -> dict[str, str]:
    """Versions of the libraries that affect numerics."""
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ["torch", "transformers", "trl", "peft", "accelerate", "datasets", "numpy"]:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[name] = "not installed"
    try:
        import torch

        out["cuda"] = str(torch.version.cuda)
    except ImportError:
        pass
    return out


class Timer:
    """Wall-clock timer usable as a context manager."""

    def __enter__(self) -> "Timer":
        self.start = time.time()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc) -> None:
        self.seconds = time.time() - self.start


def write_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def read_json(path: Path | str) -> Any:
    with open(path) as f:
        return json.load(f)
