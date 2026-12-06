#!/usr/bin/env python
"""Install the course starter kit into this repo (works on HPC, Colab or a laptop).

    python scripts/install_starter_kit.py /path/to/mp2_fall26_student.zip
    python scripts/install_starter_kit.py /path/to/unzipped_folder

* copies train/validation/test/sample_submission CSVs into data/;
* replaces the reconstructed starter/reward.py with the OFFICIAL reward.py
  (the previous file is kept as starter/reward_reconstructed.py);
* checks the official file exposes the names this repo uses
  (parse_answer, INVALID, messages, reward_func) and that its parser agrees with
  the specification on the documented cases.
"""

import importlib.util
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSVS = ["train.csv", "validation.csv", "test.csv", "sample_submission.csv"]
NEEDED = ["parse_answer", "INVALID", "messages", "reward_func"]


def find(root: Path, name: str) -> Path | None:
    hits = sorted(p for p in root.rglob(name) if "__MACOSX" not in p.parts)
    return hits[0] if hits else None


def check_reward(path: Path) -> list[str]:
    spec = importlib.util.spec_from_file_location("official_reward", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    problems = [f"missing `{n}`" for n in NEEDED if not hasattr(mod, n)]
    if problems:
        return problems
    cases = {"43 - 17 = 26\n26 * 6 = 156\nFINAL: 156": 156, "FINAL: 12\nFINAL: 13": mod.INVALID,
             "FINAL: 12\nmore text": mod.INVALID, "no answer": mod.INVALID}
    for text, want in cases.items():
        got = mod.parse_answer(text)
        if got != want:
            problems.append(f"parse_answer({text!r}) = {got}, spec says {want}")
    if mod.INVALID != -999999:
        problems.append(f"INVALID = {mod.INVALID}, expected -999999")
    return problems


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1]).expanduser().resolve()
    with tempfile.TemporaryDirectory() as tmp:
        if src.is_file() and src.suffix == ".zip":
            with zipfile.ZipFile(src) as zf:
                zf.extractall(tmp)
            root = Path(tmp)
        elif src.is_dir():
            root = src
        else:
            sys.exit(f"{src} is neither a .zip nor a directory")

        (ROOT / "data").mkdir(exist_ok=True)
        for name in CSVS:
            p = find(root, name)
            if p is None:
                sys.exit(f"{name} not found in {src}")
            shutil.copy(p, ROOT / "data" / name)
            print(f"data/{name} <- {p.relative_to(root)}")

        reward = find(root, "reward.py")
        if reward is None:
            sys.exit("reward.py not found in the starter kit")
        problems = check_reward(reward)
        if problems:
            print("The official reward.py does not match what this repo expects:")
            for p in problems:
                print("  -", p)
            sys.exit("NOT installed. Send the official reward.py to whoever maintains the repo so the code can be adapted.")
        target = ROOT / "starter" / "reward.py"
        backup = ROOT / "starter" / "reward_reconstructed.py"
        if not backup.exists():
            shutil.copy(target, backup)
        shutil.copy(reward, target)
        print(f"starter/reward.py <- official {reward.relative_to(root)} (old file kept as {backup.name})")
        for extra in ["baseline.py", "baseline_fall26.ipynb", "README.md"]:
            p = find(root, extra)
            if p is not None:
                (ROOT / "starter" / "kit").mkdir(exist_ok=True)
                shutil.copy(p, ROOT / "starter" / "kit" / extra)
    print("Done. Now run: python -m pytest -q")


if __name__ == "__main__":
    main()
