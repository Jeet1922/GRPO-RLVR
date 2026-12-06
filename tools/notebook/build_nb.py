"""Assemble notebooks/P2_GRPO_full.ipynb from nb_src.txt, p2_predict.py and the reconstructed reward.py."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
src = (HERE / "nb_src.txt").read_text()
predict = (HERE / "p2_predict.py").read_text()
fallback = (REPO / "starter" / "reward_reconstructed.py").read_text() if (REPO / "starter" / "reward_reconstructed.py").exists() \
    else (REPO / "starter" / "reward.py").read_text()
for name, text in [("predict", predict), ("fallback", fallback)]:
    assert "'''" not in text, f"{name} contains triple single quotes"
src = src.replace("{{PREDICT_SRC}}", predict).replace("{{FALLBACK_REWARD}}", fallback)

cells = []
for block in src.split("##CELL ")[1:]:
    header, _, body = block.partition("\n")
    kind, *tags = header.split()
    body = body.strip("\n")
    cell = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {"tags": tags} if tags else {},
            "source": body.splitlines(True)}
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = REPO / "notebooks" / "P2_GRPO_full.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(out, len(cells), "cells")
