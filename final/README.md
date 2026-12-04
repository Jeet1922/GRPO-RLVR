# Final submission bundle

Created by `scripts/make_submission.sh runs/<chosen_run>` (the run is chosen by validation accuracy):

| File | Content |
|---|---|
| `adapter/` | the final LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`) |
| `config.yaml` | resolved run config; `predict.py` reads the prompt template and inference settings from it |
| `predict_command.txt` | the exact command that produced `submission.csv` |
| `submission.csv` | Kaggle submission (600 rows, validated against `data/test.csv`) |
| `test_predictions/traces.jsonl` | every test completion and parsed prediction |
| `validation_predictions/` | the same adapter re-evaluated on validation (`summary.json`, `metrics.json`) |
| `train_stats.json`, `train_env.json`, `source_run.txt` | training time, GPU, peak memory, versions, commit, source run |

Reproduce:

```bash
pip install -r requirements.txt
PYTHONPATH=src:. python -m p2.predict --config final/config.yaml --adapter final/adapter \
    --data data/test.csv --out-dir final/test_predictions --submission final/submission.csv
python scripts/validate_submission.py final/submission.csv data/test.csv
```

Not yet populated: no GPU run has been made from this repository so far.
