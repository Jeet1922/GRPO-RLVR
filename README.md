# NYU DL Fall 2026 Project 2: LoRA + GRPO for arithmetic reasoning

This repo adapts the frozen **Qwen/Qwen2.5-0.5B-Instruct** with a **LoRA adapter (≤ 1,000,000 trainable parameters)**, trained with **GRPO** and verifiable rewards (RLVR) on `train.csv`. The goal is the best exact-match accuracy on integer arithmetic questions. Predictions come from **one greedy completion per question, at most 128 new tokens**, parsed by the unchanged starter parser.

> **Status.** The code and the CPU test suite are complete (99 tests pass, 7 need a GPU or the course CSVs and are skipped). **No GPU run has been made yet**, so the results table below is empty. Every number in it must come from `results/results.csv`.

> **Action required before the final submission:** `starter/reward.py` was **rebuilt from the project specification** because the official file was not available when this repo was written. Run `python3 scripts/install_starter_kit.py <starter zip>`: it installs the official `reward.py`, checks that it matches the names and parser behaviour this repo expects, and copies the CSVs. Then run `pytest`. The parser used everywhere is re-exported from that file, unchanged (`src/p2/parser.py`).

## Contents
- [Quick start](#quick-start)
- [How the rules are enforced](#how-the-rules-are-enforced)
- [Experiments](#experiments)
- [Reproducing the final submission](#reproducing-the-final-submission)
- [Results](#results)
- [Design notes](#design-notes)
- [Repository layout](#repository-layout)
- [Credits](#credits)

## Easiest: one notebook (Colab or NYU HPC)

**`notebooks/P2_GRPO_full.ipynb`** is self-contained: upload it alone and run all cells. It works on Colab and in NYU HPC Open OnDemand Jupyter (a GPU session). It installs the pinned libraries and asks for, or finds, `mp2_fall26_student.zip`. It then evaluates the frozen model (E0), runs a 5-step smoke test with a resume check, and trains the supplied baseline (E1), three controlled variations and the final run. Finally it plots everything and writes `final_bundle/` (adapter, `p2_predict.py`, `reward.py`, `inference_config.json`, a validated `submission.csv`, and the exact command).

- Storage: `MyDrive/p2_grpo` on Colab, `/scratch/$USER/p2_grpo` on HPC (override with `P2_WORK`). Re-running the notebook resumes training from the last checkpoint and reuses finished evaluations.
- `p2_predict.py` is the exact inference script. The notebook uses it for every validation number and runs it as a separate process for the submission.
- The notebook is generated from `tools/notebook/` (`python tools/notebook/build_nb.py`), and `tests/test_notebook.py` runs its CPU cells on synthetic data.

The rest of this README describes the modular package (`src/p2`, configs, SLURM scripts), which offers the full E0–E10 experiment grid.

## Quick start (NYU HPC)

The main target is **NYU HPC (Torch)**. Everything lives on `/scratch/$USER`, because the home quota is small.

**1. One-time setup** (OOD → Clusters → Torch Shell Access, or `ssh`):

```bash
cd /scratch/$USER
git clone -b feat/grpo-rlvr-pipeline https://github.com/Jeet1922/GRPO-RLVR.git && cd GRPO-RLVR
nano scripts/hpc/config.sh          # set P2_ACCOUNT; optionally P2_GRES (e.g. gpu:l40s:1) to pin a GPU type
srun --cpus-per-task=4 --mem=16GB --time=02:00:00 --account=<account> --pty bash
bash scripts/hpc/setup_env.sh       # Apptainer overlay + miniforge, pinned libs, model download, Jupyter kernel
exit
python3 scripts/install_starter_kit.py /path/to/mp2_fall26_student.zip   # CSVs -> data/, official reward.py -> starter/
```

`setup_env.sh` builds the NYU-recommended setup: an Apptainer image plus an ext3 overlay with miniforge inside, at `/scratch/$USER/p2_grpo/p2-overlay.ext3`. It installs `torch==2.7.1` (CUDA 12.8 wheels, which also run on B200) and the pinned `requirements.txt`, downloads Qwen2.5-0.5B-Instruct into `/scratch/$USER/p2_grpo/hf_cache` (later jobs then run offline), and registers the Jupyter kernel **"P2 GRPO (HPC env)"**. If you already use conda on the cluster, set `P2_ENV_MODE=conda` instead.

**2. Run.** Use either the notebook or batch jobs:

- **Notebook:** start OOD → Interactive Apps → Jupyter Notebook with **1 GPU**, open `notebooks/00_hpc_runner.ipynb`, and choose the kernel "P2 GRPO (HPC env)". It runs the tests, E0, the smoke run (with a resume check) and E1 in the session, then monitors batch jobs and shows the results, plots, examples and final submission.
- **SLURM batch jobs** (from a terminal in the repo):

```bash
scripts/hpc/submit.sh smoke                     # 5-step end-to-end check
scripts/hpc/submit.sh E0                        # frozen model, 64 and 128 tokens
scripts/hpc/submit.sh E1                        # supplied baseline
scripts/hpc/submit.sh E3_len128 --set grpo.beta=0.04
scripts/hpc/submit.sh suite                     # E0-E10; E6 waits for the train-only pass-rate job
scripts/hpc/submit.sh configs/experiments/FINAL.yaml
scripts/hpc/submit.sh submission <run_dir>      # final/ bundle + validated submission.csv
scripts/hpc/status.sh                           # queue, run stages, last checkpoint, ledger
scripts/hpc/in_env.sh python -m pytest -q       # anything inside the environment
```

Every job runs `scripts/hpc/job.sbatch`, which asks SLURM for `USR1` ten minutes before the time limit and **requeues itself**, up to `P2_MAX_REQUEUES` times. Experiments start with `--auto-resume`: they continue the latest unfinished run with the same name and config hash from its last checkpoint (every `checkpoint.save_steps` steps), and skip stages that already finished. Resubmitting a cancelled job resumes it the same way. Logs go to `/scratch/$USER/p2_grpo/slurm_logs/`.

**Elsewhere.** Colab users can use `notebooks/02_colab_runner.ipynb`. On any single-GPU machine, run `pip install -r requirements.txt` and `bash scripts/run_experiment.sh <config> [--auto-resume]`.

Each run writes `runs/<timestamp>_<name>/` (resolved config + hash, env, logs, adapters, eval traces, figures) under `P2_RUNS_ROOT`, and appends one row per evaluated stage to `results/results.csv`, with file locking for concurrent jobs.

## How the rules are enforced

| Rule | Enforcement |
|---|---|
| R1 only Qwen2.5-0.5B-Instruct | `config.validate` rejects any other `model_name`; `model.load_base_model` checks the loaded name; adapters are checked for `base_model_name_or_path` and `peft_type: LORA` |
| R2 frozen base, ≤ 1M trainable | analytic count at config load; at train time the count from live module shapes must equal it, `verify_trainable` asserts that only `lora_*` parameters train and the total ≤ 1,000,000; the parameter table and total are printed; `modules_to_save` is refused. SFT and GRPO share one adapter |
| R3 no extra model | only rule-based reward functions; the KL reference is the base model with the adapter disabled (TRL behaviour for PEFT models) |
| R4/R5 train data only | `data.training_rows` drops training rows whose expression also appears in validation/test (logged; set `data.on_expression_overlap: error` to fail instead). `assert_no_leakage` (ids and expressions) runs on every dataset given to a trainer (GRPO phases, SFT). Pass rates for filtering must carry `meta.split == "train"` and only train ids |
| R6 one greedy completion, ≤ 128 tokens | `predict.generation_kwargs`: `do_sample=False, num_beams=1, num_return_sequences=1`; `max_new_tokens` ≤ 128 asserted in config and at call time |
| R7 fixed prompt, no id/difficulty | templates are functions of `expression` only (tests check signatures, source and rendering); the template name is stored in the run config and `predict.py` reads it from there |
| R8 no arithmetic at inference | `predict.py` does not import reward/arithmetic code and calls no `eval`/`exec` (AST test); prediction = `parse_answer(completion)`, invalid stays `-999999` |
| R10/R11 reproducibility | resolved config + hash, seeds (Python/NumPy/torch/TRL), library versions, git commit, GPU, peak memory and wall-clock time are saved per run; `final/` holds the adapter, config and exact command |

**[GRAY AREA] features** are implemented but blocked unless `allow_gray_area: true` is set. Only set it after the course staff confirm the feature is allowed:
- prompt `fewshot`: fixed answer-only examples from `train.csv`;
- reward `step_check`: rewards correct `a op b = c` lines, checked with Python during training only (`src/p2/train_arith.py`, which inference never imports);
- SFT `target_style: trace`: step-by-step targets built from training expressions.

`configs/experiments/GRAY_examples_disabled.yaml` fails to load on purpose.

## Experiments

Each config inherits from its parent (`inherit:`) and changes one thing. Choose between runs by **validation accuracy**, never by the public leaderboard.

| ID | Config | Change vs parent |
|---|---|---|
| E0 | `configs/base_model_eval.yaml`, `experiments/E0_base_128.yaml` | frozen model, starter prompt, 64 / 128 new tokens |
| E1 | `configs/baseline.yaml` | replica of the supplied baseline (q+v r=8, 540,672 params, 150 steps) |
| E2 | `experiments/E2_full_pass.yaml` | E1 for 1 epoch over the training prompts (900 steps) |
| E3 | `experiments/E3_len128.yaml` | E2 with 128 completion tokens (training and inference) |
| E3r | `experiments/E3r_reppen1.yaml` | E3 with inference `repetition_penalty: 1.0` (see design notes) |
| E4 | `experiments/E4_steps_prompt.yaml` | E3r with the `steps` prompt |
| E5a/b | `experiments/E5a_group8.yaml`, `E5b_temp1.yaml` | G=8 (same prompts/step) / temperature 1.0 |
| E6 | `experiments/E6_filter.yaml` | drop training questions with base pass rate 0 or 1 (run `scripts/estimate_pass_rates.py` first) |
| E7 | `experiments/E7_curriculum.yaml` | staged easy → easy+medium → all, same 900 total steps |
| E8 | `experiments/E8_rewards.yaml` | correctness + format + length penalty instead of the starter reward |
| E9a/b/c | `experiments/E9a_qkv_r8.yaml`, `E9b_qv_r14.yaml`, `E9c_mlp_r2.yaml` | q+k+v r=8 (737,280) / q+v r=14 (946,176) / MLP r=2 (829,440) |
| E10 | `experiments/E10_sft_warmstart.yaml` | `answer_only` SFT, then GRPO; the SFT-only result is a separate ledger row |
| FINAL | `experiments/FINAL.yaml` | candidate final recipe; **update it from E2–E10 results** before the final run |

```bash
bash scripts/run_experiment.sh configs/experiments/E3_len128.yaml
bash scripts/run_experiment.sh configs/experiments/E4_steps_prompt.yaml --set grpo.beta=0.04   # ad-hoc override
python scripts/estimate_pass_rates.py --config configs/experiments/E6_filter.yaml              # before E6
python scripts/lora_budget.py                       # every module set and its largest rank under the cap
python -m p2.analysis --compare                     # reports/figures + reports/tables (Markdown, LaTeX)
```

**What `FINAL.yaml` assumes (untested hypotheses):** the `steps` prompt; LoRA on q,k,v,o at r=7 (946,176 params); G=8 at temperature 1.0 with 4 prompts per step; 3 epochs at lr 5e-5 with a cosine schedule; β=0.01; correctness + format + length-penalty rewards; 128 tokens; inference repetition penalty 1.0; periodic validation every 50 steps, keeping the best checkpoint. Replace each choice with whatever wins in E2–E10.

## Reproducing the final submission

```bash
bash scripts/make_submission.sh runs/<chosen_run>
```

This copies the run's selected adapter and resolved config into `final/` and writes the exact command to `final/predict_command.txt`. It then runs that command on `data/test.csv`, re-evaluates validation, and validates the 600-row CSV (header, ids and order identical to `test.csv`, integer answers). The command:

```bash
PYTHONPATH=src:. python -m p2.predict --config final/config.yaml --adapter final/adapter \
    --data data/test.csv --out-dir final/test_predictions --submission final/submission.csv --label FINAL-test
```

`final/config.yaml` fixes the prompt template, `max_new_tokens`, the inference batch size and the repetition penalty. Batched left padding, GPU type and fp16 vs bf16 can change a greedy output slightly, so pin `P2_GRES` to one GPU type for the final run and the submission. That type is recorded in `final/train_env.json` and `final/test_predictions/summary.json`.

## Results

No measured results yet. Fill this table from `results/results.csv` (or `reports/tables/results.md`) once the runs have finished.

| Run | Stage | LoRA | Params | Val all | Easy | Medium | Hard | Format fail | GPU | Train time |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | base | none | 0 | | | | | | | — |
| E1 | grpo | q+v r=8 | 540,672 | | | | | | | |
| FINAL | grpo | | | | | | | | | |

## Design notes

- **Batching (TRL 0.18.1, read from `grpo_config.py` / `grpo_trainer.py`).** `steps_per_generation` defaults to `gradient_accumulation_steps`. `generation_batch_size = per_device_bs × processes × steps_per_generation` completions are sampled at once, which is `generation_batch_size / G` prompts. One optimizer step therefore uses `bs × grad_accum / (G × num_iterations)` unique prompts. For the starter that is 2 × 4 / 4 = 2 prompts per step, so 150 steps cover 300 prompts and a full pass over 1,800 prompts takes 900 steps. `train_grpo` prints these numbers. Use `grpo.epochs` to set training length in passes over the (filtered) prompts.
- **Zero-signal groups.** If all G rewards in a group are equal, the advantage is zero and the group adds no policy gradient. TRL logs `frac_reward_zero_std`. `logs/reward_monitor.jsonl` adds training accuracy by difficulty for each generation batch. Filtering (E6), a larger G or higher temperature (E5), and a graded reward (E8) all target this.
- **Repetition penalty.** TRL samples GRPO completions with `repetition_penalty=1.0`. Greedy `generate()` without an explicit value uses the model's `generation_config`, which for Qwen2.5-Instruct may set a penalty above 1, and repeated digits matter in arithmetic. `inference.repetition_penalty: null` keeps the starter behaviour (E0–E3); `1.0` matches training (E3r onwards). Both are one greedy completion.
- **Periodic validation** uses the same `predict_rows` function as `predict.py`. Selecting the best checkpoint on validation makes that run's validation score optimistic, so report this.
- **SFT warm start.** The KL reference stays the frozen base model (TRL disables the adapter), so with β > 0 GRPO is pulled back towards the base model, not the SFT model.
- **Staged curriculum** runs one `GRPOTrainer` per phase on the same adapter. The learning-rate schedule restarts in each phase.
- **Every GRPOConfig / TrainingArguments key** passed by the code was checked against the TRL 0.18.1 and transformers 4.52.4 sources. `train_grpo` also checks them against the installed signature at start-up.

## Repository layout

```
configs/            base_model_eval, baseline (E1), smoke, experiments/E*.yaml, FINAL.yaml
src/p2/             config, data, prompts, parser, rewards, lora, model, train_sft, train_grpo,
                    predict (THE inference script), evaluate, analysis, tracking, pipeline, submission, utils
starter/reward.py   starter parser / reward / prompt (replace with the official file)
scripts/            run_experiment.sh, make_submission.sh, validate_submission.py, install_starter_kit.py,
                    estimate_pass_rates.py, lora_budget.py
scripts/hpc/        config.sh (edit), setup_env.sh, in_env.sh, job.sbatch, submit.sh, status.sh
notebooks/          P2_GRPO_full.ipynb (standalone), 00_hpc_runner.ipynb, 01_analysis.ipynb, 02_colab_runner.ipynb
tools/notebook/     sources + builder of the standalone notebook (incl. p2_predict.py)
tests/              pytest suite (CPU)
results/results.csv experiment ledger
final/              final adapter, config, submission, exact command
```

## Credits

- Course starter kit (NYU DL Fall 2026 Project 2): `reward.py` (parser, reward, prompt) and the model-loading and GRPO settings in `baseline.py`, which `src/p2/model.py` and `configs/baseline.yaml` reproduce.
- [Hugging Face TRL](https://github.com/huggingface/trl) `GRPOTrainer`, [PEFT](https://github.com/huggingface/peft) LoRA, [Transformers](https://github.com/huggingface/transformers).
- GRPO: Shao et al., *DeepSeekMath* (2024). LoRA: Hu et al. (2021). Dr. GRPO and DAPO options (`loss_type`, `scale_rewards`, `mask_truncated_completions`, `epsilon_high`) as exposed by TRL.
- **LLM coding assistant:** this codebase was written with Kiro (an AI coding assistant), as the handout requires us to state. The team reviewed and ran the code; all reported numbers come from our own runs.
