"""Run the Project 2 notebook on a Modal GPU, headless, with papermill.

Modal no longer offers hosted notebooks, so this script runs P2_GRPO_full_v4m.ipynb inside a GPU container:
  * the image has the exact package versions used on NYU HPC and the Qwen weights pre-downloaded;
  * a Modal Volume ("p2-grpo") keeps the work folder (runs, evaluations, submissions) between runs;
  * papermill streams every cell's output to your terminal and saves the executed notebook after each cell.

One-time setup (on your laptop):
    pip install modal papermill
    modal setup                       # log in (opens the browser)

Put these three files in one folder:
    modal_app.py   P2_GRPO_full_v4m.ipynb   project2_starterkit.zip   (the course starter kit, any of its names)

Run (from that folder):
    modal run --detach modal_app.py                            # v4_only plan, A100, gray area on (TA-approved)
    modal run --detach modal_app.py --no-run-cv --cv-override fine_e3    # skip the ~1 h CV study
    modal run --detach modal_app.py --gpu L40S                 # another GPU type (default A100, 40 GB)
    modal run --detach modal_app.py --plan full                # every section (needs earlier results to be cheap)

  --detach keeps the run going if your laptop sleeps or the terminal closes. Watch it in the Modal dashboard
  (Apps -> p2-grpo -> logs), or stream it with the app ID printed at launch:  modal app logs -f ap-XXXXXXXX

Download the results when it finishes:
    modal volume ls p2-grpo /p2_grpo/submissions
    modal volume get p2-grpo /p2_grpo/submissions/index.csv .
    modal volume get p2-grpo /p2_grpo/final_bundle/submission.csv .
    modal volume get p2-grpo /p2_grpo/final_bundle.zip .
    modal volume get p2-grpo /executed .            # the executed notebook(s), with all outputs

If a run stops (timeout, error, disconnect), run the same command again: finished SFT runs, CV folds and
GRPO checkpoints on the Volume are reused, so it continues where it stopped.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
NOTEBOOK = "P2_GRPO_full_v4m.ipynb"
STARTER_NAMES = ("project2_starterkit.zip", "mp2_fall26_student.zip")
STARTER_ZIP = next((n for n in STARTER_NAMES if (HERE / n).exists()), STARTER_NAMES[0])
VOLUME_NAME = "p2-grpo"
VOL = Path("/vol")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0",                                   # what the NYU HPC run used
        "transformers==4.52.4", "trl==0.18.1", "peft==0.15.2", "accelerate==1.7.0", "datasets==3.6.0",
        "pandas", "matplotlib", "papermill", "ipykernel", "nbformat",
    )
    .env({"HF_HOME": "/root/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
    .run_commands("python -c \"from huggingface_hub import snapshot_download; "
                  "snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')\"")
    .add_local_file(HERE / NOTEBOOK, f"/root/kit/{NOTEBOOK}")
)
if (HERE / STARTER_ZIP).exists():                         # the notebook extracts zips it finds in its folder
    image = image.add_local_file(HERE / STARTER_ZIP, f"/root/kit/{STARTER_ZIP}")

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App("p2-grpo", image=image)


@app.function(gpu="A100", cpu=4.0, memory=32768, volumes={str(VOL): volume}, timeout=23 * 60 * 60)
def run_notebook(plan: str, allow_gray_area: bool, run_cv: bool, cv_override: str) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (VOL / "executed").mkdir(parents=True, exist_ok=True)
    out = VOL / "executed" / f"{Path(NOTEBOOK).stem}_{stamp}.ipynb"
    env = dict(os.environ, P2_WORK=str(VOL / "p2_grpo"), P2_PLAN=plan,
               P2_ALLOW_GRAY_AREA="1" if allow_gray_area else "0",
               P2_RUN_CV="1" if run_cv else "0", P2_CV_OVERRIDE=cv_override or "")
    print(f"running {NOTEBOOK} | plan={plan} gray_area={allow_gray_area} run_cv={run_cv} "
          f"cv_override={cv_override or '-'} | executed notebook -> {out}", flush=True)
    res = subprocess.run(["papermill", f"/root/kit/{NOTEBOOK}", str(out), "--log-output", "--cwd", "/root/kit",
                          "-k", "python3"], env=env)
    volume.commit()                                       # make sure everything is saved before the container exits
    status = "finished" if res.returncode == 0 else f"STOPPED with an error (exit {res.returncode}); see the log above"
    print(f"\n{status}. Executed notebook: {out}", flush=True)
    return f"{status} | {out}"


@app.local_entrypoint()
def main(plan: str = "v4_only", allow_gray_area: bool = True, run_cv: bool = True, cv_override: str = "",
         gpu: str = "A100"):
    if plan not in ("v4_only", "full"):
        sys.exit("--plan must be v4_only or full")
    if not (HERE / STARTER_ZIP).exists():
        print(f"WARNING: {STARTER_ZIP} is not next to modal_app.py. The run will only work if the Volume already "
              f"holds the data (from an earlier run, or uploaded with: modal volume put {VOLUME_NAME} {STARTER_ZIP} /p2_grpo/)")
    fn = run_notebook if gpu == "A100" else run_notebook.with_options(gpu=gpu)
    print(f"GPU: {gpu}")
    print(fn.remote(plan, allow_gray_area, run_cv, cv_override))
