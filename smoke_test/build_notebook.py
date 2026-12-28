"""Build the smoke-test and main-training notebooks from traces.py and colab_train.py.

Each notebook carries both files, so it is the only code to open in Colab. The
training one also carries the contract. Run this again after changing any of them.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
NOTEBOOK = HERE / "fraud_smoke_test.ipynb"
CONTRACT = HERE.parent / "contract"
TRAINING_NOTEBOOK = HERE.parent / "training" / "fraud_training.ipynb"

INTRO = """# Fraud review agent: Colab smoke test

Trains a small QLoRA adapter, merges it, and saves reference outputs to compare with on the Mac.

**Before you start**
1. In Google Drive, make a folder called `fraud-agent` and put three files in it: `traces.jsonl`, and `tool_schemas.json` and `prompt_text.json` from `contract/`.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Open **Runtime > View resources**, note the compute-unit balance, and enter it in the settings cell.

Run the cells in order. If Colab disconnects, run them all again: training continues from the last checkpoint, and finished steps are skipped."""

SETTINGS = """#@title Settings
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"  #@param {type:"string"}
MODEL_REVISION = "main"  #@param {type:"string"}
RUN_NAME = "smoke-1"  #@param {type:"string"}
EPOCHS = 3  #@param {type:"number"}
UNITS_BEFORE = None  #@param {type:"raw"}
WORK_DIR = "/content/drive/MyDrive/fraud-agent\""""

INSTALL = """# Colab's own PyTorch is kept. Transformers matches the version range vLLM 0.35 uses on the Mac.
%pip install -q "transformers==5.25.1" "peft==0.22.0" "bitsandbytes==0.51.0" "accelerate==1.16.0" jsonschema"""

DRIVE = """import shutil
from google.colab import drive

drive.mount("/content/drive")
free_gb = shutil.disk_usage(WORK_DIR).free / 1e9
assert free_gb > 12, f"Drive has {free_gb:.0f} GB free. The merged model and checkpoints need about 12 GB."
!nvidia-smi --query-gpu=name,memory.total --format=csv"""

CHECK = """from colab_train import (
    Settings,
    load_data,
    merge,
    record_units,
    save_reference,
    start_units,
    train,
)

settings = Settings(
    model_id=MODEL_ID,
    model_revision=MODEL_REVISION,
    work_dir=WORK_DIR,
    run_name=RUN_NAME,
    epochs=EPOCHS,
)
UNITS_BEFORE = start_units(settings, UNITS_BEFORE)
data = load_data(settings)"""

FINISH = """#@title Record units and disconnect
#@markdown Read the balance again in **Runtime > View resources**, enter it here, then run this cell.
UNITS_AFTER = None  #@param {type:"raw"}
from google.colab import runtime

assert UNITS_AFTER is not None, "Enter the balance first, or units used will not be recorded."
print("Units used:", record_units(settings, UNITS_BEFORE, UNITS_AFTER))
drive.flush_and_unmount()  # waits for the uploads to Drive to finish
runtime.unassign()  # stops using units"""


TRAIN_INTRO = """# Fraud review agent: main training run

Trains a new adapter from the base model on 2,100 training cases and 437 short questions about single notes, merges it, saves reference outputs for the Mac, and checks how the model opens 40 validation cases. It should take about 8 hours and 10 to 11 compute units on a T4.

**Before you start**
1. In Google Drive, open `fraud-agent/main-data` and add `traces-main-3.jsonl` and `validation-main-3.jsonl`. Never upload `holdout.jsonl`.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Open **Runtime > View resources** and enter the compute-unit balance in the settings cell.
4. Choose **Runtime > Run all**, allow access to Drive, and wait until training shows a progress bar.

**It disconnects by itself when it finishes or fails**, so it does not use units while idle. If it fails, the reason is in `runs/main-3/error.txt`.

**If Colab disconnects early**, open the notebook again and choose **Run all**. Training continues from the last checkpoint, at most about 15 minutes back. Keep the settings the same."""

TRAIN_SETTINGS = """#@title Settings
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"  #@param {type:"string"}
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"  # the same base as the earlier runs and the plain model
RUN_NAME = "main-3"  #@param {type:"string"}
EPOCHS = 2  #@param {type:"number"}
UNITS_BEFORE = None  #@param {type:"raw"}
WORK_DIR = "/content/drive/MyDrive/fraud-agent"
assert UNITS_BEFORE is not None, "Enter the compute-unit balance first."
"""

TRAIN_DRIVE = """import shutil
import subprocess

from google.colab import drive

gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print("GPU:", gpu or "none")
assert "T4" in gpu, "Choose the T4 GPU. Other GPUs use units faster."
drive.mount("/content/drive")
free_gb = shutil.disk_usage(WORK_DIR).free / 1e9
assert free_gb > 20, f"Drive has {free_gb:.0f} GB free. The merged model, checkpoints and deleted checkpoints in the trash need about 15 GB."
!mkdir -p /content/contract"""

TRAIN_CHECK = """from colab_train import Settings, load_data, pin_revision, run_all, start_units

settings = Settings(
    model_id=MODEL_ID,
    model_revision=MODEL_REVISION,
    work_dir=WORK_DIR,
    run_name=RUN_NAME,
    epochs=EPOCHS,
    data_file="main-data/traces-main-3.jsonl",
    validation_file="main-data/validation-main-3.jsonl",
    schema_file="/content/contract/tool_schemas.json",
    prompt_file="/content/contract/prompt_text.json",
    expected_train=2537,
    save_steps=40,
)
start_units(settings, UNITS_BEFORE)
pin_revision(settings)
data = load_data(settings)"""

TRAIN_RUN = """import traceback

from google.colab import runtime

try:
    run_all(settings, data)
    (settings.run_dir / "error.txt").unlink(missing_ok=True)  # from an earlier try
    print("Finished.")
except Exception:
    traceback.print_exc()
    (settings.run_dir / "error.txt").write_text(traceback.format_exc())
# Pressing Stop skips the lines below, so the runtime stays connected.
try:
    drive.flush_and_unmount()  # waits for the uploads to Drive to finish
finally:
    runtime.unassign()  # stops using units"""


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def embed(path, target=None):
    text = path.read_text(encoding="utf-8")
    return cell("code", f"%%writefile {target or path.name}\n{text}")


def notebook(cells):
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    content = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(content, indent=1, ensure_ascii=False) + "\n"


def build():
    return notebook(
        [
            cell("markdown", INTRO),
            cell("code", SETTINGS),
            cell("code", INSTALL),
            cell("code", DRIVE),
            cell("markdown", "The next two cells write the project's code into this runtime."),
            embed(HERE / "traces.py"),
            embed(HERE / "colab_train.py"),
            cell(
                "markdown",
                "## Check the data\nThis stops with line numbers if a trace is malformed.",
            ),
            cell("code", CHECK),
            cell("markdown", "## Train, merge and save reference outputs"),
            cell("code", "train(settings, data)"),
            cell("code", "merge(settings, data)"),
            cell("code", "save_reference(settings, data)"),
            cell("code", FINISH),
        ]
    )


def build_training():
    return notebook(
        [
            cell("markdown", TRAIN_INTRO),
            cell("code", TRAIN_SETTINGS),
            cell("code", TRAIN_DRIVE),
            cell("code", INSTALL),
            cell("markdown", "The next four cells write the project's code and contract here."),
            embed(HERE / "traces.py"),
            embed(HERE / "colab_train.py"),
            embed(CONTRACT / "tool_schemas.json", "/content/contract/tool_schemas.json"),
            embed(CONTRACT / "prompt_text.json", "/content/contract/prompt_text.json"),
            cell(
                "markdown", "## Check the data\nThis stops before any training if a file is wrong."
            ),
            cell("code", TRAIN_CHECK),
            cell("markdown", "## Run everything, then disconnect"),
            cell("code", TRAIN_RUN),
        ]
    )


if __name__ == "__main__":
    TRAINING_NOTEBOOK.parent.mkdir(exist_ok=True)
    for path, content in ((NOTEBOOK, build()), (TRAINING_NOTEBOOK, build_training())):
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path}")
