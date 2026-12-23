"""Build fraud_smoke_test.ipynb from traces.py and colab_train.py.

The notebook carries both files, so it is the only file to open in Colab.
Run this again after changing either one.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
NOTEBOOK = HERE / "fraud_smoke_test.ipynb"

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

CHECK = """from colab_train import Settings, load_data, merge, record_units, save_reference, train

settings = Settings(
    model_id=MODEL_ID,
    model_revision=MODEL_REVISION,
    work_dir=WORK_DIR,
    run_name=RUN_NAME,
    epochs=EPOCHS,
)
data = load_data(settings)"""

FINISH = """#@title Record units and disconnect
#@markdown Read the balance again in **Runtime > View resources**, enter it here, then run this cell.
UNITS_AFTER = None  #@param {type:"raw"}
from google.colab import runtime

assert UNITS_AFTER is not None, "Enter the balance first, or units used will not be recorded."
print("Units used:", record_units(settings, UNITS_BEFORE, UNITS_AFTER))
drive.flush_and_unmount()  # waits for the uploads to Drive to finish
runtime.unassign()  # stops using units"""


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build():
    def embed(name):
        return cell("code", f"%%writefile {name}\n" + (HERE / name).read_text(encoding="utf-8"))

    cells = [
        cell("markdown", INTRO),
        cell("code", SETTINGS),
        cell("code", INSTALL),
        cell("code", DRIVE),
        cell("markdown", "The next two cells write the project's code into this runtime."),
        embed("traces.py"),
        embed("colab_train.py"),
        cell(
            "markdown", "## Check the data\nThis stops with line numbers if a trace is malformed."
        ),
        cell("code", CHECK),
        cell("markdown", "## Train, merge and save reference outputs"),
        cell("code", "train(settings, data)"),
        cell("code", "merge(settings, data)"),
        cell("code", "save_reference(settings, data)"),
        cell("code", FINISH),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    notebook = {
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
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    NOTEBOOK.write_text(build(), encoding="utf-8")
    print(f"Wrote {NOTEBOOK}")
