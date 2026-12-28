# Smoke test: train on Colab, serve on the Mac

This proves the whole path works before the real training run. It trains a small QLoRA adapter on about 50 traces, merges it, converts it to MLX, serves it with vLLM, and checks one tool call and one structured recommendation. It does not measure how good the model is.

| File | Runs on | Purpose |
|---|---|---|
| `fraud_smoke_test.ipynb` | Colab | Train, merge and save reference outputs |
| `run_mac.sh` | Mac | Do all the Mac steps below with one command |
| `run_validation.sh` | Mac | Run the validation cases through the fine-tuned and the plain model |
| `run_final_test.sh` | Mac | Run the final test on both models, once the release limits are frozen |
| `describe_model.py` | Mac | Record the hashes and versions of the models a test uses |
| `mac_convert.py` | Mac | Convert the merged model to MLX |
| `mac_serve.sh` | Mac | Serve it on `127.0.0.1:8000` |
| `mac_check.py` | Mac | Compare it with the Colab outputs |
| `serve_lib.sh` | Mac | Starts and stops the server and reviews the cases for the `run_` scripts |
| `traces.py`, `colab_train.py` | Both, Colab | Code the notebook carries inside it |

After changing `traces.py`, `colab_train.py` or the contract, run `python build_notebook.py`. It also builds the main training notebook in `training/`.

## Data format
`traces.jsonl` has one JSON object per line: `{"case_id": "...", "messages": [...]}`.

- Messages go system, user, then assistant and tool messages in turn, ending with the recommendation JSON.
- Tool call arguments are an object. Tool results are JSON strings in `content`.
- The last 5 lines are held out for the comparison. To choose them yourself, add `"split": "eval"` to those lines.
- A trace can be at most 4,096 tokens. The system prompt and tools use about 960, and each past payment about 95, so keep account histories to roughly 20 payments.

The loader rewrites only the layout of the final JSON: no extra spaces, and keys in schema order. Structured output on the server always looks like that, so the model should learn it.

Check a file before using Colab (needs `pip install jsonschema`):

```bash
python smoke_test/traces.py data/traces.jsonl contract/tool_schemas.json contract/prompt_text.json
```

## 1. Colab
1. In Google Drive, make a folder called `fraud-agent`. Put in `traces.jsonl`, and `tool_schemas.json` and `prompt_text.json` from `contract/`.
2. Open the notebook in Colab, pick a T4 GPU, and enter the unit balance from **Runtime > View resources**.
3. Run the cells in order. After a disconnect, run them all again. Training continues from the last checkpoint.
4. The last cell records the units used and disconnects, which stops the spending.

The results are in `fraud-agent/runs/smoke-1/`. `manifest.json` holds the settings, versions, GPU, time, peak memory and units.

## 2. Mac
Needs macOS 15 or later and about 15 GB of free disk space. Install vLLM once:

```bash
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
```

In Drive, open `runs/smoke-1` and download `merged`, `reference.jsonl`, `contract.json` and `manifest.json`. Drive splits large folders into several zips, and each holds different files, so keep them all. Leave everything in Downloads. Quit Chrome and other large apps once the download is done, then:

```bash
bash smoke_test/run_mac.sh
```

It collects the files, checks that the model file is complete, converts it to 8-bit, starts the server, runs the check and stops the server. Everything it makes goes in `smoke_test/models/`, which git ignores. A second run reuses the converted model. For another training run, add its name: `run_mac.sh main-1`. Remove the older run's zips from Downloads first, because the file names are the same.

To do the steps by hand:

```bash
source ~/.venv-vllm-metal/bin/activate
cd smoke_test
python mac_convert.py models/smoke-1/merged models/smoke-1-8bit --bits 8
./mac_serve.sh models/smoke-1-8bit
```

In a second Terminal window, once the first says `Application startup complete`:

```bash
source ~/.venv-vllm-metal/bin/activate
cd smoke_test
python mac_check.py models/smoke-1/reference.jsonl models/smoke-1/contract.json
```

### The validation run
With the main run's files and `validation.jsonl` in Downloads, this does every step above, then reviews the 200 validation cases with the fine-tuned model and the prompted one:

```bash
bash smoke_test/run_validation.sh main-1
```

It needs about 25 GB of free disk space after the download, and an internet connection for the base model. Put `TUNED_ONLY=1` in front to skip the plain model. Put `WITHOUT_FACTS=1` in front to also run the plain model without the facts that code works out. Put `LOOKUPS="fill_gaps account_first"` in front, and a label at the end, to test both models with the service fetching records they did not ask for. That is a diagnostic: the service leaves the choice of tools to the model. The run saves its Git commit, the hash of each model, package versions, the settings and the hashes of the prompt and cases, and stops if one of them changes on the way. If it stops, run it again: it continues from the last finished case. The results go in `runs/validation-main-1/`, and a zip of them in Downloads.

### The final test
Run this once, after the limits in `gate/config.json` are final and merged. Put `holdout.jsonl`, `challenge.jsonl` and `supplementary.jsonl` in Downloads, then:

```bash
git pull
bash smoke_test/run_final_test.sh main-2
```

It reviews the holdout, the challenge cases and 15 supplementary behavior cases with both models, 490 reviews in all, about 4 hours. The supplementary cases are reported and not gated. It refuses to start if the limits are not final, project files were changed, or the model has not been through `run_validation.sh`. A holdout is used once: set `HOLDOUT_SHA` in the script when a new one is frozen. If it stops, run it again: finished cases are kept and never repeated, and it checks that the code and models are still the same. The results go in `runs/final-main-2/`, and a zip of them in Downloads. `gate/README.md` says how to turn them into a release.

### The prompted model
The comparison also needs the base model, converted and served the same way. Use the exact version the run was trained from, which is `model_commit` in its `manifest.json`:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --revision MODEL_COMMIT --local-dir models/base
python mac_convert.py models/base models/base-8bit --bits 8 --base
./mac_serve.sh models/base-8bit
```

### Memory
The server needs about 6 GB free on a 16 GB Mac. At startup, vllm-metal tests whether macOS has to move other memory aside. If it does and the cache would not fit, it refuses to start and logs `KV commit probe`. `run_mac.sh` then starts it once more with `VLLM_METAL_KV_COMMIT_PROBE=0`, which skips that test. The server still works, but swapping can make it slower, so close other apps before measuring time.

## Reading the result
The check fails if any of these is true:

- The server builds different prompt tokens from the ones used in training.
- Fewer than 95% of the reference tokens are still the model's first choice after conversion. The 95% is a starting guess; change it with `--min-agreement`.
- There is no valid tool call, or no valid recommendation.

If only token agreement fails, convert again with `--bits 16`. If that passes, quantization caused the difference. If it also fails, the conversion or the server did.

It also reports seconds per case, which sets the size of the final holdout. That time covers the model's replies for the steps in each trace, not tool delays. `matching_the_trace` is lower than the other rates when the model calls the tools in another valid order, so read those steps in `models/check_results.json` before calling them mistakes.

## Tests
```bash
pip install pytest jsonschema
python -m pytest smoke_test/tests
```

The test data is a toy stock-ordering task. Never use it for training.
