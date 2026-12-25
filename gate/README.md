# Release gate

Recomputes metrics from committed per-case outputs and decides whether a model may be released. Some limits in `config.json` still wait for the validation run, so every release is blocked until `thresholds_status` is `final`.

Needs Python 3.13 and `opa` 1.23.

```bash
pip install -r gate/requirements.txt
PYTHONPATH=gate python -m release_gate check <release_id>
PYTHONPATH=gate python -m release_gate promote <release_id>   # check, then record as last passing
python gate/demo.py /tmp/gate-demo                            # demo on made-up results
python -m pytest gate/tests -q && opa test gate/policy        # tests
```

A release is a folder `releases/<release_id>/` with `manifest.json`, `results.jsonl` and `behavior_results.jsonl`, in the formats under `schemas/`. Name it in `releases/candidate.json`. Change limits in an earlier pull request than the results.

`make_release.py` builds that folder from the output of `smoke_test/run_final_test.sh`. It needs the two labels files that `gate/config.json` pins, and the trained adapter:

```bash
PYTHONPATH=gate python gate/make_release.py runs/final-main-2 --release-id main-2 \
    --labels HOLDOUT_LABELS --behavior-labels BEHAVIOR_LABELS --adapter adapter_model.safetensors \
    --license base_model=SPDX_ID --license adapter=SPDX_ID --license dataset=SPDX_ID
```

Exit codes: 0 allowed, 1 blocked, 2 the gate could not run.

Measure the model server's peak memory on the Mac while the evaluation runs, and stop it with Ctrl-C. It prints `peak_memory_mb` for the manifest:

```bash
python gate/measure_memory.py SERVER_PROCESS_ID --out memory.json
```

To run the demo on GitHub, open Actions, choose gate-demo and press "Run workflow".
