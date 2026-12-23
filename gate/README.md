# Release gate

Recomputes metrics from committed per-case outputs and decides whether a model may be released. All limits in `config.json` are placeholders, so every release is blocked until they are set and `thresholds_status` is `final`.

Needs Python 3.13 and `opa` 1.23.

```bash
pip install -r gate/requirements.txt
PYTHONPATH=gate python -m release_gate check <release_id>
PYTHONPATH=gate python -m release_gate promote <release_id>   # check, then record as last passing
python gate/demo.py /tmp/gate-demo                            # demo on made-up results
python -m pytest gate/tests -q && opa test gate/policy        # tests
```

A release is a folder `releases/<release_id>/` with `manifest.json`, `results.jsonl` and `behavior_results.jsonl`, in the formats under `schemas/`. Name it in `releases/candidate.json`. Change limits in an earlier pull request than the results.

Exit codes: 0 allowed, 1 blocked, 2 the gate could not run.

To run the demo on GitHub, open Actions, choose gate-demo and press "Run workflow".
