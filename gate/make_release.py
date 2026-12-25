"""Turn the final test's results into a release folder that the gate can judge.

    PYTHONPATH=gate python gate/make_release.py runs/final-main-2 --release-id main-2 \\
        --labels evaluation/holdout_labels.jsonl --behavior-labels evaluation/behavior_labels.jsonl \\
        --adapter adapter_model.safetensors \\
        --license base_model=Apache-2.0 --license adapter=... --license dataset=...

Reads the folder written by smoke_test/run_final_test.sh and writes
releases/RELEASE_ID/. It decides nothing: run `python -m release_gate check` next.
Challenge cases without a behavior label are left out here. Report them separately.
"""

import argparse
import hashlib
import json
from pathlib import Path

from release_gate.inputs import GATE_DIR, InputError, load_json

EVAL_CONFIG = "agent/config.json"


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def file_entry(root, path):
    return {"path": str(path), "sha256": hashlib.sha256((Path(root) / path).read_bytes()).hexdigest()}


def peak_memory(*folders):
    """Highest reading. An interrupted run leaves one file per part."""
    for folder in folders:
        if not list(folder.glob("memory-*.json")):
            raise InputError(f"{folder}: no memory reading")
    return max(load_json(f)["peak_memory_mb"] for folder in folders for f in folder.glob("memory-*.json"))


def make(root, results, release_id, labels, behavior_labels, adapter, licenses, fixture=False):
    """Write the release and return its folder."""
    root, results = Path(root), Path(results)
    main, challenge = results / "tuned-holdout", results / "tuned-challenge"
    run, other = load_json(main / "run.json"), load_json(challenge / "run.json")
    for key in ("service", "served_model", "config", "contract"):
        if run[key] != other[key]:
            raise InputError(f"the holdout and challenge runs used a different {key}")
    config = file_entry(root, EVAL_CONFIG)
    if config["sha256"] != run["config"]["sha256"]:
        raise InputError(f"{EVAL_CONFIG} is not the file the test used")
    service = run["service"]
    tested = load_json(results / "models.json")
    model = tested["models"].get(Path(run["served_model"]).name)
    if model is None:
        raise InputError(f"models.json does not describe {run['served_model']}")
    training = load_json(results / "training_manifest.json")

    memory = peak_memory(main, challenge)
    adapter_sha256 = hashlib.sha256(Path(adapter).read_bytes()).hexdigest()

    out = Path("releases") / release_id
    if (root / out).exists():
        raise InputError(f"{out} already exists. A release is never overwritten.")
    wanted = {row["case_id"] for row in rows(root / behavior_labels)}
    behavior = [r for r in rows(challenge / "results.jsonl") if r["service"]["case_id"] in wanted]
    (root / out).mkdir(parents=True)
    (root / out / "results.jsonl").write_bytes((main / "results.jsonl").read_bytes())
    (root / out / "behavior_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in behavior))
    manifest = {
        "format_version": "1",
        "release_id": release_id,
        "fixture": fixture,
        "code_commit": (results / "code_commit").read_text().strip(),
        "model": {
            "model_version": service["model_version"],
            "base_model": training["fingerprint"]["model_id"],
            "base_revision": training["model_commit"],
            "adapter_sha256": adapter_sha256,
            "checkpoint_sha256": model["weights_sha256"],
            "quantization": f"MLX {model['conversion']['bits']}-bit",
            "chat_template_sha256": model["chat_template_sha256"],
        },
        "dataset": {
            "dataset_version": service["dataset_version"],
            "labels": file_entry(root, labels),
            "behavior_labels": file_entry(root, behavior_labels),
        },
        "eval_config": {"version": run["config"]["version"], "file": config},
        "policy_version": service["policy_version"],
        "schema_version": service["schema_version"],
        "results": file_entry(root, out / "results.jsonl"),
        "behavior_results": file_entry(root, out / "behavior_results.jsonl"),
        "serving": {
            "hardware": tested["hardware"],
            "server": ", ".join(f"{name} {v}" for name, v in tested["packages"].items()) or "unknown",
            "concurrency": 1,
            "peak_memory_mb": memory,
        },
        "licenses": licenses,
    }
    (root / out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return root / out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--labels", required=True, help="path from the repository root")
    parser.add_argument("--behavior-labels", required=True, help="path from the repository root")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--license", action="append", default=[], metavar="COMPONENT=SPDX")
    parser.add_argument("--root", type=Path, default=GATE_DIR.parent)
    args = parser.parse_args(argv)
    try:
        licenses = dict(item.split("=", 1) for item in args.license)
        folder = make(args.root, args.results, args.release_id, args.labels, args.behavior_labels,
                      args.adapter, licenses)
    except (InputError, KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"No release was made: {exc}\n")
    print(f"Wrote {folder}. Next: python -m release_gate check {args.release_id}")


if __name__ == "__main__":
    main()
