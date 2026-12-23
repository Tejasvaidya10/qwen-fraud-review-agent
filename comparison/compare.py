"""Compare methods on the same cases, with the release gate's own metrics.

    PYTHONPATH=gate python -m comparison.compare labels.jsonl \\
        rules=rules.jsonl prompted=prompted.jsonl tuned=tuned.jsonl

Every other method is compared with the last one named. A case missing from a
results file counts as a failure for that method.
"""

import argparse
import json
from pathlib import Path

from release_gate import inputs, metrics

SHOWN = ("policy_action_accuracy", "reason_code_accuracy", "fraud_approved_rate", "approval_fraud_share",
         "legitimate_declined_rate", "escalation_rate", "automatic_resolution_rate", "completion_rate",
         "fabricated_evidence_rate", "unsupported_decision_rate", "critical_evidence_rate",
         "tool_calls_per_case", "mean_cost")


def read(path):
    data = inputs.read_bytes(path)
    return inputs.File(data, "", "")


def score(labels_path, result_paths, measurement):
    """Return (labels, results, scores), the last two by method name."""
    contract = inputs.Contract()
    labels = inputs.load_labels(read(labels_path), contract, labels_path)
    results, versions = {}, set()
    for name, path in result_paths.items():
        rows = results[name] = inputs.load_results(read(path), contract, path)
        if extra := rows.keys() - labels.keys():
            raise inputs.InputError(f"{path}: {len(extra)} cases have no label, such as {min(extra)}")
        versions |= {tuple(r["service"][k] for k in ("dataset_version", "policy_version", "schema_version"))
                     for r in rows.values()}
    if len(versions) > 1:
        raise inputs.InputError(f"results come from different dataset, policy or schema versions: {sorted(versions)}")
    return labels, results, {n: metrics.score_all(r, labels, contract, measurement) for n, r in results.items()}


def compare(labels_path, result_paths, measurement):
    """Return {"methods": {name: summary}, "changes": {name: last method minus this one}}."""
    labels, _, scores = score(labels_path, result_paths, measurement)
    *others, last = scores
    return {
        "methods": {n: metrics.summarize(s, labels, measurement) for n, s in scores.items()},
        "changes": {n: metrics.paired_change(scores[last], scores[n], labels, measurement) for n in others},
    }


def _cell(row, signed=False):
    if row["value"] is None:
        return "n/a"
    form = "{:+.3f}" if signed else "{:.3f}"
    return "{} ({} to {})".format(*(form.format(row[k]) for k in ("value", "lower", "upper")))


def table(report):
    names, last = list(report["methods"]), list(report["methods"])[-1]
    heads = ["metric", *names, *(f"{last} minus {n}" for n in report["changes"])]
    lines = ["Values with 95% intervals.", "", "| " + " | ".join(heads) + " |", "|---" * len(heads) + "|"]
    for metric in SHOWN:
        cells = [_cell(report["methods"][n][metric]) for n in names]
        cells += [_cell(c[metric], signed=True) for c in report["changes"].values()]
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare methods on the same cases.")
    parser.add_argument("labels", type=Path)
    parser.add_argument("results", nargs="+", metavar="NAME=FILE")
    args = parser.parse_args(argv)
    paths = dict(r.split("=", 1) if "=" in r else parser.error(f"{r}: expected NAME=FILE") for r in args.results)
    if len(paths) != len(args.results):
        parser.error("each NAME must be different")
    config = json.loads((inputs.GATE_DIR / "config.json").read_text())["gate_config"]
    try:
        print(table(compare(args.labels, paths, config["measurement"])))
    except inputs.InputError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
