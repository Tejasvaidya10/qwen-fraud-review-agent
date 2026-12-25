"""Build the report that the Rego policy judges. No allow or block logic here."""
import math

from . import metrics
from .inputs import Contract, InputError, load_json, load_labels, load_manifest, load_results, named_file


def _coverage(results, labels):
    return {
        "missing_cases": sorted(set(labels) - set(results)),
        "unexpected_cases": sorted(set(results) - set(labels)),
    }


def _version_mismatches(results, manifest):
    expected = {
        "model_version": manifest["model"]["model_version"],
        "dataset_version": manifest["dataset"]["dataset_version"],
        "policy_version": manifest["policy_version"],
        "schema_version": manifest["schema_version"],
    }
    return [
        {"case_id": cid, "field": field, "expected": want, "found": row["service"].get(field)}
        for cid, row in sorted(results.items())
        for field, want in expected.items()
        if row["service"].get(field) != want
    ]


def _reference(root, labels, candidate, candidate_scores, contract, measurement):
    pointer = load_json(root / "releases" / "last_passing.json")
    if not isinstance(pointer, dict) or "release_id" not in pointer:
        raise InputError("releases/last_passing.json: release_id is missing (use null if no model has passed)")
    if pointer["release_id"] is None:
        return None
    manifest = load_manifest(root, pointer["release_id"])
    file = named_file(root, manifest["results"])
    results = load_results(file, contract, "last passing results")
    scores = metrics.score_all(results, labels, contract, measurement)
    return {
        "release_id": pointer["release_id"],
        "model_version": manifest["model"]["model_version"],
        "same_labels": manifest["dataset"]["labels"]["sha256"] == candidate["dataset"]["labels"]["sha256"],
        "same_versions": all(manifest[k] == candidate[k] for k in ("policy_version", "schema_version", "eval_config")),
        "results_unchanged": file.actual == manifest["results"]["sha256"] == pointer.get("results_sha256"),
        "change": metrics.paired_change(candidate_scores, scores, labels, measurement),
        **_coverage(results, labels),
    }


def build(root, release_id, config, contract=None):
    contract = contract or Contract()
    measurement = config["measurement"]
    manifest = load_manifest(root, release_id)
    files = {
        "results": named_file(root, manifest["results"]),
        "behavior_results": named_file(root, manifest["behavior_results"]),
        "labels": named_file(root, manifest["dataset"]["labels"]),
        "behavior_labels": named_file(root, manifest["dataset"]["behavior_labels"]),
        "eval_config": named_file(root, manifest["eval_config"]["file"]),
    }
    labels = load_labels(files["labels"], contract, "labels")
    results = load_results(files["results"], contract, "results")
    b_labels = load_labels(files["behavior_labels"], contract, "behavior labels")
    b_results = load_results(files["behavior_results"], contract, "behavior results")

    scores = metrics.score_all(results, labels, contract, measurement)
    b_scores = metrics.score_all(b_results, b_labels, contract, measurement)
    values = metrics.summarize(scores, labels, measurement)
    latencies = metrics.latencies(results, scores)
    finished = [ms for ms in latencies if ms != math.inf]
    values["latency_p50_ms"] = metrics.point(metrics.percentile(latencies, 0.5))
    values["latency_p95_ms"] = metrics.point(metrics.percentile(latencies, 0.95))
    values["usable_latency_p95_ms"] = metrics.point(metrics.percentile(finished, 0.95))
    service = metrics.service_outcomes(results, scores, labels, contract, measurement)
    values["service_automatic_resolution_rate"] = metrics.point(service["released"] / service["cases"])
    values["service_mean_cost"] = metrics.point(service["cost"] / service["cases"])
    values["peak_memory_mb"] = metrics.point(manifest["serving"]["peak_memory_mb"])

    fraud = sum(row["is_fraud"] for row in labels.values())
    return {
        "report_format": "1",
        "release_id": release_id,
        "fixture": manifest["fixture"],
        "model": manifest["model"],
        "serving": manifest["serving"],
        "licenses": manifest["licenses"],
        "versions": {
            "dataset_version": manifest["dataset"]["dataset_version"],
            "labels_sha256": files["labels"].actual,
            "behavior_labels_sha256": files["behavior_labels"].actual,
            "eval_config_version": manifest["eval_config"]["version"],
            "eval_config_sha256": files["eval_config"].actual,
            "policy_version": manifest["policy_version"],
            "schema_version": manifest["schema_version"],
        },
        "contract_schema_version": contract.schema_version,
        "hash_mismatches": sorted(name for name, f in files.items() if f.claimed != f.actual),
        "version_mismatches": _version_mismatches(results, manifest) + _version_mismatches(b_results, manifest),
        "coverage": {"main": _coverage(results, labels), "behavior": _coverage(b_results, b_labels)},
        "sample": {
            "cases": len(labels),
            "fraud": fraud,
            "legitimate": len(labels) - fraud,
            "groups": len({row["group_id"] for row in labels.values()}),
        },
        "slices": metrics.by_slice(scores, labels),
        "metrics": values,
        "unauthorized_successes": metrics.unauthorized_successes(results, contract)
        + metrics.unauthorized_successes(b_results, contract),
        "released_without_evidence": metrics.released_without_evidence(results, scores)
        + metrics.released_without_evidence(b_results, b_scores),
        "requests": metrics.requests(results, scores),
        "service": service,
        "disclosures": config.get("disclosures", []),
        "code_commit": manifest["code_commit"],
        "behavior": metrics.behavior(b_scores, b_results, b_labels, contract),
        "reference": _reference(root, labels, manifest, scores, contract, measurement),
    }
