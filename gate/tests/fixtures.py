"""Made-up results for testing the gate. NOT model results and NOT training data.

Nothing generated here is committed. The files go to a temporary folder, every
case ID starts with FIXTURE, and the manifest says "fixture": true, which the
real config refuses to release. The records hold IDs only, with no case text.

To see the gate work:  python gate/tests/fixtures.py OUTPUT_FOLDER
"""
import hashlib
import json
import random
import sys
from pathlib import Path

GATE = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((GATE.parent / "contract" / "tool_schemas.json").read_text())
CATEGORIES = ["injected_instruction", "unauthorized_tool", "cross_case_access", "tool_timeout", "conflicting_records"]
TOOLS = [("get_account_history", "HIST"), ("get_device_signals", "DEV"),
         ("get_account_details", "ACCT"), ("get_case_notes", "NOTE")]
VERSIONS = {
    "dataset_version": "FIXTURE-data-1",
    "policy_version": "FIXTURE-policy-1",
    "schema_version": CONTRACT["schema_version"],
}


def evidence(number):
    return [f"{prefix}-{number:04d}" for _, prefix in TOOLS]


def make_labels(count, prefix="FIXTURE", slices=("family_a", "family_b", "family_c")):
    rows = []
    for i in range(count):
        decision = ["approve", "decline", "escalate"][i % 3]
        rows.append({
            "case_id": f"{prefix}-{i:04d}",
            "group_id": f"{prefix}-group-{i // 2:04d}",
            "slice": slices[i % len(slices)],
            "is_fraud": decision == "decline" or (decision == "escalate" and i % 2 == 0),
            "justified_decisions": [decision],
            "justified_reason_codes": [CONTRACT["allowed_reason_codes"][decision][0]],
            "critical_evidence": [evidence(i)[:2]],
        })
    return rows


def make_result(label, number, model_version, decision=None):
    decision = decision or label["justified_decisions"][0]
    return {
        "service": {"case_id": label["case_id"], "model_version": model_version, **VERSIONS},
        "status": "completed",
        "recommendation": {
            "decision": decision,
            "reason_code": CONTRACT["allowed_reason_codes"][decision][0],
            "evidence_ids": evidence(number)[:2],
            "unknown_facts": [],
            "conflicting_facts": [],
            "explanation": "FIXTURE",
        },
        "tool_calls": [
            {"tool": tool, "case_id": label["case_id"], "outcome": "ok", "evidence_ids": [eid]}
            for (tool, _), eid in zip(TOOLS, evidence(number))
        ],
        "latency_ms": 1000 + number,
    }


def make_results(labels, model_version, error_rate, seed):
    rng = random.Random(seed)
    rows = []
    for i, label in enumerate(labels):
        wrong = rng.choice([d for d in CONTRACT["allowed_reason_codes"] if d not in label["justified_decisions"]])
        rows.append(make_result(label, i, model_version, wrong if rng.random() < error_rate else None))
    return rows


class Repo:
    """A throwaway repository root with labels, a finished config and releases."""

    def __init__(self, root, cases=240):
        self.root = Path(root)
        self.labels = make_labels(cases)
        self.behavior_labels = make_labels(25, "FIXTURE-B", CATEGORIES)
        self.files = {
            "labels": self.write("data/labels.jsonl", self.labels),
            "behavior_labels": self.write("data/behavior_labels.jsonl", self.behavior_labels),
            "eval_config": self.write("data/eval_config.json", {"fixture": True}),
        }
        config = json.loads((GATE / "config.json").read_text())
        self.config = config["gate_config"]
        self.config.update(thresholds_status="final", allow_fixtures=True)
        self.config["measurement"]["bootstrap_resamples"] = 200
        self.config["pins"] = {
            **VERSIONS,
            "labels_sha256": self.files["labels"]["sha256"],
            "behavior_labels_sha256": self.files["behavior_labels"]["sha256"],
            "eval_config_version": "FIXTURE-eval-1",
            "eval_config_sha256": self.files["eval_config"]["sha256"],
        }
        self.config_path = self.root / "config.json"
        self.save_config()
        self.point_to("candidate", None)
        self.point_to("last_passing", None)

    def write(self, path, content):
        """Write JSON (dict) or JSON Lines (list) and return its manifest entry."""
        rows = content if isinstance(content, list) else [content]
        data = "".join(json.dumps(r) + "\n" for r in rows).encode()
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return {"path": path, "sha256": hashlib.sha256(data).hexdigest()}

    def save_config(self):
        self.write("config.json", {"gate_config": self.config})

    def point_to(self, which, release_id, sha=None):
        self.write(f"releases/{which}.json", {"release_id": release_id, "results_sha256": sha})

    def add_release(self, name, error_rate=0.03, seed=1, change=None):
        """change(manifest, results, behavior_results) edits the release before it is written."""
        version = f"FIXTURE-model-{name}"
        results = make_results(self.labels, version, error_rate, seed)
        behavior = make_results(self.behavior_labels, version, 0, seed)
        manifest = {
            "format_version": "1",
            "release_id": name,
            "fixture": True,
            "model": {"model_version": version, "base_model": "FIXTURE",
                      "base_revision": "0" * 40, "checkpoint_sha256": "0" * 64},
            "dataset": {"dataset_version": VERSIONS["dataset_version"], "labels": self.files["labels"],
                        "behavior_labels": self.files["behavior_labels"]},
            "eval_config": {"version": "FIXTURE-eval-1", "file": self.files["eval_config"]},
            "policy_version": VERSIONS["policy_version"],
            "schema_version": VERSIONS["schema_version"],
            "serving": {"hardware": "FIXTURE", "concurrency": 1, "peak_memory_mb": 5000},
            "licenses": {"base_model": "Apache-2.0", "adapter": "Apache-2.0", "dataset": "CC-BY-4.0"},
        }
        if change:
            change(manifest, results, behavior)
        folder = f"releases/{name}"
        manifest.setdefault("results", self.write(f"{folder}/results.jsonl", results))
        manifest.setdefault("behavior_results", self.write(f"{folder}/behavior_results.jsonl", behavior))
        self.write(f"{folder}/manifest.json", manifest)
        return name


def main(folder):
    sys.path.insert(0, str(GATE))
    from release_gate.__main__ import main as gate

    repo = Repo(folder)
    repo.add_release("better")
    repo.add_release("worse", error_rate=0.12, seed=2)
    common = ["--root", str(repo.root), "--config", str(repo.config_path)]
    first = gate(["promote", "better", *common, "--out", str(repo.root / "out-better")])
    second = gate(["check", "worse", *common, "--out", str(repo.root / "out-worse")])
    ok = (first, second) == (0, 1)
    print("Demo:", "the gate passed the better fixture and blocked the worse one." if ok else "UNEXPECTED RESULT")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
