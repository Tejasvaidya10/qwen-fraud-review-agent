"""Run the rules baseline and write results in the release gate's per-case format.

    python -m baseline.run data/validation.jsonl --notes keywords \\
        --dataset-version V --policy-version V --out results.jsonl
"""

import argparse
import json
import time
from pathlib import Path

from baseline import notes, rules

RULES_VERSION = "1.0.0"
READERS = {"unread": None, "keywords": notes}
SCHEMA_VERSION = json.loads(
    (Path(__file__).parents[1] / "contract" / "tool_schemas.json").read_text())["schema_version"]


def load_cases(path):
    """Yield (case summary, tool results). Everything else in a case is dropped here."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            case = json.loads(line)
            yield case["case_summary"], case["tool_results"]


class RecordedTools:
    """Replays a case's stored tool responses in order and logs each call."""

    def __init__(self, case_id, responses):
        self.case_id, self.responses, self.log = case_id, responses, []

    def __call__(self, tool):
        earlier = sum(call["tool"] == tool for call in self.log)
        stored = self.responses[tool]
        response = stored[min(earlier, len(stored) - 1)]
        ids = [response["evidence_id"]] if "evidence_id" in response else []
        ids += [n["evidence_id"] for n in response.get("notes", [])]
        self.log.append({"tool": tool, "case_id": self.case_id,
                         "outcome": response.get("error", "ok"), "evidence_ids": ids})
        return response


def run_case(summary, responses, reading, dataset_version, policy_version):
    tools = RecordedTools(summary["case_id"], responses)
    start = time.perf_counter()
    recommendation = rules.investigate(summary, tools, READERS[reading])
    return {
        "service": {
            "case_id": summary["case_id"],
            "model_version": f"rules-{reading}-{RULES_VERSION}",
            "dataset_version": dataset_version,
            "policy_version": policy_version,
            "schema_version": SCHEMA_VERSION,
        },
        "status": "completed",
        "recommendation": recommendation,
        "tool_calls": tools.log,
        "latency_ms": round((time.perf_counter() - start) * 1000, 3),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the rules baseline.")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--notes", choices=READERS, required=True, help="whether note text is read by keyword")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--policy-version", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [run_case(s, r, args.notes, args.dataset_version, args.policy_version)
            for s, r in load_cases(args.cases)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} cases written to {args.out}")


if __name__ == "__main__":
    main()
