"""Write the labels file that the release gate and the comparison script read.

    python -m evaluator.export_labels data/holdout.jsonl --out labels.jsonl

Labels come from the evaluator. If a case is malformed, or its stored decision,
reason code or facts disagree with the evaluator, nothing is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

from jsonschema import Draft202012Validator

from evaluator import policy
from evaluator.check_data import Report, check_format, check_label
from evaluator.contract import ROOT, schemas

LABEL_SCHEMA = ROOT.parent / "gate" / "schemas" / "case_label.schema.json"
DECIDING_NOTES = {"verified_denial", "verified_confirmation", "travel_confirmed"}


def _subsets(items):
    return (set(c) for n in range(len(items) + 1) for c in combinations(items, n))


def _smallest(sets):
    """Drop every set that contains another one."""
    kept = []
    for s in sorted(set(map(frozenset, sets)), key=lambda s: (len(s), sorted(s))):
        if not any(k <= s for k in kept):
            kept.append(s)
    return kept


def _settling(case: dict):
    """The final result of each tool, a test for whether some results settle the case,
    and the smallest sets of tools whose results do.

    Results settle the case if, with only those records, the outcome matches the
    full one and no further tool could change it.
    """
    summary, meanings = case["case_summary"], case["hidden"]["note_meanings"]
    final = policy.final_results(case["tool_results"])
    tried = {t: policy.MAX_ATTEMPTS for t in final}
    target = policy.decide(summary["amount_usd"], policy.derive_facts(summary, final, meanings))

    def settles(results):
        facts = policy.derive_facts(summary, results, meanings)
        return (policy.decide(summary["amount_usd"], facts) == target
                and not policy.useful_tools(summary, facts, results, tried))

    return final, settles, _smallest(t for t in _subsets(policy.TOOLS) if settles({k: final[k] for k in t}))


def required_tools(case: dict) -> list[str]:
    """Tools that every way of settling the case needs an answer from.

    This covers what evidence IDs cannot show, such as having read notes that
    hold nothing to cite. A tool that only ever fails is left out.
    """
    final, _, tool_sets = _settling(case)
    return sorted(t for t in frozenset.intersection(*tool_sets) if "error" not in final[t])


def critical_evidence(case: dict) -> list[list[str]]:
    """The smallest sets of evidence IDs that settle the case.

    Failed and stale results have no citable evidence, so they add no ID.
    Neither does an empty list of notes.
    """
    final, settles, tool_sets = _settling(case)
    meanings, paid = case["hidden"]["note_meanings"], policy.when(case["case_summary"]["authorized_at"])
    found = []
    for tools in tool_sets:
        results = {t: final[t] for t in tools}
        ids = {r["evidence_id"] for t, r in results.items() if t != policy.NOTES and policy.usable(r, paid)}
        notes = policy.usable(results.get(policy.NOTES), paid)
        if not notes:
            found.append(ids)
            continue
        deciding = [n["evidence_id"] for n in notes["notes"] if meanings[n["evidence_id"]] in DECIDING_NOTES]
        found += [ids | keep for keep in _smallest(
            keep for keep in _subsets(deciding)
            if settles({**results, policy.NOTES: {
                **notes, "notes": [n for n in notes["notes"] if n["evidence_id"] in keep]}}))]
    return [sorted(s) for s in _smallest(found)]


def label(case: dict) -> dict:
    ours, hidden = policy.evaluate_case(case), case["hidden"]
    return {
        "case_id": case["case_summary"]["case_id"],
        "group_id": hidden["group_id"],
        "slice": hidden["pattern"],
        "is_fraud": hidden["true_outcome"] == "fraud",
        "justified_decisions": [ours["decision"]],
        "justified_reason_codes": [ours["reason_code"]],
        "critical_evidence": critical_evidence(case),
        "required_tools": required_tools(case),
    }


def export(cases: list[dict]) -> tuple[list[dict], list[str]]:
    """Labels for the cases, and the problems that should stop them being written."""
    rep, spec, seen, rows = Report(), schemas(), set(), []
    check = Draft202012Validator(json.loads(LABEL_SCHEMA.read_text()))
    for case in cases:
        if not check_format(case, spec, rep):
            continue
        check_label(case, rep)
        row = label(case)
        if row["case_id"] in seen:
            rep.error(row["case_id"], "appears twice")
        seen.add(row["case_id"])
        for e in check.iter_errors(row):
            rep.error(row["case_id"], f"label does not fit the gate's format: {e.message[:120]}")
        rows.append(row)
    if not cases:
        rep.error("input", "no cases")
    return rows, rep.errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write labels in the release gate's format.")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{args.cases}: {exc}\n")
    rows, errors = export(cases)
    if errors:
        print(f"Nothing written. {len(errors)} problems:")
        for e in errors:
            print("  " + e)
        return 1
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    args.out.write_bytes(data)
    print(f"{len(rows)} labels written to {args.out}\nsha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
