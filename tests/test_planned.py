"""Tests for the planned comparisons. Every result here is made up."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "gate")]

from comparison import planned  # noqa: E402

COSTS = {"fraud_approved": 25, "legitimate_declined": 10, "escalated": 1, "no_valid_recommendation": 2}


def label(cid, decision, fraud=False, note=False):
    return {"case_id": cid, "group_id": cid, "is_fraud": fraud, "justified_decisions": [decision],
            "critical_evidence": [["NOTE-1" if note else "DEV-1"]]}


def row(cid, decision, **extra):
    answer = {"decision": decision} if decision else None
    return {"service": {"case_id": cid}, "status": "completed" if decision else "invalid_output",
            "recommendation": answer, "problems": [], **extra}


def save(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_stages_and_costs(tmp_path):
    labels = {x["case_id"]: x for x in (label("a", "decline", fraud=True), label("b", "approve"),
                                        label("c", "escalate"), label("d", "approve"), label("e", "approve"))}
    path = save(tmp_path / "r.jsonl", [
        row("a", "decline", first_recommendation={"decision": "approve"}),
        row("b", "decline", problems=["note_reading_disagrees"]),
        row("c", None),
        row("d", "approve")])
    got = {s: planned.outcomes(path, s, labels, COSTS) for s in planned.STAGES}
    assert got["first"] == {"a": (False, 25), "b": (False, 10), "c": (False, 2), "d": (True, 0), "e": (False, 2)}
    assert got["final"] == got["first"] | {"a": (True, 0)}
    assert got["service"] == got["final"] | {"b": (False, 1), "c": (True, 1)}


def test_an_answer_the_gate_rejects_counts_as_none():
    never = lambda answer: False  # noqa: E731
    assert planned.decision(row("a", "approve"), "final", never) is None
    assert planned.decision(row("a", "approve"), "service", never) == "escalate"


def test_change_and_note_subset():
    labels = {f"{i}": label(f"{i}", "approve", note=i < 40) for i in range(100)}
    cases = [{"case_summary": {"case_id": c}, "hidden": {
        "note_meanings": {"NOTE-1": "verified_denial"} if int(c) < 40 else {},
        "note_templates": {"NOTE-1": f"verified_denial.{int(c) % 2}"} if int(c) < 40 else {}}} for c in labels]
    right = {c: (True, 0) for c in labels}
    other = {c: (int(c) >= 40, 0) for c in labels}
    note, overall, cost = planned.compare(cases, labels, right, other)
    assert (note["cases"], note["change"], note["clear"]) == (40, 1, True)
    assert overall["change"] == pytest.approx(0.4) and overall["ci98"][0] <= overall["ci95"][0] < 0.4
    assert not cost["clear"]
    assert len(planned.clusters(cases, labels, by_wording=True)) == 62
