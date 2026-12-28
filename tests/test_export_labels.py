"""Uses the placeholder records from test_evaluator.py. They are not training data."""

import json
import random
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "gate")]

from release_gate import inputs, metrics  # noqa: E402
from test_evaluator import make, make_trace, random_case  # noqa: E402

from evaluator import policy  # noqa: E402
from evaluator.export_labels import critical_evidence, export, main  # noqa: E402

H, D, A = "HIST-0001", "DEV-0001", "ACCT-0001"
N0, N1 = "NOTE-0000", "NOTE-0001"


@pytest.mark.parametrize("options,expected", [
    (dict(amount=5000), [[]]),
    (dict(meanings=["verified_denial"]), [[N0]]),
    (dict(meanings=["irrelevant", "verified_denial"]), [[N1]]),
    (dict(meanings=["verified_denial", "verified_denial"]), [[N0], [N1]]),
    (dict(meanings=["verified_denial", "verified_confirmation"]), [[N0, N1]]),
    (dict(linked=2, attempts=4), [[D]]),
    (dict(linked=2, address_known=False), [[D, H]]),
    (dict(linked=2, address_known=False, ip="FR"), [[A, D], [D, H]]),
    (dict(linked=2, meanings=["verified_confirmation"]), [[D, N0]]),
    (dict(meanings=["verified_confirmation"]), [[D, N0]]),  # a long-known device rules out S2 alone
    (dict(meanings=["verified_confirmation"], first_seen=1), [[A, D, N0]]),
    (dict(ip="FR", attempts=4, meanings=["travel_confirmed"]), [[D, H, N0]]),  # the travel note settles M4
    (dict(), [[A, D, H]]),
])
def test_critical_evidence(options, expected):
    assert critical_evidence(make(**options)) == expected


def test_stale_and_failed_results_are_not_critical_evidence():
    assert all(D not in s for s in critical_evidence(make(stale=[policy.DEVICE])))
    assert all(D not in s for s in critical_evidence(make(fail=[policy.DEVICE])))


@pytest.fixture(scope="module")
def cases():
    rng = random.Random(5)
    return [random_case(rng, n) for n in range(600)]


def run(case, rng):
    """The gate's result row for a trace that follows the policy and cites everything it saw."""
    messages = make_trace(case, rng)["messages"]
    calls = []
    for reply in (m for m in messages if m["role"] == "tool"):
        got = json.loads(reply["content"])
        ids = [got["evidence_id"]] if "evidence_id" in got else [n["evidence_id"] for n in got.get("notes", [])]
        calls.append({"tool": reply["name"], "case_id": case["case_summary"]["case_id"],
                      "outcome": got.get("error", "ok"), "evidence_ids": ids})
    recommendation = json.loads(messages[-1]["content"])
    del recommendation["note_facts"]  # the service takes these off too
    return {"status": "completed", "tool_calls": calls, "recommendation": recommendation}


def test_correct_investigations_score_full_marks_in_the_gate(cases, tmp_path):
    source, out = tmp_path / "cases.jsonl", tmp_path / "labels.jsonl"
    source.write_text("\n".join(map(json.dumps, cases)))
    assert main([str(source), "--out", str(out)]) == 0
    contract = inputs.Contract()
    labels = inputs.load_labels(inputs.File(out.read_bytes(), "", ""), contract, "labels")
    assert list(labels) == [c["case_summary"]["case_id"] for c in cases]
    measurement = json.loads((inputs.GATE_DIR / "config.json").read_text())["gate_config"]["measurement"]
    rng = random.Random(6)
    for case in cases:
        label = labels[case["case_summary"]["case_id"]]
        score = metrics.score_case(run(case, rng), label, contract, measurement)
        for name in ("policy_action_accuracy", "reason_code_accuracy"):
            assert score[name] == (True, 1), (name, case["case_summary"]["case_id"])
        automatic = label["justified_decisions"] != ["escalate"]
        assert score["critical_evidence_rate"] == (automatic, automatic), case["case_summary"]["case_id"]
        assert score["unsupported_decision_rate"][0] is False


def test_outcome_group_and_slice_are_copied():
    fraud = make(1)
    fraud["hidden"] |= {"true_outcome": "fraud", "pattern": "P", "group_id": "G"}
    rows, errors = export([fraud, make(2)])
    assert errors == []
    assert [r["is_fraud"] for r in rows] == [True, False]
    assert (rows[0]["slice"], rows[0]["group_id"]) == ("P", "G")


def wrong_decision(c): c[0]["hidden"]["decision"] = "decline"
def odd_outcome(c): c[0]["hidden"]["true_outcome"] = "yes"
def no_pattern(c): c[0]["hidden"]["pattern"] = ""
def twice(c): c.append(c[0])
def empty(c): c.clear()


@pytest.mark.parametrize("change", [wrong_decision, odd_outcome, no_pattern, twice, empty])
def test_nothing_is_written_when_a_case_is_wrong(tmp_path, change):
    rows = [make(1), make(2)]
    change(rows)
    source, out = tmp_path / "cases.jsonl", tmp_path / "labels.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)))
    assert main([str(source), "--out", str(out)]) == 1
    assert not out.exists()


def test_notes_are_required_even_when_there_is_nothing_to_cite():
    row, = export([make(1, meanings=[])])[0]
    assert row["required_tools"] == sorted(policy.TOOLS)
    assert not any(i.startswith("NOTE") for ids in row["critical_evidence"] for i in ids)


def test_a_tool_that_never_answers_is_not_required():
    row, = export([make(1, fail=[policy.DEVICE])])[0]
    assert policy.DEVICE not in row["required_tools"]
