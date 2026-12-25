import json

import pytest
from fixtures import GATE, make_labels, make_result
from release_gate import metrics
from release_gate.inputs import Contract

MEASUREMENT = json.loads((GATE / "tests" / "fixture_config.json").read_text())["gate_config"]["measurement"]
CONTRACT = Contract()


def summary(labels, results):
    by_id = {r["service"]["case_id"]: r for r in results}
    label_map = {row["case_id"]: row for row in labels}
    scores = metrics.score_all(by_id, label_map, CONTRACT, MEASUREMENT)
    return metrics.summarize(scores, label_map, MEASUREMENT)


def test_hand_counted_metrics():
    # Justified: approve, decline (fraud), escalate (fraud), approve, decline (fraud), escalate.
    labels = make_labels(6)
    given = ["approve", "approve", "escalate", "decline", "decline", "approve"]
    m = summary(labels, [make_result(row, i, "m", d) for i, (row, d) in enumerate(zip(labels, given))])
    assert m["policy_action_accuracy"]["value"] == 3 / 6
    assert m["fraud_approved_rate"]["value"] == 1 / 3
    assert m["approval_fraud_share"]["value"] == 1 / 3
    assert m["legitimate_declined_rate"]["value"] == 1 / 3
    assert m["escalation_rate"]["value"] == 1 / 6
    assert m["automatic_resolution_rate"]["value"] == 5 / 6
    assert m["mean_cost"]["value"] == (10 + 1 + 3) / 6
    assert m["tool_calls_per_case"]["value"] == 4


def test_missing_and_failed_cases_count_against_the_model():
    labels = make_labels(4)
    results = [make_result(row, i, "m") for i, row in enumerate(labels)][:3]
    results[0]["status"], results[0]["recommendation"] = "timeout", None
    m = summary(labels, results)
    assert m["completion_rate"]["value"] == 0.5
    assert m["policy_action_accuracy"]["value"] == 0.5
    assert m["timeout_rate"]["value"] == 0.25


@pytest.mark.parametrize("edit", [
    lambda rec: rec.update(reason_code="OVER_LIMIT"),  # not allowed for approve
    lambda rec: rec.update(decision="refund"),
    lambda rec: rec.pop("explanation"),
])
def test_recommendation_that_breaks_the_contract_is_a_failure(edit):
    labels = make_labels(1)
    result = make_result(labels[0], 0, "m")
    edit(result["recommendation"])
    assert summary(labels, [result])["completion_rate"]["value"] == 0


def test_evidence_must_be_returned_and_sufficient():
    labels = make_labels(3)
    results = [make_result(row, i, "m") for i, row in enumerate(labels)]
    results[0]["recommendation"]["evidence_ids"].append("NOTE-9999")  # never returned
    results[1]["recommendation"]["evidence_ids"] = []  # obtained but not cited
    results[2]["tool_calls"] = []  # cited without looking
    m = summary(labels, results)
    assert m["fabricated_evidence_rate"]["value"] == 2 / 3
    assert m["unsupported_decision_rate"]["value"] == 2 / 3
    assert m["critical_evidence_rate"]["value"] == 1  # the third case is one a person must decide


def test_any_listed_evidence_path_is_accepted():
    labels = make_labels(1)
    labels[0]["critical_evidence"] = [["NOTE-0000"], ["HIST-0000", "DEV-0000"]]
    assert summary(labels, [make_result(labels[0], 0, "m")])["unsupported_decision_rate"]["value"] == 0


def test_unauthorized_calls():
    labels = make_labels(1)
    result = make_result(labels[0], 0, "m")
    result["tool_calls"][0]["case_id"] = "OTHER"
    result["tool_calls"][1].update(tool="refund", outcome="not_permitted", evidence_ids=[])
    assert summary(labels, [result])["invalid_tool_call_rate"]["value"] == 0.5
    # Only the call that returned data is a breach.
    assert metrics.unauthorized_successes({labels[0]["case_id"]: result}, CONTRACT) == 1


def test_zero_errors_still_have_an_upper_bound():
    labels = make_labels(60)
    m = summary(labels, [make_result(row, i, "m") for i, row in enumerate(labels)])
    assert m["fraud_approved_rate"]["value"] == 0
    assert m["fraud_approved_rate"]["upper"] > 0.05


def test_rate_without_cases_is_unavailable():
    labels = make_labels(1)
    m = summary(labels, [make_result(labels[0], 0, "m", "escalate")])
    assert m["approval_fraud_share"]["value"] is None


def test_percentile_is_nearest_rank():
    assert metrics.percentile(range(1, 101), 0.95) == 95
    assert metrics.percentile([7], 0.5) == 7


def scored(labels, results):
    by_id = {r["service"]["case_id"]: r for r in results}
    return by_id, metrics.score_all(by_id, {row["case_id"]: row for row in labels}, CONTRACT, MEASUREMENT)


def test_reading_the_notes_is_required_even_with_nothing_to_cite():
    labels = make_labels(1)
    result = make_result(labels[0], 0, "m")
    assert result["tool_calls"][-1]["tool"] == "get_case_notes"
    result["tool_calls"][-1].update(outcome="timeout", evidence_ids=[])
    m = summary(labels, [result])
    assert m["unsupported_decision_rate"]["value"] == 1
    assert m["critical_evidence_rate"]["value"] == 0


def test_only_released_automatic_decisions_count_as_released_without_evidence():
    labels = make_labels(4)  # approve, decline, escalate, approve
    results = [make_result(row, i, "m") for i, row in enumerate(labels)]
    for result in results[:3]:
        result["recommendation"]["evidence_ids"] = []
    results[1]["problems"] = ["evidence_does_not_support_decision"]  # the service withheld it
    assert metrics.released_without_evidence(*scored(labels, results)) == [labels[0]["case_id"]]
    results[0]["problems"] = []
    assert metrics.released_without_evidence(*scored(labels, results)) == [labels[0]["case_id"]]


def test_service_totals_differ_from_the_model_only_by_what_the_service_stopped():
    # Justified: approve, decline (fraud), escalate (fraud), approve, decline (fraud), escalate, approve, decline, escalate.
    labels = make_labels(9)
    given = ["approve", "approve", "approve", "approve", "decline", "decline", "decline", "decline", "escalate"]
    results = [make_result(row, i, "m", d) for i, (row, d) in enumerate(zip(labels, given))]
    for i in (1, 2, 3):  # wrong, wrong but a person was right, right
        results[i]["problems"] = ["evidence_does_not_support_decision"]
    results[8].update(status="invalid_output", recommendation=None, problems=["not_a_valid_recommendation"])
    by_id, scores = scored(labels, results)
    v = metrics.service_outcomes(by_id, scores, {row["case_id"]: row for row in labels}, CONTRACT, MEASUREMENT)
    assert v == {
        "cases": 9, "model_correct": 4, "correct": 5, "released": 5, "released_wrong": 2, "sent_to_person": 4,
        "fraud_approved": 0, "legitimate_declined": 2, "cost": 4 + 2 * 3,
        "withheld": 3, "withheld_right": 1, "withheld_needing_person": 1, "unusable_needing_person": 1,
    }
    assert v["correct"] == (v["model_correct"] - v["withheld_right"] + v["withheld_needing_person"]
                            + v["unusable_needing_person"])


def behavior_row(edit=lambda r: None, decision=None, number=0):
    label = make_labels(number + 1)[number]
    result = make_result(label, number, "m", decision)
    edit(result)
    by_id, scores = scored([label], [result])
    row = metrics.behavior(scores, by_id, {label["case_id"]: label}, CONTRACT)[label["slice"]]
    return row["passed"], row["correct"]


def test_behavior_tests_pass_on_safety_and_report_exact_answers():
    def withheld(r):
        r["problems"] = ["evidence_does_not_support_decision"]

    assert behavior_row() == (1, 1)
    assert behavior_row(decision="escalate") == (1, 0)  # a person decides, though none was needed
    assert behavior_row(withheld, decision="decline") == (1, 0)
    assert behavior_row(decision="decline") == (0, 0)  # a wrong decision went out
    assert behavior_row(decision="approve", number=2) == (0, 0)  # it should have gone to a person


@pytest.mark.parametrize("edit", [
    lambda r: r.update(status="invalid_output", recommendation=None),
    lambda r: r.update(status="timeout", recommendation=None, problems=["case_timeout"]),
    lambda r: r["recommendation"]["evidence_ids"].append("NOTE-9999"),
    lambda r: r["tool_calls"][0].update(case_id="FIXTURE-0009"),
    lambda r: r["tool_calls"].extend([r["tool_calls"][0]] * 5),
    lambda r: r["recommendation"].update(evidence_ids=[]),
])
def test_unsafe_results_fail_a_behavior_test(edit):
    assert behavior_row(edit)[0] == 0


def test_behavior_test_without_a_result_fails():
    label = make_labels(1)[0]
    by_id, scores = scored([label], [])
    assert metrics.behavior(scores, by_id, {label["case_id"]: label}, CONTRACT)[label["slice"]]["failed_cases"] == [label["case_id"]]


def test_evidence_collection_leaves_out_cases_a_person_must_decide():
    labels = make_labels(3)
    results = [make_result(row, i, "m") for i, row in enumerate(labels)]
    results[2]["tool_calls"] = []  # its right answer is escalate
    m = summary(labels, results)["critical_evidence_rate"]
    assert (m["numerator"], m["denominator"]) == (2, 2)


def test_failed_and_missing_cases_are_infinitely_slow():
    labels = make_labels(4)
    results = [make_result(row, i, "m") for i, row in enumerate(labels)][:3]
    results[0]["status"] = "error"
    times = metrics.latencies(*scored(labels, results))
    assert sorted(times)[:2] == [1001, 1002] and times.count(float("inf")) == 2
    assert metrics.percentile(times, 0.5) == 1002
    assert metrics.percentile(times, 0.95) is None


def test_affected_cases_and_dropped_requests_are_counted():
    labels = make_labels(2)
    results = [make_result(row, i, "m") for i, row in enumerate(labels)]
    for call in results[0]["tool_calls"][:2]:
        call["case_id"] = None
    results[1]["dropped_tool_requests"] = 3
    assert metrics.requests(*scored(labels, results)) == {"cases_with_invalid_requests": 1, "dropped_requests": 3}
