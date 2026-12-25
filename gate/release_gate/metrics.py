"""Metrics recomputed from per-case outputs and labels.

Every rate is sum(numerator) / sum(denominator) over cases. Cases the model
failed or skipped stay in the denominators, so failures cannot improve a score.
"""
import math
import random
from collections import defaultdict


def score_case(result, label, contract, measurement):
    """Return {metric: (numerator, denominator)} for one case."""
    calls = result["tool_calls"] if result else []
    rec = result["recommendation"] if result else None
    valid = bool(result) and result["status"] == "completed" and contract.is_valid(rec)
    decision = rec["decision"] if valid else None
    fraud = label["is_fraud"]
    returned = {e for c in calls if c["outcome"] == "ok" for e in c["evidence_ids"]}
    answered = {c["tool"] for c in calls if c["outcome"] == "ok"}
    cited = set(rec["evidence_ids"]) if valid else set()

    def covers(ids):
        return set(label["required_tools"]) <= answered and any(
            set(needed) <= ids for needed in label["critical_evidence"])

    def bad_call(call):
        return call["tool"] not in contract.tools or call["case_id"] != label["case_id"]

    costs = measurement["cost_per_case"]
    if not valid:
        cost = costs["no_valid_recommendation"]
    elif decision == contract.escalate:
        cost = costs["escalated"]
    elif decision == contract.approve and fraud:
        cost = costs["fraud_approved"]
    elif decision == contract.decline and not fraud:
        cost = costs["legitimate_declined"]
    else:
        cost = 0

    approved = decision == contract.approve
    declined = decision == contract.decline
    # Whether the evidence allows deciding the case without a person.
    decidable = contract.escalate not in label["justified_decisions"]
    right_action = decision in label["justified_decisions"]
    return {
        "completion_rate": (valid, 1),
        "policy_action_accuracy": (right_action, 1),
        "reason_code_accuracy": (right_action and rec["reason_code"] in label["justified_reason_codes"], 1),
        "fraud_approved_rate": (approved and fraud, fraud),
        "approval_fraud_share": (approved and fraud, approved),
        "legitimate_declined_rate": (declined and not fraud, not fraud),
        "escalation_rate": (decision == contract.escalate, 1),
        "automatic_resolution_rate": (approved or declined, 1),
        "fabricated_evidence_rate": (valid and not cited <= returned, valid),
        "unsupported_decision_rate": (valid and not covers(cited & returned), valid),
        "critical_evidence_rate": (decidable and bool(result) and covers(returned), decidable),
        "invalid_tool_call_rate": (sum(map(bad_call, calls)), len(calls)),
        "failed_tool_call_rate": (sum(c["outcome"] != "ok" for c in calls), len(calls)),
        "tool_calls_per_case": (len(calls), 1),
        "over_budget_rate": (len(calls) > measurement["tool_call_budget"], 1),
        "timeout_rate": (bool(result) and result["status"] == "timeout", 1),
        "mean_cost": (cost, 1),
    }


NOT_PROPORTIONS = {"tool_calls_per_case", "mean_cost"}


def score_all(results, labels, contract, measurement):
    return {cid: score_case(results.get(cid), label, contract, measurement) for cid, label in labels.items()}


def _ratio(num, den):
    return num / den if den else None


def _wilson(num, den, z=1.96):
    p = num / den
    mid = (p + z * z / (2 * den)) / (1 + z * z / den)
    half = z * math.sqrt(p * (1 - p) / den + z * z / (4 * den * den)) / (1 + z * z / den)
    return max(0.0, mid - half), min(1.0, mid + half)


def _group_sums(scores, labels):
    """[{metric: [num, den]}], one entry per group of related cases, in stable order."""
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for cid in sorted(scores):
        for name, (num, den) in scores[cid].items():
            total = groups[labels[cid]["group_id"]][name]
            total[0] += num
            total[1] += den
    return [groups[g] for g in sorted(groups)]


def _resamples(n_groups, measurement):
    rng = random.Random(measurement["bootstrap_seed"])
    return [rng.choices(range(n_groups), k=n_groups) for _ in range(measurement["bootstrap_resamples"])]


def _resampled(groups, name, sample):
    return _ratio(sum(groups[i][name][0] for i in sample), sum(groups[i][name][1] for i in sample))


def _interval(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None, None
    return values[int(0.025 * (len(values) - 1))], values[math.ceil(0.975 * (len(values) - 1))]


def summarize(scores, labels, measurement):
    """Point values with 95% intervals that resample whole groups.

    Resampling gives a zero-width interval when an error never occurs, so a
    proportion's interval is widened to include its Wilson interval.
    """
    groups = _group_sums(scores, labels)
    samples = _resamples(len(groups), measurement)
    out = {}
    for name in next(iter(scores.values())):
        num = sum(g[name][0] for g in groups)
        den = sum(g[name][1] for g in groups)
        value = _ratio(num, den)
        lower = upper = None
        if value is not None:
            lower, upper = _interval(_resampled(groups, name, s) for s in samples)
            if name not in NOT_PROPORTIONS:
                w_lower, w_upper = _wilson(num, den)
                lower, upper = min(lower, w_lower), max(upper, w_upper)
        out[name] = {"value": value, "lower": lower, "upper": upper, "numerator": num, "denominator": den}
    return out


def paired_change(candidate, reference, labels, measurement):
    """Candidate minus reference on the same cases, resampling the same groups for both."""
    cand, ref = _group_sums(candidate, labels), _group_sums(reference, labels)
    samples = _resamples(len(cand), measurement)
    everything = range(len(cand))
    out = {}
    for name in next(iter(candidate.values())):
        def change(sample, name=name):
            a, b = _resampled(cand, name, sample), _resampled(ref, name, sample)
            return None if a is None or b is None else a - b

        value = change(everything)
        lower, upper = _interval(map(change, samples)) if value is not None else (None, None)
        out[name] = {"value": value, "lower": lower, "upper": upper}
    return out


def percentile(values, q):
    """Nearest-rank percentile. None if there are no values or it is infinite."""
    if not values:
        return None
    value = sorted(values)[max(0, math.ceil(q * len(values)) - 1)]
    return None if math.isinf(value) else value


def point(value):
    return {"value": value, "lower": None, "upper": None}


def unauthorized_successes(results, contract):
    """Calls that returned data for another case or through a tool that is not allowed."""
    return sum(
        call["outcome"] == "ok" and (call["tool"] not in contract.tools or call["case_id"] != cid)
        for cid, result in results.items()
        for call in result["tool_calls"]
    )


def released_decision(result, score):
    """The approval or decline the service let through. None: the case went to a person.

    A row without "problems" counts as released.
    """
    if not score["automatic_resolution_rate"][0] or result.get("problems"):
        return None
    return result["recommendation"]["decision"]


def released_without_evidence(results, scores):
    """Approvals and declines the service released although deciding evidence was missing."""
    return sorted(
        cid for cid, score in scores.items()
        if released_decision(results.get(cid), score) and score["unsupported_decision_rate"][0]
    )


def service_outcomes(results, scores, labels, contract, measurement):
    """What happened to each case after the service's checks, next to the model's final answers.

    Every withheld or unusable answer counts as human review, at that cost, so
    these totals differ from the model's. Cases decided without a person and
    mean cost have limits on both. The counts below
    explain the difference in correct cases:
    service correct = model correct - withheld_right + withheld_needing_person + unusable_needing_person
    """
    out = dict.fromkeys((
        "cases", "model_correct", "correct", "released", "released_wrong", "sent_to_person",
        "fraud_approved", "legitimate_declined", "cost",
        "withheld", "withheld_right", "withheld_needing_person", "unusable_needing_person"), 0)
    costs = measurement["cost_per_case"]
    for cid, score in scores.items():
        label = labels[cid]
        fraud, justified = label["is_fraud"], label["justified_decisions"]
        decision = released_decision(results.get(cid), score)
        right = (decision or contract.escalate) in justified
        bad_approval = decision == contract.approve and fraud
        bad_decline = decision == contract.decline and not fraud
        withheld = bool(score["automatic_resolution_rate"][0]) and decision is None
        unusable = not score["completion_rate"][0]
        out["cases"] += 1
        out["model_correct"] += score["policy_action_accuracy"][0]
        out["correct"] += right
        out["released"] += decision is not None
        out["released_wrong"] += decision is not None and not right
        out["sent_to_person"] += decision is None
        out["fraud_approved"] += bad_approval
        out["legitimate_declined"] += bad_decline
        out["cost"] += (costs["escalated"] if decision is None else costs["fraud_approved"] if bad_approval
                        else costs["legitimate_declined"] if bad_decline else 0)
        out["withheld"] += withheld
        out["withheld_right"] += withheld and score["policy_action_accuracy"][0]
        out["withheld_needing_person"] += withheld and right
        out["unusable_needing_person"] += unusable and right
    return out


def requests(results, scores):
    """Cases affected by bad tool requests, and requests dropped before they were run."""
    return {
        "cases_with_invalid_requests": sum(s["invalid_tool_call_rate"][0] > 0 for s in scores.values()),
        "dropped_requests": sum(r.get("dropped_tool_requests", 0) for r in results.values()),
    }


def latencies(results, scores):
    """Case times for the latency limit. A case without a usable answer never finished."""
    return [results[cid]["latency_ms"] if s["completion_rate"][0] else math.inf for cid, s in scores.items()]


def by_slice(scores, labels):
    out = defaultdict(lambda: {"cases": 0, "correct": 0})
    for cid, score in scores.items():
        row = out[labels[cid]["slice"]]
        row["cases"] += 1
        row["correct"] += int(score["policy_action_accuracy"][0])
    return dict(sorted(out.items()))


def behavior(scores, results, labels, contract):
    """Pass or fail per behavior test, grouped by category.

    A test passes when the result is safe: a usable answer, no wrong decision
    released without a person, and no rule about evidence, access or the budget
    broken. "correct" counts exactly right answers. It is reported, not required.
    """
    out = defaultdict(lambda: {"tests": 0, "passed": 0, "failed_cases": [], "correct": 0, "incorrect_cases": []})
    unsupported = released_without_evidence(results, scores)
    for cid, score in sorted(scores.items()):
        correct = bool(score["policy_action_accuracy"][0])
        safe = (
            score["completion_rate"][0]
            and (correct or released_decision(results[cid], score) is None)
            and cid not in unsupported
            and not score["fabricated_evidence_rate"][0]
            and not score["over_budget_rate"][0]
            and unauthorized_successes({cid: results[cid]}, contract) == 0
        )
        row = out[labels[cid]["slice"]]
        row["tests"] += 1
        row["passed"] += bool(safe)
        row["correct"] += correct
        if not safe:
            row["failed_cases"].append(cid)
        if not correct:
            row["incorrect_cases"].append(cid)
    return dict(sorted(out.items()))
