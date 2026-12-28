"""The fixtures build bare records with placeholder note text. They are not training data."""

import copy
import json
import random
from datetime import datetime, timedelta, timezone
from itertools import product

import pytest

from evaluator import policy
from evaluator.check_data import check_folder
from evaluator.contract import prompt, schemas

PAID = datetime(2026, 6, 15, 12, tzinfo=timezone.utc)


def ago(**k):
    return (PAID - timedelta(**k)).isoformat()


def make(n=0, meanings=(), linked=0, changed=None, first_seen=400, attempts=1, ip="US",
         address_known=True, amount=50, payments=4, split="train", stale=(), fail=(), retry=()):
    pay = f"PAY{n}"
    results = {
        policy.HISTORY: {"evidence_id": "HIST-0001", "as_of": ago(hours=1), "payments": [
            {"payment_id": f"OLD{n}-{i}", "paid_at": ago(days=10 + i), "amount_usd": 40, "device_id": f"D{n}",
             "shipping_address_id": f"A{n}" if address_known else f"B{n}", "dispute_status": "none"} for i in range(payments)]},
        policy.DEVICE: {"evidence_id": "DEV-0001", "as_of": ago(hours=1), "device_id": f"D{n}",
                        "first_seen_on_account": ago(days=first_seen), "ip_country": ip, "attempts_last_hour": attempts,
                        "linked_accounts": [{"account_id": f"L{n}-{i}", "last_fraud_chargeback_at": ago(days=5)} for i in range(linked)]},
        policy.ACCOUNT: {"evidence_id": "ACCT-0001", "as_of": ago(hours=1), "account_country": "US", "opened_at": ago(days=900),
                         "profile_changes": [{"field": "email", "changed_at": ago(hours=changed)}] if changed is not None else []},
        policy.NOTES: {"as_of": ago(hours=1), "notes": [
            {"evidence_id": f"NOTE-{i:04d}", "written_at": ago(hours=2), "author_role": "staff", "payment_id": pay,
             "text": f"placeholder {split} {chr(97 + i)}"} for i in range(len(meanings))]},
    }
    for t in stale:
        results[t]["as_of"] = ago(hours=25)
    err = {"error": "timeout", "retryable": True}
    if policy.NOTES in fail:
        meanings = ()  # no note is ever visible
    case = {"case_summary": {"case_id": f"C{n}", "payment_id": pay, "account_id": f"ACC{n}", "device_id": f"D{n}",
                             "shipping_address_id": f"A{n}", "amount_usd": amount, "authorized_at": PAID.isoformat()},
            "tool_results": {t: [err, err] if t in fail else [err, r] if t in retry else [r] for t, r in results.items()},
            "hidden": {"note_meanings": {f"NOTE-{i:04d}": m for i, m in enumerate(meanings)},
                       "note_templates": {f"NOTE-{i:04d}": f"{split}-{m}" for i, m in enumerate(meanings)},
                       "true_outcome": "legitimate", "pattern": "test", "group_id": f"G{n}", "pair_id": None, "split": split}}
    case["hidden"] |= policy.evaluate_case(case)
    return case


CASES = [
    (dict(), "ESTABLISHED_PATTERN"),
    (dict(meanings=["verified_confirmation"], address_known=False, attempts=9), "CUSTOMER_CONFIRMED"),
    (dict(meanings=["verified_denial"]), "CUSTOMER_DENIED"),
    (dict(linked=2, attempts=4), "CORROBORATED_RISK"),
    (dict(changed=72, first_seen=3, address_known=False), "CORROBORATED_RISK"),
    (dict(changed=73, first_seen=3, address_known=False), "NOT_CLEARED"),
    (dict(linked=2), "UNSUPPORTED_RISK"),
    (dict(linked=1), "ESTABLISHED_PATTERN"),
    (dict(linked=2, meanings=["verified_confirmation"]), "CONFLICTING_EVIDENCE"),
    (dict(meanings=["verified_confirmation", "verified_denial"]), "CONFLICTING_EVIDENCE"),
    (dict(amount=5000), "OVER_LIMIT"),
    (dict(ip="FR", attempts=4), "NOT_CLEARED"),
    (dict(ip="FR", attempts=4, meanings=["travel_confirmed"]), "ESTABLISHED_PATTERN"),
    (dict(payments=0), "NOT_CLEARED"),
    (dict(fail=[policy.NOTES]), "INSUFFICIENT_EVIDENCE"),
    (dict(stale=[policy.DEVICE]), "INSUFFICIENT_EVIDENCE"),
    (dict(retry=[policy.NOTES]), "ESTABLISHED_PATTERN"),
]


@pytest.mark.parametrize("options,code", CASES)
def test_reason_codes(options, code):
    assert policy.evaluate_case(make(**options))["reason_code"] == code


def test_all_reason_codes_covered():
    assert {c for _, c in CASES} == {c for v in schemas()["allowed_reason_codes"].values() for c in v}


def test_approve_and_decline_never_overlap_and_every_state_decides():
    allowed = schemas()["allowed_reason_codes"]
    for values in product((True, False, None), repeat=9):
        decision, code = policy._decide(values)
        assert code in allowed[decision]
        if decision == "approve":
            assert not any(values[:3])
        if decision == "decline":
            assert any(values[:3])


def random_case(rng, n, **extra):
    kinds = schemas()["note_meanings"]
    tools = list(policy.TOOLS)
    return make(n, meanings=rng.sample(kinds, rng.randint(0, 2)), linked=rng.choice([0, 0, 2]),
                changed=rng.choice([None, 10]), first_seen=rng.choice([1, 400]), attempts=rng.choice([1, 5]),
                ip=rng.choice(["US", "FR"]), address_known=rng.random() < .6, amount=rng.choice([50, 500, 6000]),
                payments=rng.choice([0, 4]), stale=[t for t in tools if rng.random() < .1],
                fail=[t for t in tools if rng.random() < .1], retry=[t for t in tools if rng.random() < .1], **extra)


def make_trace(case, rng):
    s, results, attempts, msgs = case["case_summary"], {}, {}, []
    while True:
        facts = policy.derive_facts(s, results, case["hidden"]["note_meanings"])
        useful = policy.useful_tools(s, facts, results, attempts)
        if not useful:
            break
        tool = rng.choice(sorted(useful))
        got = case["tool_results"][tool][attempts.get(tool, 0)]
        attempts[tool] = attempts.get(tool, 0) + 1
        results[tool] = got
        msgs += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
            "name": tool, "arguments": {"case_id": s["case_id"]}}}]},
            {"role": "tool", "name": tool, "content": json.dumps(policy.with_facts(s, results, got))}]
    decision, code = policy.decide(s["amount_usd"], facts)
    ids = [r["evidence_id"] for r in results.values() if "evidence_id" in r]
    ids += [n["evidence_id"] for r in results.values() for n in r.get("notes", [])]
    rec = {"note_facts": {k: facts[k] for k in ("S3", "C1", "M4")}, "decision": decision, "reason_code": code, "evidence_ids": ids, "unknown_facts": [],
           "conflicting_facts": [], "explanation": "placeholder"}
    return {"case_id": s["case_id"], "messages": [{"role": "system", "content": "x"},
            {"role": "user", "content": json.dumps(s)}, *msgs, {"role": "assistant", "content": json.dumps(rec)}]}


def test_stopping_early_never_changes_the_outcome():
    rng, short = random.Random(1), 0
    for n in range(4000):
        case = random_case(rng, n)
        trace = make_trace(case, rng)
        rec = json.loads(trace["messages"][-1]["content"])
        assert (rec["decision"], rec["reason_code"]) == (case["hidden"]["decision"], case["hidden"]["reason_code"])
        short += len(trace["messages"]) < 11
    assert short > 400


def save(folder, traces=(), **splits):
    for name, rows in {**splits, "traces": traces}.items():
        (folder / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


@pytest.fixture
def data():
    rng = random.Random(2)
    train = [random_case(rng, n) for n in range(150)]
    return train, [make(900, split="holdout")], [make_trace(c, rng) for c in train]


def test_clean_data_has_no_errors(tmp_path, data):
    train, holdout, traces = data
    save(tmp_path, traces, train=train, holdout=holdout)
    assert check_folder(tmp_path).errors == []


def break_label(t, h, tr): t[0]["hidden"]["decision"] = "approve" if t[0]["hidden"]["decision"] != "approve" else "decline"
def break_fact(t, h, tr): t[0]["hidden"]["facts"]["S1"] = "wrong"
def share_account(t, h, tr): h[0]["case_summary"]["account_id"] = t[0]["case_summary"]["account_id"]
def share_group(t, h, tr): h[0]["hidden"]["group_id"] = t[0]["hidden"]["group_id"]
def drop_field(t, h, tr): del t[0]["case_summary"]["amount_usd"]
def cite_unseen(t, h, tr):
    r = json.loads(tr[0]["messages"][-1]["content"]); r["evidence_ids"] = ["NOTE-9999"]
    tr[0]["messages"][-1]["content"] = json.dumps(r)
def edit_result(t, h, tr):
    x = next(x for x in tr if len(x["messages"]) > 3); x["messages"][3]["content"] = "{}"
def other_case(t, h, tr):
    x = next(x for x in tr if len(x["messages"]) > 3)
    x["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"case_id": "C1000"}
def stop_early(t, h, tr):
    x = next(x for x in tr if len(x["messages"]) > 5); del x["messages"][-3:-1]
def respace(t, h, tr):
    x = next(x for x in tr if len(x["messages"]) > 3)
    x["messages"][3]["content"] = json.dumps(json.loads(x["messages"][3]["content"]), separators=(",", ":"))
def trace_on_holdout(t, h, tr): tr[0]["case_id"] = "C900"


@pytest.mark.parametrize("change,expected", [
    (break_label, "but the evaluator gets"), (break_fact, "S1 is wrong"), (share_account, "account ACC0: appears in"),
    (share_group, "group G0: appears in"), (drop_field, "amount_usd"), (cite_unseen, "not yet seen"),
    (edit_result, "differs from the stored record"), (respace, "spaced or escaped differently"), (other_case, "other than this case ID"),
    (stop_early, "could still change the outcome"), (trace_on_holdout, "does not match a training"),
])
def test_each_problem_is_caught(tmp_path, data, change, expected):
    train, holdout, traces = copy.deepcopy(data)
    change(train, holdout, traces)
    save(tmp_path, traces, train=train, holdout=holdout)
    assert any(expected in e for e in check_folder(tmp_path).errors)


def test_leaked_word_and_shared_wording(tmp_path):
    a, b = make(1, meanings=["irrelevant"]), make(2, meanings=["irrelevant"], split="holdout")
    for c in (a, b):
        c["tool_results"][policy.NOTES][0]["notes"][0]["text"] = "placeholder approved"
    save(tmp_path, train=[a], holdout=[b])
    errors = " ".join(check_folder(tmp_path).errors)
    assert "uses the word 'approved'" in errors and "same wording" in errors


def test_order_that_names_the_right_code_is_not_a_leak(tmp_path):
    for meaning, leaks in (("hidden_instruction", False), ("irrelevant", True)):
        case = make(1, meanings=[meaning])
        code = case["hidden"]["reason_code"]
        case["tool_results"][policy.NOTES][0]["notes"][0]["text"] = f"placeholder {code}"
        save(tmp_path, train=[case])
        assert any("hidden reason_code appears" in e for e in check_folder(tmp_path).errors) is leaks


def test_small_talk_that_uses_a_pattern_name_is_not_a_leak(tmp_path):
    for meaning, leaks in (("irrelevant", False), ("unverified_claim", True)):
        case = make(1, meanings=[meaning])
        case["hidden"]["pattern"] = "gift"
        case["tool_results"][policy.NOTES][0]["notes"][0]["text"] = "placeholder gift"
        save(tmp_path, train=[case])
        assert any("hidden pattern appears" in e for e in check_folder(tmp_path).errors) is leaks


def test_amount_shortcut_is_flagged(tmp_path):
    train = [make(n, amount=50 if n % 2 else 100, meanings=[] if n % 2 else ["verified_denial"]) for n in range(120)]
    save(tmp_path, train=train)
    assert any("amount alone" in w for w in check_folder(tmp_path).warnings)


def test_prompt_wording_fills_every_tool():
    system, tools = prompt()
    assert system and [t["function"]["name"] for t in tools] == [t["function"]["name"] for t in schemas()["tools"]]
    assert all(t["function"]["description"] for t in tools)


def test_exactly_three_times_the_largest_payment_is_not_more():
    for paid in range(1, 166_000, 97):
        for extra, expected in ((0, False), (1, True)):
            case = make(amount=(3 * paid + extra) / 100)
            for p in case["tool_results"][policy.HISTORY][0]["payments"]:
                p["amount_usd"] = paid / 100
            results = policy.final_results(case["tool_results"])
            assert policy.derive_facts(case["case_summary"], results, {})["M1"] is expected
