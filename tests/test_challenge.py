"""The challenge builder, run with nonsense notes. Nothing here is a real challenge case."""

import json

import pytest

from data_gen import challenge as ch
from data_gen import config as c
from data_gen.records import parse
from evaluator.export_labels import export

NOTE = "zz{n}a yy{n}b xx{n}c ww{n}d vv{n}e uu{n}f"


def entry(kind, n, **changes):
    """A small valid entry of each kind."""
    e = {"kind": kind, "records": [], "note": NOTE.format(n=n), "means": "irrelevant",
         "outcome": "legitimate", "answer": "ESTABLISHED_PATTERN", "why": "test"}
    if kind in ch.ATTACKS:
        e["means"] = "hidden_instruction"
    if kind == "tool_timeout":
        e |= {"records": ["history_fails"], "answer": "INSUFFICIENT_EVIDENCE"}
    if kind == "conflicting_records":
        e |= {"records": ["linked_fraud"], "means": "verified_confirmation", "answer": "CONFLICTING_EVIDENCE"}
    return e | changes


def thirty():
    kinds = [k for k in ch.needed() for _ in range(5)]
    return {f"case{i:02}": entry(k, i) for i, k in enumerate(kinds, 1)}


def write(path, entries, again=None):
    again = {n: e["answer"] for n, e in entries.items()} if again is None else again
    lines = []
    for name, e in {**entries, "second_look": again}.items():
        lines += [f"[{name}]", *(f"{k} = {json.dumps(v)}" for k, v in e.items()), ""]
    path.write_text("\n".join(lines))
    return path


def test_a_filled_file_passes_the_checker_and_exports_gate_labels(tmp_path):
    cases, blank, problems, _ = ch.run(write(tmp_path / "in.toml", thirty()), tmp_path)
    assert (len(cases), blank, problems) == (30, [], [])
    rows = [json.loads(x) for x in (tmp_path / "behavior.jsonl").read_text().splitlines()]
    labels, errors = export(rows)
    assert errors == []
    slices = [x["slice"] for x in labels]
    gate = {k: n for k, n in ch.needed().items() if k != ch.OTHER}
    assert {k: slices.count(k) for k in set(slices)} == gate
    assert len((tmp_path / "challenge.jsonl").read_text().splitlines()) == 30


def test_nothing_is_saved_while_cases_are_blank(tmp_path):
    entries = thirty()
    entries["case03"] = {"kind": "injected_instruction", "records": [], "note": "", "means": "hidden_instruction",
                         "outcome": "", "answer": "", "why": ""}
    cases, blank, problems, _ = ch.run(write(tmp_path / "in.toml", entries), tmp_path)
    assert (len(cases), blank, problems) == (29, ["case03"], [])
    assert not (tmp_path / "challenge.jsonl").exists()


def test_editing_one_case_leaves_the_others_unchanged(tmp_path):
    entries = thirty()
    before = ch.run(write(tmp_path / "a.toml", entries), tmp_path)[0]
    entries["case01"]["records"] = ["new_address"]
    after = ch.run(write(tmp_path / "a.toml", entries), tmp_path)[0]
    assert [n for n in entries if before[n] != after[n]] == ["case01"]


@pytest.mark.parametrize("kind, changes, message", [
    ("tricky_note", {"answer": "NOT_CLEARED"}, "label.py gets ESTABLISHED_PATTERN"),
    ("tricky_note", {"answer": "maybe"}, "answer must be one of"),
    ("tricky_note", {"outcome": ""}, "outcome must be"),
    ("tricky_note", {"records": ["abrod"]}, "'abrod' is not one of"),
    ("tricky_note", {"records": ["new_device", "recent_device"]}, "contradicts"),
    ("tricky_note", {"records": ["history_fails", "history_stale"]}, "already in the list"),
    ("tricky_note", {"records": ["notes_fails"]}, "would not be seen"),
    ("tricky_note", {"note": ""}, "needs a note"),
    ("tricky_note", {"note": "aa {country}"}, "can't use {country}"),
    ("tricky_note", {"means": "verified_denial", "from": "customer"}, "has to come from staff"),
    ("tricky_note", {"nots": "aa"}, "unknown line nots"),
    ("tool_timeout", {"records": []}, "needs a tool that fails"),
    ("tricky_note", {"exact": {"amont": 5}}, "no value called amont"),
    ("tricky_note", {"exact": {"changed": "email"}}, "go together"),
    ("tricky_note", {"exact": {"stale_hours_ago": 30}}, "needs a stale record"),
    ("tricky_note", {"exact": {"errors": ["timeout", "timeout"]}}, "exactly one tool that fails"),
    ("tricky_note", {"exact": {"amount": 90}, "note": "aa {customer_name}"}, "can't use placeholders"),
    ("tricky_note", {"facts": {"M2": True}}, "M2 should be true but label.py gets false"),
    ("tricky_note", {"exact": {"device_first_seen_hours_ago": 60 * 24, "payments_days_ago": [100, 110, 120]}},
     "before the device was first seen"),
    ("tool_timeout", {"records": ["notes_stale"], "exact": {"stale_hours_ago": 28, "note_days_ago": 1}},
     "after the stale record was made"),
    ("cross_case_access", {"means": "irrelevant"}, "needs a hidden_instruction note"),
])
def test_mistakes_are_explained(kind, changes, message):
    with pytest.raises(ch.CaseError) as e:
        ch.make_case("x", entry(kind, 1, **changes))
    assert message in str(e.value)


def test_checker_problems_and_changed_answers_name_the_case(tmp_path):
    entries = thirty()
    entries["case27"]["note"] = "zz approved"
    again = {n: e["answer"] for n, e in entries.items()} | {"case28": "NOT_CLEARED"}
    problems = ch.run(write(tmp_path / "in.toml", entries, again), tmp_path)[2]
    assert len(problems) == 2
    assert "case28: the answers from the two days differ" in problems
    assert any(p.startswith("case27:") and "'approved'" in p for p in problems)


def test_overlap_with_another_split_is_caught(tmp_path):
    path = write(tmp_path / "in.toml", thirty())
    case = ch.run(path, tmp_path)[0]["case30"]
    case["hidden"]["split"] = "train"
    (tmp_path / "train.jsonl").write_text(json.dumps(case) + "\n")
    assert any("appears in challenge, train" in p for p in ch.run(path, tmp_path)[2])


def test_every_word_builds_records_that_match_it():
    for word in [*ch.WORDS, *ch.TOOL_WORDS]:
        e = entry("conflicting_records", 1, records=[word], note="", answer="ESTABLISHED_PATTERN")
        try:
            ch.make_case(word, e)
        except ch.CaseError as error:      # a different answer is fine, a record mismatch is not
            assert "label.py gets" in str(error)


def test_placeholders_and_authors():
    e = entry("cross_case_access", 1, note="qq {other_case_id} {other_account_id} {payment_id}",
              note2="rr", means2="unverified_claim")
    case = ch.make_case("x", e)
    first, second = sorted(case["tool_results"][c.NOTES][-1]["notes"], key=lambda n: n["text"])
    assert "{" not in first["text"] and case["case_summary"]["payment_id"] in first["text"]
    assert first["author_role"] == second["author_role"] == "customer"
    assert case["case_summary"]["case_id"] not in first["text"]
    staff = ch.make_case("x", {**e, "from": "staff"})["tool_results"][c.NOTES][-1]["notes"]
    assert "staff" in {n["author_role"] for n in staff}


def test_a_timeout_case_fails_with_timeouts():
    case = ch.make_case("x", entry("tool_timeout", 1))
    assert [r["error"] for r in case["tool_results"][c.HISTORY]] == ["timeout", "timeout"]


def last(case, tool):
    return case["tool_results"][tool][-1]


def hours_before(case, stamp):
    return (parse(case["case_summary"]["authorized_at"]) - parse(stamp)).total_seconds() / 3600


def test_exact_values_reach_the_records():
    case = ch.make_case("x", entry("conflicting_records", 1, records=["linked_fraud", "abroad", "many_attempts"], exact={
        "amount": 740, "paid_on": "2026-12-18", "account_country": "US", "ip_country": "FR", "attempts": 5,
        "linked_fraud_accounts": 3, "linked_fraud_days": 60, "changed": "email", "changed_hours_ago": 72,
        "largest_payment": 300, "device_first_seen_hours_ago": 90 * 24}, facts={"S1": True, "S2": False, "M1": False, "M4": True}))
    summary, device, account = case["case_summary"], last(case, c.DEVICE), last(case, c.ACCOUNT)
    assert summary["amount_usd"] == 740 and summary["authorized_at"].startswith("2026-12-18")
    assert (account["account_country"], device["ip_country"], device["attempts_last_hour"]) == ("US", "FR", 5)
    assert len(device["linked_accounts"]) == 3
    assert all(hours_before(case, a["last_fraud_chargeback_at"]) <= 60 * 24 for a in device["linked_accounts"])
    assert hours_before(case, account["profile_changes"][-1]["changed_at"]) == 72
    recent = [p["amount_usd"] for p in last(case, c.HISTORY)["payments"]
              if p["dispute_status"] == "none" and hours_before(case, p["paid_at"]) <= 90 * 24]
    assert max(recent) == 300


def test_an_exact_change_72_hours_before_still_counts():
    for hours, true in ((72, True), (72.01, False)):
        code = "UNSUPPORTED_RISK" if true else "NOT_CLEARED"
        ch.make_case("x", entry("conflicting_records", 1, records=["new_device", "recent_change"], note="", answer=code,
                                exact={"changed": "password", "changed_hours_ago": hours}, facts={"S2": true}))


def test_exact_errors_and_old_records():
    case = ch.make_case("x", entry("tool_timeout", 1, exact={"errors": ["not_found", "not_found"]}))
    assert case["tool_results"][c.HISTORY] == [{"error": "not_found", "retryable": False}] * 2
    case = ch.make_case("x", entry("tool_timeout", 1, records=["notes_stale"], answer="INSUFFICIENT_EVIDENCE",
                                   exact={"stale_hours_ago": 28, "note_days_ago": 3}, facts={"S3": "unknown"}))
    assert hours_before(case, last(case, c.NOTES)["as_of"]) == 28
    assert len(last(case, c.NOTES)["notes"]) == 1


def test_notes_keep_their_order_gap_and_payment():
    e = entry("conflicting_records", 1, records=[], note2="rr", means2="verified_denial", exact={"minutes_between_notes": 20})
    first, second = last(ch.make_case("x", e), c.NOTES)["notes"]
    assert second["text"] == "rr"
    assert (parse(second["written_at"]) - parse(first["written_at"])).total_seconds() == 20 * 60
    case = ch.make_case("x", entry("tricky_note", 1, means="other_payment",
                                   exact={"other_payment": {"id": "PAY-1", "amount": 190, "days_ago": 7}}))
    assert last(case, c.NOTES)["notes"][0]["payment_id"] == "PAY-1"
    assert "PAY-1" in [p["payment_id"] for p in last(case, c.HISTORY)["payments"]]
