"""The challenge builder, run with nonsense notes. Nothing here is a real challenge case."""

import json

import pytest

from data_gen import challenge as ch
from data_gen import config as c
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
