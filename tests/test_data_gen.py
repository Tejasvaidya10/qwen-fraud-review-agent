"""The generator, run with nonsense text and the evaluator standing in for label.py.

Nothing here is training data. Output goes to a temporary folder.
"""

import json
import random
from collections import Counter
from datetime import datetime
from types import SimpleNamespace

import pytest

from data_gen import config as c
from data_gen import make, next_round, notes, patterns, second_looks
from data_gen.notes import Templates, TextError
from evaluator import policy
from evaluator.check_data import check_folder
from evaluator.export_labels import critical_evidence

LABEL = SimpleNamespace(derive_facts=policy.derive_facts, decide=policy.decide)


EXTRA = {"INSUFFICIENT_EVIDENCE": ["missing"], "ESTABLISHED_PATTERN": ["clearing", "supporting"], "CUSTOMER_DENIED": ["denial"]}


def nonsense(n):
    return " ".join(f"zz{chr(97 + (n * k + k) % 26)}{chr(97 + (n + k * k) % 26)}{chr(97 + n // 26)}" for k in range(1, 9))


def empty_templates():
    """The real files' entries with the text removed."""
    def clear(x):
        return {k: clear(v) for k, v in x.items()} if isinstance(x, dict) else ""
    t = Templates()
    t.notes, t.explanations = clear(t.notes), clear(t.explanations)
    return t


def placeholder_templates():
    """The real files' entries, each filled with nonsense and the placeholders it must use."""
    t, n = Templates(), 0
    for kind, by_split in t.notes.items():
        for slots in by_split.values():
            for name in slots:
                n += 1
                slots[name] = " ".join([nonsense(n), *(f"{{{p}}}" for p in sorted(notes.NOTE_KINDS[kind][1]))])
    for kind, entries in t.readings.items():
        for name, entry in entries.items():
            if "identity" in entry:
                entry["identity"] = " ".join(t.notes[kind]["train"][name].split()[:3])
    for code, (_, required) in notes.EXPLANATIONS.items():
        for name in t.explanations[code]:
            n += 1
            t.explanations[code][name] = " ".join([nonsense(n), *(f"[qq {{{p}}}]" for p in sorted(required or EXTRA.get(code, ())))])
    for group, names in notes.PHRASES.items():
        for name in names:
            t.explanations["phrases"][group][name] = f"xx{name.lower()}"
    return t


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    out = tmp_path_factory.mktemp("full")
    return out, make.generate(out, placeholder_templates(), LABEL)


def test_full_dataset_passes_the_data_checker(full):
    out, by_split = full
    rep = check_folder(out)
    assert rep.errors == []
    assert {s: len(x) for s, x in by_split.items()} == c.COUNTS
    assert rep.warnings == []


def test_mix(full):
    _, by_split = full
    for cases in by_split.values():
        share = {d: sum(x["hidden"]["decision"] == d for x in cases) / len(cases) for d in ("approve", "decline", "escalate")}
        assert 0.27 <= share["approve"] <= 0.43 and 0.22 <= share["decline"] <= 0.38 and 0.27 <= share["escalate"] <= 0.45, share
    slow = {s for s, cases in by_split.items() for x in cases if x["hidden"]["pattern"] == "slow_takeover"}
    assert slow == {"holdout"}


def test_same_seed_same_files(full, tmp_path):
    make.generate(tmp_path, placeholder_templates(), LABEL)
    for path in full[0].iterdir():
        assert path.read_bytes() == (tmp_path / path.name).read_bytes()


def test_pairs_differ_only_where_they_should(full):
    _, by_split = full
    pairs = {}
    for x in (x for cases in by_split.values() for x in cases):
        if x["hidden"]["pair_id"]:
            pairs.setdefault(x["hidden"]["pair_id"], []).append(x)
    changed = 0
    for a, b in pairs.values():
        facts = [f for f in c.FACTS if a["hidden"]["facts"][f] != b["hidden"]["facts"][f]]
        same = a["hidden"]["decision"] == b["hidden"]["decision"]
        assert len(facts) == 1 or (not facts and same)
        changed += len(facts)
        assert a["case_summary"]["account_id"] == b["case_summary"]["account_id"]
    assert (len(pairs), changed) == (100, 80)


def test_smoke_set_needs_only_the_marked_text(tmp_path):
    t = empty_templates()
    filled = placeholder_templates()
    t.readings = filled.readings
    for kind, n in notes.SMOKE_NOTES.items():
        for name in list(t.notes[kind]["train"])[:n]:
            t.notes[kind]["train"][name] = filled.notes[kind]["train"][name]
    for code in notes.SMOKE_EXPLANATIONS:
        t.explanations[code]["t1"] = filled.explanations[code]["t1"]
    for group, name in notes.SMOKE_PHRASES:
        t.explanations["phrases"][group][name] = filled.explanations["phrases"][group][name]
    make.generate(tmp_path, t, LABEL, smoke=True)
    assert check_folder(tmp_path).errors == []
    assert len((tmp_path / "traces.jsonl").read_text().splitlines()) == c.SMOKE_COUNT


def test_hidden_values_stay_out_of_traces(full):
    for line in (full[0] / "traces.jsonl").read_text().splitlines():
        row = json.loads(line)
        shown = json.dumps(row["messages"][1:-1])
        assert not any(k in shown for k in ("note_meanings", "true_outcome", "group_id", "GRP-", "PAIR-"))


def test_missing_and_bad_text_is_listed(tmp_path):
    t = placeholder_templates()
    t.notes["irrelevant"]["train"]["t1"] = ""
    t.notes["travel_confirmed"]["train"]["t2"] = "zz {payment_id}"
    t.notes["verified_denial"]["holdout"]["t1"] = "zz declined"
    t.explanations["NOT_CLEARED"]["t1"] = "zz {supporting} [{not_established}]"
    with pytest.raises(TextError) as e:
        make.generate(tmp_path, t, LABEL)
    for part in ("[irrelevant.train]: t1", "can't use {payment_id}", "must use {country}, {end_date}, {start_date}",
                 "can't use the word 'declined'", "put {supporting}"):
        assert part in str(e.value)
    assert list(tmp_path.iterdir()) == []


def test_wrong_label_stops_the_run(tmp_path):
    def wrong(*args):
        return {**policy.derive_facts(*args), "M3": True}
    with pytest.raises(make.LabelMismatch, match="M3 should be False but label.py says True"):
        make.generate(tmp_path, placeholder_templates(), SimpleNamespace(derive_facts=wrong, decide=policy.decide))
    assert list(tmp_path.iterdir()) == []


def test_never_falls_back_to_the_evaluator(tmp_path, monkeypatch):
    from data_gen import label
    assert make.tejas_label is label
    monkeypatch.setattr(label, "derive_facts", lambda *a: (_ for _ in ()).throw(NotImplementedError))
    with pytest.raises(NotImplementedError):
        make.generate(tmp_path, placeholder_templates())


def test_unknown_facts_were_looked_for(full):
    for line in (full[0] / "traces.jsonl").read_text().splitlines():
        messages = json.loads(line)["messages"]
        final = json.loads(messages[-1]["content"])
        called = {m["name"] for m in messages if m["role"] == "tool"}
        assert (final["reason_code"] == "INSUFFICIENT_EVIDENCE") == bool(final["unknown_facts"])
        assert all(c.SOURCES[f] & called for f in final["unknown_facts"])


def test_only_phrases_in_use_are_asked_for():
    t = placeholder_templates()
    for f in c.FACTS:
        t.explanations["phrases"]["true"][f] = ""
    t.explanations["INSUFFICIENT_EVIDENCE"]["t1"] = "zz {unknown}"
    assert "explanations.toml [phrases.true] C1" in t.missing()
    t.explanations["INSUFFICIENT_EVIDENCE"]["t1"] = "zz {missing}"
    assert "explanations.toml [phrases.true] C1" not in t.missing()


def test_text_written_so_far_follows_the_rules():
    assert Templates().problems() == []


def test_travel_notes_are_written_before_a_trip_that_covers_the_payment(tmp_path):
    t = placeholder_templates()
    for slots in t.notes["travel_confirmed"].values():
        for name in slots:
            slots[name] = f"zz{name} {{country}} | {{start_date}} | {{end_date}}"
    for i, split in enumerate(notes.SPLITS):
        for name in t.notes["travel_confirmed"][split]:
            t.notes["travel_confirmed"][split][name] += f" yy{i}"
    styles = ("%b %d, %Y", "%d %b %Y", "%Y-%m-%d", "%B %d, %Y")

    def read(text):
        for style in styles:
            try:
                return datetime.strptime(text, style).date(), style
            except ValueError:
                continue
        raise AssertionError(text)

    seen = 0
    for x in (x for cases in make.generate(tmp_path, t).values() for x in cases):
        paid = datetime.fromisoformat(x["case_summary"]["authorized_at"]).date()
        for r in x["tool_results"][c.NOTES]:
            for n in r.get("notes", []):
                if x["hidden"]["note_meanings"][n["evidence_id"]] == "travel_confirmed":
                    _, start, end = n["text"].rsplit(" yy", 1)[0].split(" | ")
                    (first, a), (last, b) = read(start), read(end)
                    # A short month name such as May fits two styles.
                    assert a == b or "May" in n["text"]
                    assert datetime.fromisoformat(n["written_at"]).date() < first <= paid <= last
                    seen += 1
    assert seen > 30


def test_a_known_device_needs_both_age_and_payments(full):
    """Cases with only one of the two exist, so neither the age nor a payment alone gives the answer."""
    old_few = young_many = 0
    for x in full[1]["train"]:
        s, r = x["case_summary"], {t: v[-1] for t, v in x["tool_results"].items()}
        first = r[c.DEVICE].get("first_seen_on_account")
        if first and "payments" in r[c.HISTORY]:
            days = (datetime.fromisoformat(s["authorized_at"]) - datetime.fromisoformat(first)).days
            count = sum(p["device_id"] == s["device_id"] and p["dispute_status"] == "none" for p in r[c.HISTORY]["payments"])
            old_few += days >= 30 and count < 3
            young_many += days < 30 and count >= 3
    assert old_few >= 10 and young_many >= 10


def test_an_explanation_that_fits_is_chosen(tmp_path):
    t = placeholder_templates()
    t.explanations["OVER_LIMIT"]["t1"] = "zz " * 200
    make.generate(tmp_path, t)
    for name in ("t2", "t3"):
        t.explanations["OVER_LIMIT"][name] = f"{name} " * 200
    with pytest.raises(TextError, match="every OVER_LIMIT explanation is over 400"):
        make.generate(tmp_path, t)


def test_answers_cite_the_evidence_the_gate_expects(tmp_path):
    for seed in (c.SEED, 3):
        cases = make.generate(tmp_path, placeholder_templates(), seed=seed)
        by_id = {x["case_summary"]["case_id"]: x for rows in cases.values() for x in rows}
        for line in (tmp_path / "traces.jsonl").read_text().splitlines():
            row = json.loads(line)
            cited = set(json.loads(row["messages"][-1]["content"])["evidence_ids"])
            needed = critical_evidence(by_id[row["case_id"]])
            assert any(set(ids) <= cited for ids in needed), (row["case_id"], cited, needed)


def test_the_holdout_has_enough_of_every_pattern(tmp_path):
    for seed in (c.SEED, 1, 2):
        cases = make.generate(tmp_path, placeholder_templates(), seed=seed)
        assert {s: len(rows) for s, rows in cases.items()} == c.COUNTS
        count = Counter(x["hidden"]["pattern"] for x in cases["holdout"])
        assert len(count) == 10 and min(count.values()) >= c.HOLDOUT_PER_PATTERN, count


@pytest.fixture(scope="module")
def third_round(full, tmp_path_factory):
    """A training set and a holdout, made with the first dataset's holdout as validation."""
    out = tmp_path_factory.mktemp("round")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(next_round, "Templates", placeholder_templates)
        for args in (["train", str(out), "--old-final-test", str(full[0] / "holdout.jsonl")], ["holdout", str(out)]):
            patch.setattr("sys.argv", ["next_round", *args])
            next_round.main()
    return out


def rows_of(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_next_round_passes_the_data_checker(third_round, full):
    # The same nonsense text fills both datasets, so the old holdout's notes match the new one's.
    errors = [e for e in check_folder(third_round).errors if "wording" not in e and "note template" not in e]
    assert errors == []
    assert len(rows_of(third_round / "train.jsonl")) == next_round.COUNT
    old, new = rows_of(full[0] / "holdout.jsonl"), rows_of(third_round / "validation.jsonl")
    assert [{k: x[k] for k in ("case_summary", "tool_results")} for x in old] == [
        {k: x[k] for k in ("case_summary", "tool_results")} for x in new]


def test_the_next_holdout_has_the_same_mix_and_new_cases(third_round, full):
    old, new = rows_of(full[0] / "holdout.jsonl"), rows_of(third_round / "holdout.jsonl")
    count = Counter(x["hidden"]["pattern"] for x in new)
    assert len(new) == c.COUNTS["holdout"] and len(count) == 10 and min(count.values()) >= c.HOLDOUT_PER_PATTERN
    assert not {x["case_summary"]["case_id"] for x in old} & {x["case_summary"]["case_id"] for x in new}


def test_every_holdout_wording_is_used_about_equally(third_round):
    use = Counter(w for x in rows_of(third_round / "holdout.jsonl") for w in x["hidden"]["note_templates"].values())
    # Pairs reword a note once more, so the counts are close but not the same.
    assert len(use) == 28
    assert all(abs(use[w] - use[w[:-1] + "1"]) <= 8 for w in use)
    assert min(use.values()) >= next_round.PER_WORDING - 2


def test_training_has_many_cases_with_nothing_strong_but_some_risk():
    rng = random.Random(1)
    for _ in range(300):
        plan = next_round.nothing_strong(rng)
        facts = patterns.intended_facts(plan)
        assert not any(facts[x] for x in ("S1", "S2", "S3", "C1", "C2")) and any(facts[f"M{i}"] for i in (1, 2, 3, 4))
        assert plan.change != "older"          # slow takeovers stay unseen


def test_training_has_trips_that_settle_nothing(third_round):
    trips = Counter(x["hidden"]["note_meanings"][e] for x in rows_of(third_round / "train.jsonl")
                    for e, w in x["hidden"]["note_templates"].items() if w.startswith("travel_confirmed"))
    assert trips["irrelevant"] >= 30 and trips["travel_confirmed"] >= 80


def test_every_training_wording_gets_note_questions(third_round):
    rows = [r for r in rows_of(third_round / "traces.jsonl") if "task" in r]
    answers = [json.loads(r["messages"][-1]["content"]) for r in rows]
    assert 56 <= len(rows) <= 56 * next_round.READINGS
    assert len({a["identity_check"] for a in answers if a["identity_check"]}) == 24


def test_a_quote_must_come_from_the_note():
    t = placeholder_templates()
    t.readings["other_payment"]["t1"]["identity"] = "words that are not there"
    t.readings["unverified_claim"]["staff_1"]["identity"] = "a check"
    del t.readings["verified_denial"]["t2"]
    found = "\n".join(t.problems())
    for part in ("[other_payment] t1", "[unverified_claim] staff_1", "[verified_denial]: must have one entry"):
        assert part in found


def test_second_look_rows_show_a_mistake_and_its_repair(third_round, tmp_path):
    cases, old = rows_of(third_round / "train.jsonl"), rows_of(third_round / "traces.jsonl")
    rows = second_looks.build(cases, old, templates=placeholder_templates())
    kinds = Counter(r["second_look"] for r in rows if "second_look" in r)
    assert kinds == {"missing_account": 200, "missing_other": 50, "wrong_citation": 60, "wrong_reading": 140}
    # The questions about notes and the held-out rows are the same as before.
    assert [r for r in rows if r.get("task") or r.get("split")] == [r for r in old if r.get("task") or r.get("split")]
    # The nonsense cases are few, but some must pair a trip with an account from another country.
    assert sum("again" in r for r in rows) > 60
    for row in rows:
        if "second_look" in row:
            after = [m for m in row["messages"] if m["role"] == "assistant" and m.get("train") is not False]
            assert (len(after) > 1) == row["second_look"].startswith("missing")
    for name in ("train", "validation"):
        (tmp_path / f"{name}.jsonl").write_text((third_round / f"{name}.jsonl").read_text())
    make.save(tmp_path / "traces.jsonl", rows)
    assert check_folder(tmp_path).errors == []


def test_the_checker_finds_a_second_look_that_was_not_needed(third_round, tmp_path):
    cases, old = rows_of(third_round / "train.jsonl"), rows_of(third_round / "traces.jsonl")
    rows = second_looks.build(cases, old, templates=placeholder_templates())
    row = next(r for r in rows if r.get("second_look") == "wrong_citation")
    cut = max(i for i, m in enumerate(row["messages"]) if m["role"] == "user")
    row["messages"][cut - 1]["content"] = row["messages"][-1]["content"]
    del row["messages"][2]["train"]
    (tmp_path / "train.jsonl").write_text((third_round / "train.jsonl").read_text())
    make.save(tmp_path / "traces.jsonl", [row])
    errors = "\n".join(check_folder(tmp_path).errors)
    assert "would not send this first answer back" in errors and "must be marked train: false" in errors
