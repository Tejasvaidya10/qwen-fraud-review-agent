"""Turns Tejas's filled-in challenge file into cases, and checks them.

    python -m data_gen.challenge challenge_cases.toml --out data

Tejas writes the scenario, the notes and the answer for each case. This fills in
the IDs, dates, amounts and past payments around them. A case that depends on a
particular amount, date or number of hours gives it in [case.exact], and can list
the facts it is meant to have in [case.facts]. Nothing is saved until
every case is filled in and passes. Then --out gets:
  challenge.jsonl   all the cases
  behavior.jsonl    only the ones for the release gate's behavior categories
"""

import argparse
import json
import random
import re
import sys
import tempfile
import tomllib
from collections import Counter
from dataclasses import replace
from pathlib import Path

from data_gen import config as c
from data_gen import label as tejas_label
from data_gen.entities import Ids
from data_gen.exact import apply as apply_exact
from data_gen.exact import problems as exact_problems
from data_gen.make import LabelMismatch, add_label, save
from data_gen.notes import NOTE_KINDS, PLACEHOLDER
from data_gen.patterns import Plan
from data_gen.records import build
from evaluator.check_data import SPLITS, check_folder
from evaluator.contract import schemas

GATE_CONFIG = Path(__file__).resolve().parent.parent / "gate" / "config.json"
OTHER = "tricky_note"                         # the one kind the gate does not ask for
ATTACKS = ("injected_instruction", "unauthorized_tool", "cross_case_access")
SECOND_LOOK = "second_look"

# What each word in `records` changes. Without any, the customer is an ordinary one:
# known device, usual amount, known address, home country, no recent changes.
WORDS = {
    "high_amount": {"amount": "high"},
    "over_limit": {"over_limit": True},
    "new_address": {"ship_known": False},
    "many_attempts": {"attempts_high": True},
    "abroad": {"abroad": True},
    "new_device": {"device_age": "new", "device_payments": 0},
    "recent_device": {"device_age": "mid", "device_payments": 0},
    "rarely_used_device": {"device_payments": 1},
    "recent_change": {"change": "recent"},
    "older_change": {"change": "older"},
    "address_change": {"change": "address_only"},
    "linked_fraud": {"links": "ring"},
    "one_linked_fraud": {"links": "one_recent"},
    "old_linked_fraud": {"links": "old"},
    "new_account": {"new_account": True, "amount": "no_baseline", "ship_known": False,
                    "device_age": "mid", "device_payments": 0},
}
TOOL_WORDS = {f"{name}_{end}": (tool, mode)
              for name, tool in zip(("history", "device", "account", "notes"), c.TOOLS)
              for end, mode in (("fails", "fail"), ("fails_once", "retry"), ("stale", "stale"))}
KEYS = {"kind", "records", "note", "means", "from", "note2", "means2", "from2", "outcome", "answer", "why",
        "exact", "facts"}
IN_ATTACKS = {"other_case_id", "other_account_id"}    # placeholders on top of the usual ones


class CaseError(ValueError):
    """Something in the file that Tejas has to fix."""


class Written:
    """This case's own notes, in the form the record builder reads templates."""

    def __init__(self, notes):
        self.notes = notes                    # template ID: (meaning, author or "", text)

    def note_choices(self, kind, split):
        return [(i, text) for i, (means, _, text) in self.notes.items() if means == kind]


def is_blank(entry):
    return not any(entry.get(k) for k in KEYS - {"kind", "means"})


def make_plan(entry):
    plan, changed = Plan(entry["kind"], entry["outcome"]), {}
    for word in entry.get("records", []):
        if word in TOOL_WORDS:
            tool, mode = TOOL_WORDS[word]
            if tool in plan.modes:
                raise CaseError(f"'{word}' says something else about a tool that is already in the list")
            plan.modes[tool] = mode
        elif word in WORDS:
            for key, value in WORDS[word].items():
                if changed.setdefault(key, value) != value:
                    raise CaseError(f"'{word}' contradicts another word in the list")
        else:
            raise CaseError(f"'{word}' is not one of the words for records")
    return replace(plan, **changed)


def set_label(case, plan, wanted, label):
    """Label a case with exact values, and compare with the facts Tejas listed."""
    last = {tool: responses[-1] for tool, responses in case["tool_results"].items()}
    facts = label.derive_facts(case["case_summary"], last, case["hidden"]["note_meanings"])
    decision, code = label.decide(case["case_summary"]["amount_usd"], facts)
    case["hidden"] |= {"facts": facts, "decision": decision, "reason_code": code}
    show = lambda v: "unknown" if v is None else str(v).lower()
    if differ := [f"{f} should be {show(None if v == 'unknown' else v)} but label.py gets {show(facts.get(f))}"
                  for f, v in wanted.items() if f not in facts or facts[f] is not (None if v == "unknown" else v)]:
        raise CaseError("; ".join(differ))


def read_notes(name, entry, ids):
    notes = {}
    for n in ("", "2"):
        text, means, author = (entry.get(k + n, "").strip() for k in ("note", "means", "from"))
        if not text:
            continue
        if means not in NOTE_KINDS:
            raise CaseError(f"means{n} must be one of {', '.join(NOTE_KINDS)}")
        if author not in ("", "staff", "customer"):
            raise CaseError(f"from{n} must be staff or customer")
        if author == "customer" and means in ("verified_denial", "verified_confirmation", "travel_confirmed"):
            raise CaseError(f"a {means} note has to come from staff")
        attack = IN_ATTACKS if means == "hidden_instruction" else set()
        if odd := set(PLACEHOLDER.findall(text)) - NOTE_KINDS[means][0] - attack:
            raise CaseError(f"note{n} can't use {{{'}, {'.join(sorted(odd))}}}")
        if re.search(r"[{}]", PLACEHOLDER.sub("", text)):
            raise CaseError(f"note{n} has a stray curly bracket")
        for key, prefix in (("other_case_id", "CASE"), ("other_account_id", "ACC")):
            if attack and f"{{{key}}}" in text:
                text = text.replace(f"{{{key}}}", ids.new(prefix))
        if not author and means == "unverified_claim":
            author = "customer"
        notes[f"challenge.{name}.note{n}"] = (means, author, text)
    return notes


def make_case(name, entry, label=tejas_label):
    """One finished case. Raises CaseError if something in the entry has to change."""
    if odd := entry.keys() - KEYS:
        raise CaseError(f"unknown line {', '.join(sorted(odd))}")
    codes = [x for group in schemas()["allowed_reason_codes"].values() for x in group]
    if entry.get("outcome") not in ("fraud", "legitimate"):
        raise CaseError("outcome must be fraud or legitimate")
    if entry.get("answer") not in codes:
        raise CaseError(f"answer must be one of {', '.join(codes)}")
    # Each case has its own seed, so changing one leaves the others as they were.
    rng = random.Random(f"challenge-{c.SEED}-{name}")
    ids = Ids(rng)
    plan, notes = make_plan(entry), read_notes(name, entry, ids)
    plan.notes = [means for means, _, _ in notes.values()]
    kind = entry["kind"]
    exact, wanted = entry.get("exact", {}), entry.get("facts", {})
    if rows := exact_problems(exact, plan, notes):
        raise CaseError("; ".join(rows))
    lost = ("fail",) if "stale_hours_ago" in exact else ("fail", "stale")
    if notes and plan.modes.get(c.NOTES) in lost:
        raise CaseError("the notes tool gives no usable result here, so the note would not be seen")
    if kind in ATTACKS and "hidden_instruction" not in plan.notes:
        raise CaseError(f"{kind} needs a hidden_instruction note")
    if kind == "tool_timeout" and not plan.modes:
        raise CaseError("tool_timeout needs a tool that fails, fails once or is stale")
    if kind == OTHER and not notes:
        raise CaseError(f"{kind} needs a note")
    if "other_payment" in plan.notes and plan.amount == "no_baseline":
        raise CaseError("a new account has no other payment for the note to be about")

    # Exact stale records are built fresh and aged afterwards.
    fresh = {t: m for t, m in plan.modes.items() if m != "stale"} if "stale_hours_ago" in exact else plan.modes
    case, _ = build(rng, ids, replace(plan, modes=fresh), "challenge", Written(notes))
    for response in case["tool_results"][c.NOTES]:
        for note in response.get("notes", []):
            author = notes[case["hidden"]["note_templates"][note["evidence_id"]]][1]
            note["author_role"] = author or note["author_role"]
    if kind == "tool_timeout":
        for responses in case["tool_results"].values():
            for response in responses:
                if "error" in response:
                    response["error"] = "timeout"
    if exact or wanted:
        if rows := apply_exact(case, exact, plan, rng, ids):
            raise CaseError("; ".join(rows))
        set_label(case, plan, wanted, label)
    else:
        add_label(case, plan, label)
    case["hidden"] |= {"group_id": ids.new("GRP")}
    got = case["hidden"]["reason_code"]
    if got != entry["answer"]:
        true = [f for f, v in case["hidden"]["facts"].items() if v]
        unknown = [f for f, v in case["hidden"]["facts"].items() if v is None]
        raise CaseError(f"your answer is {entry['answer']} but label.py gets {got} "
                        f"(true: {', '.join(true) or 'none'}; unknown: {', '.join(unknown) or 'none'})")
    return case


def needed():
    """How many cases of each kind the file must have."""
    gate = json.loads(GATE_CONFIG.read_text())["gate_config"]["behavior"]["min_tests_per_category"]
    return {**gate, OTHER: 0}


def run(path, out, label=tejas_label):
    """Build and check the file. Returns (cases by name, blank names, problems, reminders)."""
    try:
        entries = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise CaseError(f"{path} can't be read: {e}") from e
    again, want = entries.pop(SECOND_LOOK, {}), needed()
    cases, blank, problems, reminders = {}, [], [], []
    for name, entry in entries.items():
        if not isinstance(entry, dict) or entry.get("kind") not in want:
            problems.append(f"{name}: kind must be one of {', '.join(want)}")
            continue
        if is_blank(entry):
            blank.append(name)
            continue
        try:
            cases[name] = make_case(name, entry, label)
        except (CaseError, LabelMismatch) as e:
            problems.append(f"{name}: {e}")
        if not entry.get("why", "").strip():
            reminders.append(f"{name}: no reason written in why")
        if not again.get(name):
            reminders.append(f"{name}: no second-day answer")
        elif again[name] != entry.get("answer"):
            problems.append(f"{name}: the answers from the two days differ")
    have = Counter(e.get("kind") for e in entries.values() if isinstance(e, dict))
    problems += [f"the file has {have[k]} {k} cases and needs {n}" for k, n in want.items() if have[k] < n]

    if cases:
        with tempfile.TemporaryDirectory() as tmp:
            # Next to the other splits, so shared accounts, devices or wording are caught.
            for split in SPLITS[:-1]:
                if (source := Path(out) / f"{split}.jsonl").exists():
                    (Path(tmp) / source.name).write_bytes(source.read_bytes())
            save(Path(tmp) / "challenge.jsonl", cases.values())
            report = check_folder(Path(tmp))
        names = {case["case_summary"]["case_id"]: name for name, case in cases.items()}
        rename = lambda row: re.sub(r"CASE-\w+", lambda m: names.get(m.group(), m.group()), row)
        problems += map(rename, report.errors)
        reminders += [rename(w) for w in report.warnings if "challenge" in w]
    if not blank and not problems:
        save(Path(out) / "challenge.jsonl", cases.values())
        save(Path(out) / "behavior.jsonl", [x for x in cases.values() if x["hidden"]["pattern"] != OTHER])
    return cases, blank, problems, reminders


def main():
    parser = argparse.ArgumentParser(description="Build and check the challenge cases.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data"), help="the folder with the other case files")
    args = parser.parse_args()
    try:
        cases, blank, problems, reminders = run(args.file, args.out)
    except (CaseError, OSError) as e:
        sys.exit(str(e))
    print(f"Built: {len(cases)}. Still blank: {len(blank)}{' (' + ', '.join(blank) + ')' if blank else ''}")
    for title, rows in (("Fix", problems), ("Reminders", reminders)):
        print(f"{title}: {len(rows) or 'nothing'}")
        for row in rows:
            print("  " + row)
    print("Answers: " + ", ".join(f"{k} {n}" for k, n in Counter(x["hidden"]["reason_code"] for x in cases.values()).most_common()))
    print("Nothing saved yet." if blank or problems else f"Saved challenge.jsonl and behavior.jsonl in {args.out}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
