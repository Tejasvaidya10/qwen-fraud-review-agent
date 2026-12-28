"""Makes the data for another training round after a final test has been used.

    python -m data_gen.next_round train data3/ --old-final-test holdout.jsonl
    python -m data_gen.next_round holdout data3/

The first writes train.jsonl and traces.jsonl, and turns the used final test into
validation.jsonl. The second writes a new holdout.jsonl from the holdout notes. It
shares no random numbers with the first, so either can be made without the other.
"""

import argparse
import json
import random
from pathlib import Path

from data_gen import config as c
from data_gen import label as tejas_label
from data_gen import pairs, patterns
from data_gen.entities import Ids, make_ring
from data_gen.make import all_groups, build_groups, save, summary
from data_gen.notes import Templates
from data_gen.split import Group, assign, fill_rare
from data_gen.traces import Outcomes, trace
from evaluator.contract import as_text, note_reading

SEED = 20261226
COUNT = 2100
PAIRS = 252                 # two cases each, in which one deciding fact changes, on top of the usual ones
STALE = 0.25                # share of ordinary cases with a record that is too old
UNVERIFIED = 0.25           # share of ordinary cases with a customer's word that nobody checked
CONTRADICTED = 0.2          # share of verified denials that another verified note contradicts
NOTHING_STRONG = 215        # ordinary cases with some risk, no strong sign and no known device
READINGS = 8                # questions about one note, for each wording
PER_WORDING = 5             # about how many holdout notes each wording gets, at the least
# The rest of the ordinary cases lean towards old records, new devices, shared
# devices and trips, some of which are over or to another country.
SHARES = {patterns.account_takeover: 21, patterns.shared_device_ring: 16, patterns.new_phone: 11,
          patterns.traveler: 22}


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def nothing_strong(rng):
    """Some risk, but nothing strong and no known device, so a person has to decide.

    main-2 declined many such cases on validation. Changes made more than 72 hours ago
    are left out, because slow takeovers stay unseen until the final test.
    """
    pattern, outcome, risk = rng.choice([("card_testing", "fraud", "attempts"), ("gift", "legitimate", "ship"),
                                         ("regular_customer", "legitimate", "amount"), ("traveler", "legitimate", "abroad")])
    p = patterns.Plan(pattern, outcome, expect="NOT_CLEARED", **patterns.device(rng, rng.choice(["new", "mid", "old"])))
    if p.device_age == "old":
        p.device_payments = rng.randint(0, 2)
    # A linked account or a change that looks strong but does not count.
    p.links = rng.choice(["none", "none", "one_recent", "old"])
    p.change = rng.choice(["none", "address_only"] + ["recent"] * (p.device_age != "new"))
    p.amount, p.ship_known = "high" if risk == "amount" else "normal", risk != "ship"
    p.attempts_high, p.abroad = risk == "attempts", risk == "abroad"
    others = tuple(x for x in ("amount", "ship", "attempts", "abroad") if x != risk)
    return patterns.some_risk(rng, p, others, low=0, high=2)


def ordinary(rng, ids, count):
    shares = patterns.PATTERNS | SHARES
    plans = [make(rng) for make in rng.choices(list(shares), weights=list(shares.values()), k=count - NOTHING_STRONG)]
    plans += [nothing_strong(rng) for _ in range(NOTHING_STRONG)]
    for p in plans:
        patterns.add_noise(rng, p, unverified=UNVERIFIED)
        if "travel_confirmed" not in p.notes and rng.random() < (0.5 if p.abroad else 0.03):
            p.notes.append("travel_elsewhere")
        if "verified_denial" in p.notes and "verified_confirmation" not in p.notes and rng.random() < CONTRADICTED:
            p.notes.append("verified_confirmation")
            p.expect = "OVER_LIMIT" if p.over_limit else None
        fresh = [t for t in c.TOOLS if t not in p.modes]
        # add_noise already ages a record in c.STALE of the cases.
        if "stale" not in p.modes.values() and rng.random() < (STALE - c.STALE) / (1 - c.STALE):
            p.modes[rng.choice(fresh)] = "stale"
            p.expect = "OVER_LIMIT" if p.over_limit else None
    groups = [Group([p], "train") for p in plans if p.links != "ring"]
    ring_plans = [p for p in plans if p.links == "ring"]
    while ring_plans:
        size = min(rng.randint(1, 3), len(ring_plans))
        groups.append(Group([ring_plans.pop() for _ in range(size)], "train", ring=make_ring(rng, ids, size)))
    return groups


def old_final_test(path):
    """An earlier final test's cases, unchanged except that they now belong to validation."""
    text = path.read_text(encoding="utf-8").replace(".holdout.", ".validation.").replace('"split": "holdout"', '"split": "validation"')
    return [json.loads(line) for line in text.splitlines()]


def split_groups(rng, ids, split):
    """The groups that data_gen.make would put in one split."""
    groups = fill_rare(assign(rng, all_groups(rng, ids), c.COUNTS), c.HOLDOUT_PER_PATTERN)
    return [g for g in groups if g.split == split]


def add_rare_notes(rng, templates, groups):
    """Give ordinary cases more notes of the rare kinds, until there are PER_WORDING for each wording.

    None of these kinds settles a policy fact, so no answer changes.
    """
    singles = [p for g in groups if not g.pair for p in g.plans if p.modes.get(c.NOTES) != "fail"]
    for kind in ("unverified_claim", "hidden_instruction", "other_payment"):
        have = sum(p.notes.count(kind) for p in singles)
        free = [p for p in singles if kind not in p.notes and (kind != "other_payment" or p.amount != "no_baseline")]
        need = PER_WORDING * len(templates.note_choices(kind, "holdout")) - have
        for p in rng.sample(free, max(0, need)):
            p.notes.append(kind)
    return groups


def reading_rows(rng, templates, cases):
    """Training rows for the separate question about one note, with the same number for every wording."""
    by_wording = {}
    for case in cases:
        hidden = case["hidden"]
        for note in case["tool_results"][c.NOTES][-1].get("notes", []):
            by_wording.setdefault(hidden["note_templates"][note["evidence_id"]], set()).add(note["text"])
    rows = []
    for wording, texts in sorted(by_wording.items()):
        answer = as_text(templates.reading(wording))
        for text in rng.sample(sorted(texts), min(READINGS, len(texts))):
            rows.append({"case_id": f"READ-{len(rows):04d}", "task": "note_reading", "messages": [
                {"role": "system", "content": note_reading()[0]}, {"role": "user", "content": text},
                {"role": "assistant", "content": answer}]})
    return rows


def make_training(templates, validation, label=tejas_label, count=COUNT, n_pairs=PAIRS):
    """Return the training cases and all rows of traces.jsonl."""
    templates.require(splits=("train",))
    rng = random.Random(f"train-{SEED}")
    ids = Ids(rng)
    groups = split_groups(rng, ids, "train")
    for i in range(n_pairs):
        recipe = pairs.FACT_PAIRS[i % len(pairs.FACT_PAIRS)]
        groups.append(Group([pairs.with_irrelevant(rng, recipe[0])], "train", pair="fact", recipe=recipe))
    groups += ordinary(rng, ids, count - c.COUNTS["train"] - 2 * n_pairs)
    cases = build_groups(rng, ids, groups, templates, label)
    outcomes = Outcomes(label)
    rows = [trace(rng, x, outcomes, templates) for x in cases] + reading_rows(rng, templates, cases)
    rows += [trace(rng, x, outcomes, templates, held_out=True) for x in validation[:c.VALIDATION_TRACES]]
    return cases, rows


def make_holdout(templates, label=tejas_label):
    templates.require(splits=("holdout",))
    rng = random.Random(f"holdout-{SEED}")
    ids = Ids(rng)
    groups = add_rare_notes(rng, templates, split_groups(rng, ids, "holdout"))
    return build_groups(rng, ids, groups, templates, label)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("train", "holdout"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--old-final-test", type=Path, help="the last final test's cases, which become validation")
    args = parser.parse_args()
    files = ("train", "validation", "traces") if args.part == "train" else ("holdout",)
    if found := [f for f in files if (args.out / f"{f}.jsonl").exists()]:
        parser.error(f"{args.out} already has {', '.join(found)}")
    if args.part == "holdout":
        cases = make_holdout(Templates())
        save(args.out / "holdout.jsonl", cases)
        summary({"holdout": cases})
        return
    if not args.old_final_test:
        parser.error("train needs --old-final-test")
    validation = old_final_test(args.old_final_test)
    cases, rows = make_training(Templates(), validation)
    for name, content in zip(files, (cases, validation, rows)):
        save(args.out / f"{name}.jsonl", content)
    summary({"train": cases, "validation": validation})
    print(f"traces.jsonl: {len(cases)} investigations, {sum('task' in r for r in rows)} note readings, "
          f"{c.VALIDATION_TRACES} held out")


if __name__ == "__main__":
    main()
