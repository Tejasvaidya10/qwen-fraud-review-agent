"""Makes the cases and traces from one seed.

    python -m data_gen.make --check    list the text that is empty or breaks a rule
    python -m data_gen.make --smoke    50 cases with traces, in data/smoke/
    python -m data_gen.make            everything, in data/
"""

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

from data_gen import config as c
from data_gen import label as tejas_label
from data_gen import pairs, patterns
from data_gen.entities import Ids, make_ring
from data_gen.notes import Templates, TextError
from data_gen.records import build
from data_gen.split import Group, assign, fill_rare
from data_gen.traces import Outcomes, trace

OUT = Path(__file__).resolve().parent.parent / "data"


class LabelMismatch(ValueError):
    """label.py and the pattern disagree about a case."""


def ordinary_groups(rng, ids, count):
    """Groups for the ordinary patterns, in fixed shares, with noise added."""
    total = sum(patterns.PATTERNS.values())
    plans = []
    for make, share in patterns.PATTERNS.items():
        plans += [patterns.add_noise(rng, make(rng)) for _ in range(count * share // total)]
    while len(plans) < count:
        plans.append(patterns.add_noise(rng, patterns.regular_customer(rng)))
    rng.shuffle(plans)
    groups = [Group([p]) for p in plans if p.links != "ring"]
    ring_plans = [p for p in plans if p.links == "ring"]
    while ring_plans:
        size = min(rng.randint(1, 3), len(ring_plans))
        groups.append(Group([ring_plans.pop() for _ in range(size)], ring=make_ring(rng, ids, size)))
    return groups


def all_groups(rng, ids):
    groups = [Group([patterns.slow_takeover(rng)], split="holdout") for _ in range(c.SLOW_TAKEOVER)]
    for split, n in c.FACT_PAIRS.items():
        for i in range(n):
            recipe = pairs.FACT_PAIRS[i % len(pairs.FACT_PAIRS)]
            groups.append(Group([pairs.with_irrelevant(rng, recipe[0])], split, pair="fact", recipe=recipe))
    for split, n in c.WORDING_PAIRS.items():
        for i in range(n):
            plan = pairs.WORDING_PAIRS[i % len(pairs.WORDING_PAIRS)]
            groups.append(Group([pairs.with_irrelevant(rng, plan)], split, pair="wording"))
    used = sum(g.size for g in groups)
    return groups + ordinary_groups(rng, ids, sum(c.COUNTS.values()) - used)


def smoke_groups(rng):
    """A small mix that needs only a few pieces of text."""
    takeover = patterns.Plan("account_takeover", "fraud", change="recent", device_age="new", device_payments=0)
    regular = patterns.Plan("regular_customer", "legitimate", expect="ESTABLISHED_PATTERN")
    plans = [replace(regular, device_payments=rng.randint(3, 5)) for _ in range(20)]
    for i in range(22):
        p = patterns.some_risk(rng, replace(takeover, notes=[], modes={}), ("amount", "ship"))
        denied = i >= 14
        p.notes = ["verified_denial"] if denied else []
        p.expect = "CUSTOMER_DENIED" if denied else "CORROBORATED_RISK"
        plans.append(p)
    plans += [replace(regular, modes={c.HISTORY: "fail"}, expect="INSUFFICIENT_EVIDENCE") for _ in range(8)]
    for i, p in enumerate(plans):
        p.notes = p.notes + ["irrelevant"] * (rng.random() < c.IRRELEVANT)
        if not p.modes and i % 10 == 0:
            p.modes = {rng.choice(c.TOOLS): "retry"}
        else:
            p.modes = dict(p.modes)
    rng.shuffle(plans)
    return [Group([p], "train") for p in plans[:c.SMOKE_COUNT]]


def add_label(case, plan, label):
    """Label from the finished records, and stop if that is not what the pattern meant."""
    summary, hidden = case["case_summary"], case["hidden"]
    last = {tool: responses[-1] for tool, responses in case["tool_results"].items()}
    facts = label.derive_facts(summary, last, hidden["note_meanings"])
    wanted, where = patterns.intended_facts(plan), f"{summary['case_id']} ({plan.pattern})"
    if facts != wanted:
        differ = [f"{f} should be {wanted[f]} but label.py says {facts.get(f, 'nothing')}"
                  for f in c.FACTS if facts.get(f, "nothing") != wanted[f]]
        raise LabelMismatch(f"{where}: {'; '.join(differ) or 'label.py returned extra facts'}\n{json.dumps(case, indent=1)}")
    decision, code = label.decide(summary["amount_usd"], facts)
    if plan.expect and code != plan.expect:
        raise LabelMismatch(f"{where}: the pattern expects {plan.expect} but label.py says {code}\n{json.dumps(case, indent=1)}")
    hidden |= {"facts": facts, "decision": decision, "reason_code": code}


def build_groups(rng, ids, groups, templates, label):
    cases = []
    for g in groups:
        group_id, made = ids.new("GRP"), []
        for i, plan in enumerate(g.plans):
            case, filled = build(rng, ids, plan, g.split, templates, g.ring, i)
            made.append((case, plan))
            if g.pair:
                made.append(pairs.second_half(rng, case, filled, plan, g.recipe, ids, templates))
        pair_id = ids.new("PAIR") if g.pair else None
        for case, plan in made:
            add_label(case, plan, label)
            case["hidden"] |= {"group_id": group_id, "pair_id": pair_id}
            cases.append(case)
    rng.shuffle(cases)
    return cases


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def generate(out, templates, label=tejas_label, smoke=False, seed=c.SEED):
    """Write the files and return the cases by split."""
    templates.require(smoke)
    rng = random.Random(f"{'smoke' if smoke else 'full'}-{seed}")
    ids = Ids(rng)
    groups = smoke_groups(rng) if smoke else fill_rare(assign(rng, all_groups(rng, ids), c.COUNTS), c.HOLDOUT_PER_PATTERN)
    cases = build_groups(rng, ids, groups, templates, label)
    by_split = {s: [x for x in cases if x["hidden"]["split"] == s] for s in (("train",) if smoke else c.COUNTS)}
    outcomes = Outcomes(label)
    traces = [trace(rng, x, outcomes, templates) for x in by_split["train"]]
    traces += [trace(rng, x, outcomes, templates, held_out=True) for x in by_split.get("validation", [])[:c.VALIDATION_TRACES]]
    for split, rows in by_split.items():
        save(out / f"{split}.jsonl", rows)
    save(out / "traces.jsonl", traces)
    return by_split


def summary(by_split):
    for split, cases in by_split.items():
        print(f"{split}: {len(cases)} cases")
        for key in ("decision", "reason_code", "pattern"):
            counts = Counter(x["hidden"][key] for x in cases)
            print(f"  {key}: " + ", ".join(f"{k} {n}" for k, n in counts.most_common()))


def main():
    parser = argparse.ArgumentParser(description="Make the synthetic cases and traces.")
    parser.add_argument("--check", action="store_true", help="only list text that is empty or breaks a rule")
    parser.add_argument("--smoke", action="store_true", help="make the 50 smoke-test cases")
    args = parser.parse_args()
    try:
        templates = Templates()
        if args.check:
            for title, rows in (("Fix", templates.problems()), ("Still needed for the smoke test", templates.missing(smoke=True)),
                                ("Still needed for the full dataset", templates.missing())):
                print(f"{title}: {len(rows) or 'nothing'}")
                for row in rows:
                    print("  " + row)
            return 0
        out = OUT / "smoke" if args.smoke else OUT
        summary(generate(out, templates, smoke=args.smoke))
    except NotImplementedError:
        sys.exit("data_gen/label.py isn't written yet.")
    except (TextError, LabelMismatch) as e:
        sys.exit(str(e))
    print(f"\nSaved in {out}. Now check it:\n  uv run --no-project --python 3.13 --with jsonschema python -m evaluator.check_data {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
