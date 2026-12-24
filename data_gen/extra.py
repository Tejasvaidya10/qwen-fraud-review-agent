"""Extra training cases for a second training run, made after the first one was checked on validation.

    python -m data_gen.extra data more/

`data` holds the files data_gen.make wrote. This leaves validation and holdout as they
are and writes train.jsonl and traces.jsonl with the first 600 training cases plus
these. The mix leans towards what the first run got wrong on validation: old records,
a recent profile change with a new device, and accounts that share a device.
"""

import argparse
import json
import random
import shutil
from pathlib import Path

from data_gen import config as c
from data_gen import label as tejas_label
from data_gen import pairs, patterns
from data_gen.entities import Ids, make_ring
from data_gen.make import build_groups, save, summary
from data_gen.notes import Templates
from data_gen.split import Group
from data_gen.traces import Outcomes, trace

SEED = "extra-20261224"
COUNT = 1800
PAIRS = 252                 # two cases each, in which one deciding fact changes
STALE = 0.25                # share of ordinary cases with a record that is too old
SHARES = {patterns.account_takeover: 21, patterns.shared_device_ring: 16, patterns.new_phone: 11}


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def ordinary(rng, ids, count):
    shares = patterns.PATTERNS | SHARES
    plans = [make(rng) for make in rng.choices(list(shares), weights=list(shares.values()), k=count)]
    for p in plans:
        patterns.add_noise(rng, p)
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


def generate(templates, label=tejas_label, count=COUNT, n_pairs=PAIRS):
    """Return the extra cases and their traces."""
    templates.require(False)
    rng = random.Random(SEED)
    ids = Ids(rng)
    groups = []
    for i in range(n_pairs):
        recipe = pairs.FACT_PAIRS[i % len(pairs.FACT_PAIRS)]
        groups.append(Group([pairs.with_irrelevant(rng, recipe[0])], "train", pair="fact", recipe=recipe))
    groups += ordinary(rng, ids, count - 2 * n_pairs)
    cases = build_groups(rng, ids, groups, templates, label)
    outcomes = Outcomes(label)
    return cases, [trace(rng, x, outcomes, templates) for x in cases]


def main():
    parser = argparse.ArgumentParser(description="Add training cases to a finished dataset.")
    parser.add_argument("data", type=Path, help="folder that data_gen.make wrote")
    parser.add_argument("out", type=Path, help="new folder")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    cases, traces = generate(Templates())
    save(args.out / "train.jsonl", load(args.data / "train.jsonl") + cases)
    save(args.out / "traces.jsonl", load(args.data / "traces.jsonl") + traces)
    for split in ("validation", "holdout"):
        shutil.copy(args.data / f"{split}.jsonl", args.out)
    summary({"extra": cases})


if __name__ == "__main__":
    main()
