"""Assigns whole groups to splits, so related cases never end up on both sides."""

from collections import Counter
from dataclasses import dataclass

from data_gen.entities import Ring


@dataclass
class Group:
    plans: list                    # one plan per case, or one plan for a pair
    split: str | None = None       # set when the group must go to one split
    ring: Ring | None = None
    pair: str | None = None        # "fact" or "wording"
    recipe: tuple | None = None

    @property
    def size(self):
        return 2 if self.pair else len(self.plans)


def assign(rng, groups, counts):
    """Fill each split to its exact count, spreading every kind of case evenly."""
    left = dict(counts)
    for g in groups:
        if g.split:
            left[g.split] -= g.size
    if min(left.values()) < 0:
        raise ValueError(f"fixed groups do not fit the split sizes: {left}")
    free = [g for g in groups if not g.split]
    if sum(g.size for g in free) != sum(left.values()):
        raise ValueError("the number of cases does not match the split sizes")
    target = {s: max(n, 1) for s, n in left.items()}
    rng.shuffle(free)
    # Large groups first, then similar cases next to each other, so each kind is dealt out in turn.
    free.sort(key=lambda g: (-g.size, g.plans[0].pattern, g.plans[0].expect or ""))
    for g in free:
        g.split = max((s for s in left if left[s] >= g.size), key=lambda s: left[s] / target[s])
        left[g.split] -= g.size
    return groups


def fill_rare(groups, least):
    """Swap single cases between train and holdout until the holdout has `least` of every pattern."""
    def singles(split):
        return [g for g in groups if g.split == split and g.size == 1 and not g.pair]

    def pattern(g):
        return g.plans[0].pattern

    have = Counter()
    for g in groups:
        for p in g.plans:                  # a ring can mix patterns
            have[p.pattern] += (2 if g.pair else 1) * (g.split == "holdout")
    for rare in sorted(have):
        while have[rare] < least:
            incoming = next((g for g in singles("train") if pattern(g) == rare), None)
            # Give up a case of the pattern the holdout has most of.
            spare = [g for g in singles("holdout") if have[pattern(g)] > least]
            if not incoming or not spare:
                raise ValueError(f"can't put {least} {rare} cases in the holdout")
            outgoing = max(spare, key=lambda g: have[pattern(g)])
            incoming.split, outgoing.split = "holdout", "train"
            have[rare] += 1
            have[pattern(outgoing)] -= 1
    return groups
