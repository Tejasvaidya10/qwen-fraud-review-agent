"""Assigns whole groups to splits, so related cases never end up on both sides."""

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
