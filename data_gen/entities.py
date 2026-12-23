"""Makes IDs, accounts, devices, addresses and past payments."""

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from data_gen import config as c

LETTERS = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"


class Ids:
    """Random IDs that never repeat and say nothing about the case."""

    def __init__(self, rng: random.Random):
        self.rng, self.used = rng, set()

    def new(self, prefix: str) -> str:
        while True:
            value = f"{prefix}-{''.join(self.rng.choices(LETTERS, k=8))}"
            if value not in self.used:
                self.used.add(value)
                return value


def evidence_ids(rng, prefix, count):
    return [f"{prefix}-{n:04d}" for n in rng.sample(range(1, 10000), count)]


def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def before(rng, t, low, high, unit="days"):
    """A time between low and high units before t."""
    return (t - timedelta(**{unit: rng.uniform(low, high)})).replace(microsecond=0)


def money(x) -> float:
    return round(max(x, 1.0), 2)


@dataclass
class Account:
    id: str
    country: str
    opened_at: datetime
    home: str                                  # shipping address used before
    other_device: str                          # a device that is not under review
    addresses: list = field(default_factory=list)
    customer: str = ""                         # only ever appears in notes


def make_account(rng, ids, paid, new: bool) -> Account:
    opened = before(rng, paid, 3, 25) if new else before(rng, paid, 420, 2600)
    country = rng.choices(list(c.COUNTRIES), weights=[8] + [1] * (len(c.COUNTRIES) - 1))[0]
    return Account(ids.new("ACC"), country, opened, ids.new("ADR"), ids.new("DVC"),
                   [ids.new("ADR") for _ in range(rng.randint(0, 2))],
                   f"{rng.choice(c.FIRST_NAMES)} {rng.choice(c.LAST_NAMES)}")


@dataclass
class Ring:
    """A device used across accounts, some with recent fraud chargebacks."""
    device: str
    center: datetime
    linked: list                               # (account ID, chargeback time)
    members: list = field(default_factory=list)  # accounts under review in this ring


def make_ring(rng, ids, size) -> Ring:
    center = c.START + (c.END - c.START) * rng.random()
    linked = [(ids.new("ACC"), before(rng, center, 6, 80)) for _ in range(rng.randint(2, 4))]
    return Ring(ids.new("DVC"), center, linked, [ids.new("ACC") for _ in range(size)])


def make_payments(rng, ids, account, plan, paid, amount, device, shipping, first_seen):
    """Past payments that make the history facts match the plan."""
    if plan.amount == "high":
        largest = money(amount / rng.uniform(3.1, 8))
    else:
        largest = money(amount / rng.uniform(0.3, 2.9))
    rows = []

    def add(when, value, dev, ship, status="none"):
        rows.append({"payment_id": ids.new("PAY"), "paid_at": iso(when), "amount_usd": money(value),
                     "device_id": dev, "shipping_address_id": ship, "dispute_status": status})

    def past(low, high, dev):
        """A time in the window that is after the account opened and the device appeared."""
        start = first_seen if dev == device and first_seen else account.opened_at
        high = min(high, (paid - max(start, account.opened_at)).total_seconds() / 86400 - 0.01)
        return before(rng, paid, min(low, high * 0.5), high)

    def some_address():
        known = [account.home, *account.addresses] + ([shipping] if plan.ship_known else [])
        return rng.choice(known)

    if plan.amount != "no_baseline":
        # The largest recent payment that was not disputed sets the amount baseline.
        add(past(4, 85, account.other_device), largest, account.other_device, some_address())
        # The total does not depend on the plan, so the length of the history gives nothing away.
        for _ in range(rng.randint(6, 11) - 1 - plan.device_payments):
            add(past(4, 200, account.other_device), largest * rng.uniform(0.15, 0.95),
                account.other_device, some_address())
    for _ in range(plan.device_payments):
        add(past(4, 85, device), largest * rng.uniform(0.15, 0.95), device, some_address())
    if plan.ship_known and not any(r["shipping_address_id"] == shipping for r in rows):
        rng.choice(rows)["shipping_address_id"] = shipping
    if rows and rng.random() < 0.15:
        # Older than the baseline window, so it does not count, however large.
        add(before(rng, paid, 95, 300), largest * rng.uniform(1.2, 3), account.other_device, some_address())
    if rng.random() < 0.15:
        # Disputed, so it counts for nothing, whatever its size or address.
        add(past(4, 85, account.other_device), largest * rng.uniform(0.5, 3), account.other_device,
            rng.choice([shipping, account.home]), rng.choice(["open", "fraud_chargeback", "other_chargeback"]))
    return sorted(rows, key=lambda r: r["paid_at"])
