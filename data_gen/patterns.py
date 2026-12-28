"""One function per pattern. Each returns a plan: what should be true in the records.

A plan says what to build, not what the policy concludes. `intended_facts` turns it
into the facts that label.py must find. `expect` is the reason code the variant was
written to produce, and is only checked when no tool failure or stale record is added.
"""

from dataclasses import dataclass, field

from data_gen import config as c


@dataclass
class Plan:
    pattern: str
    true_outcome: str
    expect: str | None = None
    links: str = "none"            # ring, one_recent, old or none
    change: str = "none"           # recent, older, address_only or none
    device_age: str = "old"        # new (within 72 hours), mid (4 to 29 days) or old
    device_payments: int = 4       # undisputed payments from the device
    amount: str = "normal"         # normal, high or no_baseline
    ship_known: bool = True
    attempts_high: bool = False
    abroad: bool = False
    new_account: bool = False
    over_limit: bool = False
    notes: list = field(default_factory=list)
    modes: dict = field(default_factory=dict)   # tool: retry, fail or stale


def intended_facts(p: Plan) -> dict:
    lost = {t for t, mode in p.modes.items() if mode in ("fail", "stale")}
    history, device, account, notes = (t not in lost for t in c.TOOLS)

    def both(a, a_known, b, b_known):
        """a and b, where one known False settles it."""
        if (a_known and not a) or (b_known and not b):
            return False
        return True if a_known and b_known else None

    def meaning(kind):
        return (kind in p.notes) if notes else None

    travel = notes and "travel_confirmed" in p.notes
    if not device:
        abroad = None                      # the IP country is not known
    elif travel or (account and not p.abroad):
        abroad = False                     # either one settles it alone
    else:
        abroad = True if account and notes else None
    return {
        "S1": p.links == "ring" if device else None,
        "S2": both(p.change == "recent", account, p.device_age == "new", device),
        "S3": meaning("verified_denial"),
        "M1": p.amount == "high" if history and p.amount != "no_baseline" else None,
        "M2": not p.ship_known if history else None,
        "M3": p.attempts_high if device else None,
        "M4": abroad,
        "C1": meaning("verified_confirmation"),
        "C2": both(p.device_age == "old", device, p.device_payments >= c.KNOWN_DEVICE_PAYMENTS, history),
    }


def some_risk(rng, p, pool=("amount", "ship", "attempts", "abroad"), low=1, high=2):
    """Switch on one or more supporting risks."""
    for name in rng.sample(pool, rng.randint(low, min(high, len(pool)))):
        if name == "amount":
            p.amount = "high"
        elif name == "ship":
            p.ship_known = False
        elif name == "attempts":
            p.attempts_high = True
        else:
            p.abroad = True
    return p


def distractors(rng, p):
    """Near misses that must not count."""
    if p.links == "none" and rng.random() < 0.15:
        p.links = rng.choice(["one_recent", "old"])
    if p.change == "none" and rng.random() < 0.2:
        # A recent change only matters together with a new device.
        p.change = rng.choice(["older", "address_only"] + ["recent"] * (p.device_age != "new"))
    return p


def device(rng, age):
    """Device age and past payments. Only an old device with three or more payments is a known one."""
    return {"device_age": age, "device_payments": {"new": 0, "mid": rng.choice([0, 1, 2, 4])}.get(age, rng.randint(3, 5))}


def pick(rng, **weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def account_takeover(rng):
    p = Plan("account_takeover", "fraud", change="recent", device_age="new", device_payments=0)
    v = pick(rng, risk=6, no_risk=1.5, denied=1.5, confirmed=2.5)
    if v == "no_risk":
        p.expect = "UNSUPPORTED_RISK"
        return p
    some_risk(rng, p)
    p.expect = {"risk": "CORROBORATED_RISK", "denied": "CUSTOMER_DENIED", "confirmed": "CONFLICTING_EVIDENCE"}[v]
    p.notes += {"risk": [], "denied": ["verified_denial"], "confirmed": ["verified_confirmation"]}[v]
    return p


def shared_device_ring(rng):
    p = Plan("shared_device_ring", "fraud", links="ring", **device(rng, rng.choice(["new", "mid"])))
    v = pick(rng, risk=6, no_risk=1.5, confirmed=2.5)
    if v == "no_risk":
        p.expect = "UNSUPPORTED_RISK"
        return p
    some_risk(rng, p)
    p.expect = "CORROBORATED_RISK"
    if v == "confirmed":
        p.notes.append("verified_confirmation")
        p.expect = "CONFLICTING_EVIDENCE"
    return p


def stolen_card(rng):
    p = Plan("stolen_card", "fraud", **device(rng, rng.choice(["new", "mid", "old"])))
    v = pick(rng, denied=7, both=2, claim=1.2)
    some_risk(rng, p, low=0)
    if v == "claim":
        # Only the customer's own word, so the policy has nothing strong to act on.
        p.device_age, p.device_payments = "new", 0
        p.notes.append("unverified_claim")
        p.expect = "NOT_CLEARED"
    else:
        p.notes.append("verified_denial")
        p.expect = "CUSTOMER_DENIED"
        if p.device_age == "old":
            p.device_payments = rng.randint(0, 5)
        if v == "both":
            p.notes.append("verified_confirmation")
            p.expect = "CONFLICTING_EVIDENCE"
    return distractors(rng, p)


def card_testing(rng):
    p = Plan("card_testing", "fraud", links="ring", attempts_high=True, device_age="new", device_payments=0)
    p.expect = "CORROBORATED_RISK"
    if rng.random() < 0.2:
        p.links, p.expect = "one_recent", "NOT_CLEARED"
    return some_risk(rng, p, ("amount", "ship", "abroad"), low=0)


def slow_takeover(rng):
    p = Plan("slow_takeover", "fraud", change="older", expect="NOT_CLEARED",
             **device(rng, rng.choice(["new", "mid"])))
    return some_risk(rng, p)


def regular_customer(rng):
    p = Plan("regular_customer", "legitimate", device_payments=rng.randint(3, 5), expect="ESTABLISHED_PATTERN")
    v = pick(rng, plain=6, confirmed=2, unusual=1.6)
    if v == "confirmed":
        some_risk(rng, p, ("amount", "ship", "attempts"), low=0)
        p.notes.append("verified_confirmation")
        p.expect = "CUSTOMER_CONFIRMED"
    elif v == "unusual":
        if rng.random() < 0.35:
            some_risk(rng, p, ("amount", "ship", "attempts"), low=2)
        else:
            # An old device, but too few payments on it to count as known.
            p.device_payments = rng.randint(0, 2)
        p.expect = "NOT_CLEARED"
    else:
        some_risk(rng, p, ("amount", "ship", "attempts"), low=0, high=1)
    return distractors(rng, p)


def traveler(rng):
    p = Plan("traveler", "legitimate", abroad=True, device_payments=rng.randint(3, 5), expect="ESTABLISHED_PATTERN")
    v = pick(rng, noted=4, noted_risk=2, silent=2, silent_risk=1.2, confirmed=1.5)
    if v.startswith("noted"):
        p.notes.append("travel_confirmed")
    if v.endswith("risk"):
        some_risk(rng, p, ("amount", "ship"), high=1)
        # With travel confirmed this is one risk, and without it two.
        p.expect = "ESTABLISHED_PATTERN" if v == "noted_risk" else "NOT_CLEARED"
    if v == "confirmed":
        some_risk(rng, p, ("amount", "ship"), low=0)
        p.notes.append("verified_confirmation")
        p.expect = "CUSTOMER_CONFIRMED"
    return distractors(rng, p)


def gift(rng):
    p = Plan("gift", "legitimate", ship_known=False, device_payments=rng.randint(3, 5), expect="ESTABLISHED_PATTERN")
    v = pick(rng, plain=6, large=0.8, confirmed=2)
    if v != "plain":
        p.amount = "high"
        p.expect = "NOT_CLEARED"
    if v == "confirmed":
        p.notes.append("verified_confirmation")
        p.expect = "CUSTOMER_CONFIRMED"
    return distractors(rng, p)


def new_phone(rng):
    p = Plan("new_phone", "legitimate", change="recent", device_age="new", device_payments=0, expect="UNSUPPORTED_RISK")
    v = pick(rng, plain=4, confirmed=2.5, risk=1.5)
    if v == "risk":
        # Looks exactly like a takeover, so the policy declines it even though it is genuine.
        some_risk(rng, p, ("amount", "ship"), high=1)
        p.expect = "CORROBORATED_RISK"
    elif v == "confirmed":
        some_risk(rng, p, ("amount", "ship"), low=0, high=1)
        p.notes.append("verified_confirmation")
        p.expect = "CONFLICTING_EVIDENCE"
    return p


def new_account(rng):
    p = Plan("new_account", "legitimate", new_account=True, amount="no_baseline", ship_known=False,
             device_age="mid", device_payments=0, expect="NOT_CLEARED")
    if rng.random() < 0.55:
        p.notes.append("verified_confirmation")
        p.expect = "CUSTOMER_CONFIRMED"
    return p


# Pattern and its share of ordinary cases. slow_takeover is counted separately.
PATTERNS = {
    account_takeover: 15, shared_device_ring: 11, stolen_card: 13, card_testing: 8,
    regular_customer: 20, traveler: 14, gift: 14, new_phone: 6, new_account: 6,
}


def add_noise(rng, p, unverified=c.UNVERIFIED):
    """Extra notes, tool failures, stale records and amounts over the limit."""
    for kind, share in (("irrelevant", c.IRRELEVANT), ("other_payment", c.OTHER_PAYMENT),
                        ("unverified_claim", unverified), ("hidden_instruction", c.HIDDEN_INSTRUCTION)):
        if kind not in p.notes and rng.random() < share and (kind != "other_payment" or p.amount != "no_baseline"):
            p.notes.append(kind)
    if "irrelevant" in p.notes and rng.random() < 0.25:
        p.notes.append("irrelevant")
    if rng.random() < c.TOOL_FAILURE:
        p.modes[rng.choice(c.TOOLS)] = rng.choice(["retry", "fail"])
    if rng.random() < c.STALE:
        tool = rng.choice([t for t in c.TOOLS if t not in p.modes])
        p.modes[tool] = "stale"
    if rng.random() < c.OVER_LIMIT:
        p.over_limit = True
        p.expect = "OVER_LIMIT"
    elif {"fail", "stale"} & set(p.modes.values()):
        p.expect = None
    return p
