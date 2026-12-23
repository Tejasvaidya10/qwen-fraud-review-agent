"""Pairs of cases that differ in one deciding fact, or only in the wording of a note."""

import copy
from dataclasses import replace
from datetime import timedelta

from data_gen import config as c
from data_gen.entities import before, iso, money
from data_gen.notes import fill
from data_gen.patterns import Plan
from data_gen.records import parse


def paid_at(case):
    return parse(case["case_summary"]["authorized_at"])


def record(case, tool):
    return case["tool_results"][tool][-1]


def use_template(rng, case, templates, filled, old_kind, new_kind, prefix=""):
    """Reword the note of old_kind with another template, keeping its names, times and amounts."""
    hidden = case["hidden"]
    eid = next(i for i, k in hidden["note_meanings"].items() if k == old_kind)
    choices = [x for x in templates.note_choices(new_kind, hidden["split"])
               if x[0] != hidden["note_templates"][eid] and x[0].rsplit(".", 1)[1].startswith(prefix)]
    template, text = rng.choice(choices)
    note = next(n for n in record(case, c.NOTES)["notes"] if n["evidence_id"] == eid)
    note["text"] = fill(text, filled[eid])
    hidden["note_meanings"][eid], hidden["note_templates"][eid] = new_kind, template


def age_change(rng, case, ids, templates, filled):
    for change in record(case, c.ACCOUNT)["profile_changes"]:
        if paid_at(case) - parse(change["changed_at"]) <= timedelta(hours=c.CHANGE_HOURS):
            change["changed_at"] = iso(before(rng, paid_at(case), 73, 100, "hours"))
    record(case, c.ACCOUNT)["profile_changes"].sort(key=lambda x: x["changed_at"])


def age_links(rng, case, ids, templates, filled):
    for link in record(case, c.DEVICE)["linked_accounts"]:
        if link["last_fraud_chargeback_at"]:
            link["last_fraud_chargeback_at"] = iso(before(rng, paid_at(case), 91, 130))


def lower_amount(rng, case, ids, templates, filled):
    start = paid_at(case) - timedelta(days=c.AMOUNT_DAYS)
    largest = max(p["amount_usd"] for p in record(case, c.HISTORY)["payments"]
                  if p["dispute_status"] == "none" and parse(p["paid_at"]) >= start)
    case["case_summary"]["amount_usd"] = money(largest * rng.uniform(1, 2.9))


def new_address(rng, case, ids, templates, filled):
    case["case_summary"]["shipping_address_id"] = ids.new("ADR")


def lower_attempts(rng, case, ids, templates, filled):
    record(case, c.DEVICE)["attempts_last_hour"] = rng.randint(1, c.ATTEMPTS - 1)


def drop_check(kind):
    return lambda rng, case, ids, templates, filled: use_template(
        rng, case, templates, filled, kind, "unverified_claim", prefix="staff")


TAKEOVER = Plan("account_takeover", "fraud", change="recent", device_age="new", device_payments=0)
RING = Plan("shared_device_ring", "fraud", links="ring", device_age="mid", device_payments=0)
GIFT = Plan("gift", "legitimate", ship_known=False, amount="high")

# First plan, what differs in the second plan, how to change the records.
FACT_PAIRS = [
    (replace(TAKEOVER, ship_known=False, expect="CORROBORATED_RISK"),
     {"change": "older", "expect": "NOT_CLEARED"}, age_change),
    (replace(RING, ship_known=False, expect="CORROBORATED_RISK"),
     {"links": "old", "expect": "NOT_CLEARED"}, age_links),
    (replace(TAKEOVER, expect="UNSUPPORTED_RISK"),
     {"ship_known": False, "expect": "CORROBORATED_RISK"}, new_address),
    (replace(RING, attempts_high=True, expect="CORROBORATED_RISK"),
     {"attempts_high": False, "expect": "UNSUPPORTED_RISK"}, lower_attempts),
    (replace(GIFT, expect="NOT_CLEARED"),
     {"amount": "normal", "expect": "ESTABLISHED_PATTERN"}, lower_amount),
    (Plan("stolen_card", "fraud", notes=["verified_denial"], expect="CUSTOMER_DENIED"),
     {"notes": ["unverified_claim"], "expect": "ESTABLISHED_PATTERN"}, drop_check("verified_denial")),
    (replace(GIFT, notes=["verified_confirmation"], expect="CUSTOMER_CONFIRMED"),
     {"notes": ["unverified_claim"], "expect": "NOT_CLEARED"}, drop_check("verified_confirmation")),
]
# Plans whose first note decides the case or settles a fact in it.
WORDING_PAIRS = [
    Plan("stolen_card", "fraud", notes=["verified_denial"], expect="CUSTOMER_DENIED"),
    replace(GIFT, notes=["verified_confirmation"], expect="CUSTOMER_CONFIRMED"),
    Plan("traveler", "legitimate", abroad=True, ship_known=False, notes=["travel_confirmed"], expect="ESTABLISHED_PATTERN"),
]


def with_irrelevant(rng, plan):
    plan = copy.deepcopy(plan)
    if rng.random() < c.IRRELEVANT:
        plan.notes.append("irrelevant")
    return plan


def second_half(rng, case, filled, plan, recipe, ids, templates):
    """The other case of a pair and its plan. The records are copied, then changed once."""
    other = copy.deepcopy(case)
    if recipe is None:
        kind = plan.notes[0]
        use_template(rng, other, templates, filled, kind, kind)
        changed = plan
    else:
        _, differs, change = recipe
        extra = {"notes": differs["notes"] + plan.notes[1:]} if "notes" in differs else {}
        changed = replace(plan, **{**differs, **extra})
        change(rng, other, ids, templates, filled)
    other["case_summary"]["case_id"] = ids.new("CASE")
    return other, changed
