"""Builds the case summary and the four tool results so that a plan's facts hold."""

from datetime import datetime, timedelta

from data_gen import config as c
from data_gen.entities import Account, evidence_ids, iso, before, make_account, make_payments, money
from data_gen.notes import write_notes

MINUTE, HOUR, DAY = timedelta(minutes=1), timedelta(hours=1), timedelta(days=1)


def build(rng, ids, plan, split, templates, ring=None, member=0) -> tuple[dict, dict]:
    """One case without its labels, and the values used to fill each note."""
    if ring:
        paid = ring.center + timedelta(days=rng.uniform(-5, 5))
    else:
        paid = c.START + (c.END - c.START) * rng.random()
    paid = paid.replace(microsecond=0)
    account = make_account(rng, ids, paid, plan.new_account)
    if ring:
        account.id = ring.members[member]
    device = ring.device if ring else ids.new("DVC")
    # An amount drawn without looking at the plan cannot give the decision away.
    if plan.over_limit:
        amount = money(rng.choice([c.AMOUNT_LIMIT, rng.uniform(c.AMOUNT_LIMIT, 9500)]))
    else:
        amount = money(c.MIN_AMOUNT * (4990 / c.MIN_AMOUNT) ** rng.random())
    shipping = account.home if plan.ship_known and rng.random() < 0.6 else ids.new("ADR")

    # A device first seen at the payment has no earlier sighting to report.
    first_seen = {
        "new": lambda: None if rng.random() < 0.5 else before(rng, paid, 0.1, 71, "hours"),
        "mid": lambda: before(rng, paid, 4, 29),
        "old": lambda: before(rng, paid, 31, 400),
    }[plan.device_age]()
    if first_seen and first_seen < account.opened_at:
        first_seen = account.opened_at + HOUR
    payments = make_payments(rng, ids, account, plan, paid, amount, device, shipping, first_seen)
    ip = rng.choice([k for k in c.COUNTRIES if k != account.country]) if plan.abroad else account.country

    summary = {"case_id": ids.new("CASE"), "payment_id": ids.new("PAY"), "account_id": account.id,
               "device_id": device, "shipping_address_id": shipping, "amount_usd": amount,
               "authorized_at": iso(paid)}
    hist, dev, acct = (evidence_ids(rng, p, 1)[0] for p in ("HIST", "DEV", "ACCT"))
    notes, meanings, used, filled = write_notes(rng, plan, summary, paid, account, payments, ip, split, templates, ids)
    records = {
        c.HISTORY: {"evidence_id": hist, "as_of": None, "payments": payments},
        c.DEVICE: {"evidence_id": dev, "as_of": None, "device_id": device,
                   "first_seen_on_account": iso(first_seen) if first_seen else None, "ip_country": ip,
                   "attempts_last_hour": rng.randint(c.ATTEMPTS, 14) if plan.attempts_high else rng.randint(1, c.ATTEMPTS - 1),
                   "linked_accounts": make_links(rng, ids, plan, paid, ring, member)},
        c.ACCOUNT: {"evidence_id": acct, "as_of": None, "account_country": account.country,
                    "opened_at": iso(account.opened_at), "profile_changes": make_changes(rng, plan, paid, account)},
        c.NOTES: {"as_of": None, "notes": notes},
    }
    results = {t: respond(rng, t, records[t], plan.modes.get(t), paid) for t in c.TOOLS}
    kept = [n["evidence_id"] for r in results[c.NOTES] for n in r.get("notes", [])]
    return {
        "case_summary": summary,
        "tool_results": results,
        "hidden": {"true_outcome": plan.true_outcome, "pattern": plan.pattern, "group_id": None, "pair_id": None,
                   "note_meanings": {i: meanings[i] for i in kept},
                   "note_templates": {i: used[i] for i in kept}, "split": split},
    }, filled


def make_links(rng, ids, plan, paid, ring, member):
    if ring:
        links = [(a, t) for a, t in ring.linked]
        links += [(a, None) for i, a in enumerate(ring.members) if i != member]
    else:
        recent = lambda: before(rng, paid, 1, 89)
        old = lambda: before(rng, paid, 91, 400)
        count = {"ring": rng.randint(2, 4), "one_recent": 1}.get(plan.links, 0)
        links = [(ids.new("ACC"), recent()) for _ in range(count)]
        if plan.links == "old":
            links += [(ids.new("ACC"), old()) for _ in range(rng.randint(2, 3))]
        if plan.links != "none" or rng.random() < 0.3:
            links += [(ids.new("ACC"), None) for _ in range(rng.randint(0 if links else 1, 2))]
    rng.shuffle(links)
    return [{"account_id": a, "last_fraud_chargeback_at": iso(t) if t else None} for a, t in links]


def make_changes(rng, plan, paid, account: Account):
    rows = []
    if plan.change == "recent":
        rows += [(f, before(rng, paid, 0.5, 71, "hours")) for f in rng.sample(["password", "email", "phone"], rng.randint(1, 2))]
    elif plan.change == "older":
        rows += [(f, before(rng, paid, 73, 240, "hours")) for f in rng.sample(["password", "email", "phone"], rng.randint(1, 2))]
    elif plan.change == "address_only":
        rows.append(("address", before(rng, paid, 1, 71, "hours")))
    if not plan.new_account and rng.random() < 0.3:
        rows.append((rng.choice(["password", "email", "phone", "address"]), before(rng, paid, 30, 400)))
    return [{"field": f, "changed_at": iso(t)} for f, t in sorted(rows, key=lambda r: r[1])]


def parse(text) -> datetime:
    return datetime.fromisoformat(text)


def respond(rng, tool, record, mode, paid):
    """The stored responses for one tool, in call order."""
    error = {"error": rng.choice(["timeout", "unavailable"]), "retryable": True}
    if mode == "fail":
        return [error, dict(error, error=rng.choice(["timeout", "unavailable"]))]
    if mode == "stale":
        as_of = before(rng, paid, c.STALE_HOURS + 0.5, 120, "hours")
        record = trim(tool, record, as_of)
    else:
        as_of = paid + timedelta(minutes=rng.randint(1, 240))
        if tool == c.NOTES:
            as_of = paid + timedelta(minutes=rng.randint(245, 480))    # after the last note
        elif tool in (c.HISTORY, c.ACCOUNT) and rng.random() < 0.3:
            # Older than the payment but inside the limit, so age alone is not staleness.
            earlier = before(rng, paid, 1, c.STALE_HOURS - 1, "hours")
            if trim(tool, record, earlier) == record:
                as_of = earlier
    record = {k: iso(as_of) if k == "as_of" else v for k, v in record.items()}
    return [error, record] if mode == "retry" else [record]


def trim(tool, record, as_of):
    """Remove what had not happened yet at as_of."""
    def happened(text):
        return text is not None and parse(text) <= as_of

    if tool == c.HISTORY:
        return {**record, "payments": [p for p in record["payments"] if happened(p["paid_at"])]}
    if tool == c.ACCOUNT:
        return {**record, "profile_changes": [x for x in record["profile_changes"] if happened(x["changed_at"])]}
    if tool == c.NOTES:
        return {**record, "notes": [n for n in record["notes"] if happened(n["written_at"])]}
    first = record["first_seen_on_account"]
    return {**record, "first_seen_on_account": first if happened(first) else None, "linked_accounts": [
        {**a, "last_fraud_chargeback_at": a["last_fraud_chargeback_at"] if happened(a["last_fraud_chargeback_at"]) else None}
        for a in record["linked_accounts"]]}
