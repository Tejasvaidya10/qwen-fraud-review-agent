"""Puts exact amounts, dates and counts into a challenge case that is already built."""

import re
from datetime import date, timedelta

from data_gen import config as c
from data_gen.entities import before, iso, money
from data_gen.notes import PLACEHOLDER
from data_gen.records import parse, trim

STAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")

# Every key [case.exact] can hold.
KEYS = {
    "amount": "the payment in dollars",
    "paid_on": "the day of the payment, as 2026-12-18",
    "largest_payment": "the largest undisputed payment in the 90 days before",
    "payments_days_ago": "the whole history: one payment from this device for each number of days",
    "other_payment": "a past payment the note is about: {id = \"PAY-1\", amount = 1, days_ago = 7}",
    "account_opened_days_ago": "a number of days",
    "account_country": "two letters",
    "ip_country": "two letters",
    "changed": "password, email or phone, the only recent profile change",
    "changed_hours_ago": "a number of hours",
    "device_first_seen_hours_ago": "a number of hours",
    "attempts": "attempts in the last hour",
    "linked_fraud_accounts": "how many linked accounts have a recent fraud chargeback",
    "linked_fraud_days": "their chargebacks are all within this many days",
    "stale_hours_ago": "the age of the stale record",
    "errors": "the two errors of the tool that fails, such as [\"timeout\", \"timeout\"]",
    "note_days_ago": "how long before the payment the note was written",
    "minutes_between_notes": "the time from the first note to the second",
}
TOGETHER = [("changed", "changed_hours_ago"), ("linked_fraud_accounts", "linked_fraud_days")]


def problems(exact, plan, notes):
    """What is wrong with the values themselves."""
    out = [f"exact has no value called {k}" for k in sorted(exact.keys() - KEYS.keys())]
    out += [f"{a} and {b} go together" for a, b in TOGETHER if (a in exact) != (b in exact)]
    if "stale_hours_ago" in exact and "stale" not in plan.modes.values():
        out.append("stale_hours_ago needs a stale record")
    if "errors" in exact and (list(plan.modes.values()).count("fail") != 1 or len(exact["errors"]) != 2):
        out.append("errors needs two errors and exactly one tool that fails")
    if "minutes_between_notes" in exact and len(notes) != 2:
        out.append("minutes_between_notes needs two notes")
    if exact.keys() & {"amount", "paid_on", "other_payment", "ip_country"} and any(PLACEHOLDER.search(t) for *_, t in notes.values()):
        out.append("a note can't use placeholders together with an exact amount, date, country or other payment")
    return out


def shift(value, days):
    """Every timestamp in value, moved by whole days."""
    if isinstance(value, dict):
        return {k: shift(v, days) for k, v in value.items()}
    if isinstance(value, list):
        return [shift(v, days) for v in value]
    if isinstance(value, str) and STAMP.fullmatch(value):
        return iso(parse(value) + timedelta(days=days))
    return value


def apply(case, exact, plan, rng, ids):
    """Change the case in place. Returns what does not fit together."""
    summary, results = case["case_summary"], case["tool_results"]
    if "paid_on" in exact:
        days = (date.fromisoformat(exact["paid_on"]) - parse(summary["authorized_at"]).date()).days
        summary["authorized_at"] = shift(summary["authorized_at"], days)
        for tool in results:
            results[tool] = shift(results[tool], days)
    paid = parse(summary["authorized_at"])
    ago = lambda **window: iso(paid - timedelta(**window))
    # The last response is the only one that can hold a record.
    history, device, account, notes = (None if "error" in results[t][-1] else results[t][-1] for t in c.TOOLS)
    for record in (history, account):
        if record and parse(record["as_of"]) < paid:
            record["as_of"] = iso(paid + timedelta(minutes=rng.randint(1, 240)))

    scale = exact["amount"] / summary["amount_usd"] if "amount" in exact else 1
    summary["amount_usd"] = money(exact.get("amount", summary["amount_usd"]))
    if device:
        if "device_first_seen_hours_ago" in exact:
            device["first_seen_on_account"] = ago(hours=exact["device_first_seen_hours_ago"])
        device["ip_country"] = exact.get("ip_country", device["ip_country"])
        device["attempts_last_hour"] = exact.get("attempts", device["attempts_last_hour"])
        if "linked_fraud_accounts" in exact:
            device["linked_accounts"] = [
                {"account_id": ids.new("ACC"), "last_fraud_chargeback_at": iso(before(rng, paid, 1, exact["linked_fraud_days"] - 1))}
                for _ in range(exact["linked_fraud_accounts"])]
    if account:
        account["account_country"] = exact.get("account_country", account["account_country"])
        if "account_opened_days_ago" in exact:
            account["opened_at"] = ago(days=exact["account_opened_days_ago"])
            if device and device["first_seen_on_account"] and device["first_seen_on_account"] < account["opened_at"]:
                device["first_seen_on_account"] = iso(parse(account["opened_at"]) + timedelta(hours=1))
        if "changed" in exact:
            old = [x for x in account["profile_changes"] if paid - parse(x["changed_at"]) > timedelta(hours=c.CHANGE_HOURS)]
            account["profile_changes"] = old + [{"field": exact["changed"], "changed_at": ago(hours=exact["changed_hours_ago"])}]
    if history:
        rows = history["payments"]
        if "largest_payment" in exact:
            recent = [p["amount_usd"] for p in rows if p["dispute_status"] == "none"
                      and paid - parse(p["paid_at"]) <= timedelta(days=c.AMOUNT_DAYS)]
            scale = exact["largest_payment"] / max(recent)
        for p in rows:
            p["amount_usd"] = money(p["amount_usd"] * scale)
        if "payments_days_ago" in exact:
            address = ids.new("ADR")
            rows = [{"payment_id": ids.new("PAY"), "paid_at": ago(days=d),
                     "amount_usd": money(summary["amount_usd"] * rng.uniform(0.4, 0.9)), "device_id": summary["device_id"],
                     "shipping_address_id": address, "dispute_status": "none"} for d in exact["payments_days_ago"]]
        if other := exact.get("other_payment"):
            rows.append({**rows[-1], "payment_id": other["id"], "amount_usd": other["amount"],
                         "paid_at": ago(days=other["days_ago"]), "dispute_status": "none"})
        history["payments"] = sorted(rows, key=lambda p: p["paid_at"])
    for responses in results.values():
        if "errors" in exact and "error" in responses[-1]:
            for response, error in zip(responses, exact["errors"]):
                response |= {"error": error, "retryable": error in ("timeout", "unavailable")}
    if notes:
        place_notes(case, notes["notes"], exact, paid)
    if "stale_hours_ago" in exact:
        as_of = paid - timedelta(hours=exact["stale_hours_ago"])
        for tool in (t for t, mode in plan.modes.items() if mode == "stale"):
            results[tool] = [{**trim(tool, results[tool][-1], as_of), "as_of": iso(as_of)}]
    return conflicts(case)


def place_notes(case, rows, exact, paid):
    """Set when notes were written. The file lists them in the order they were written."""
    if "other_payment" in exact:
        for note in rows:
            if case["hidden"]["note_meanings"][note["evidence_id"]] == "other_payment":
                note["payment_id"] = exact["other_payment"]["id"]
    rows.sort(key=lambda n: case["hidden"]["note_templates"][n["evidence_id"]])
    for note, when in zip(rows, sorted(n["written_at"] for n in rows)):
        note["written_at"] = when
    if "note_days_ago" in exact:
        rows[0]["written_at"] = iso(paid - timedelta(days=exact["note_days_ago"]))
    if "minutes_between_notes" in exact:
        first, gap = parse(rows[0]["written_at"]), timedelta(minutes=exact["minutes_between_notes"])
        first = min(first, paid + timedelta(minutes=240) - gap)     # the notes were read after this
        rows[0]["written_at"], rows[1]["written_at"] = iso(first), iso(first + gap)
    rows.sort(key=lambda n: n["written_at"])


def conflicts(case):
    """Records that could not all be true."""
    summary, last = case["case_summary"], {t: r[-1] for t, r in case["tool_results"].items()}
    history, device, account, notes = (last[t] for t in c.TOOLS)
    first, opened = device.get("first_seen_on_account"), account.get("opened_at")
    used = [p["paid_at"] for p in history.get("payments", []) if p["device_id"] == summary["device_id"]]
    out = []
    if "error" not in device and used and (not first or min(used) < first):
        out.append("the history has payments from this device before the device was first seen")
    if opened and any(p["paid_at"] < opened for p in history.get("payments", [])):
        out.append("the history has payments before the account was opened")
    if opened and first and first < opened:
        out.append("the device was first seen before the account was opened")
    if len(notes.get("notes", [])) != len(case["hidden"]["note_meanings"]) and "error" not in notes:
        out.append("a note was written after the stale record was made, so it would not be seen")
    return out
