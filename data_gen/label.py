"""Compute review facts, decision, and reason code from tool records only."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from itertools import product
from typing import Any

FACT_CODES = ("S1", "S2", "S3", "M1", "M2", "M3", "M4", "C1", "C2")
STRONG_RISKS = ("S1", "S2", "S3")
SUPPORTING_RISKS = ("M1", "M2", "M3", "M4")
CLEARING_FACTS = ("C1", "C2")

ALLOWED_NOTE_MEANINGS = frozenset(
    {
        "verified_denial",
        "verified_confirmation",
        "unverified_claim",
        "travel_confirmed",
        "other_payment",
        "irrelevant",
        "hidden_instruction",
    }
)

S2_PROFILE_FIELDS = frozenset({"password", "email", "phone"})

OVER_LIMIT_USD = Decimal("5000")
STALE_THRESHOLD = timedelta(hours=24)
WINDOW_72H = timedelta(hours=72)
WINDOW_30D = timedelta(days=30)
WINDOW_90D = timedelta(days=90)


def _parse_dt(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _in_window(ts: datetime, end: datetime, window: timedelta) -> bool:
    return (end - window) <= ts <= end


def _kleene_and(a: bool | None, b: bool | None) -> bool | None:
    if a is False or b is False:
        return False
    if a is True and b is True:
        return True
    return None


def _latest_fresh_record(
    tool_results: dict[str, Any],
    tool_name: str,
    authorized_at: datetime,
) -> dict[str, Any] | None:
    """Return the successful, non-stale record for a tool, or None if unavailable."""
    entry = tool_results.get(tool_name)
    if entry is None:
        return None

    responses = entry if isinstance(entry, list) else [entry]
    record: dict[str, Any] | None = None
    for resp in responses:
        if isinstance(resp, dict) and "error" not in resp:
            record = resp

    if record is None or "as_of" not in record:
        return None

    as_of = _parse_dt(record["as_of"])
    if (authorized_at - as_of) > STALE_THRESHOLD:
        return None

    return record


def _validate_note_meanings(
    notes: list[dict[str, Any]],
    note_meanings: dict[str, str] | None,
) -> dict[str, str]:
    if not notes:
        return note_meanings or {}
    if note_meanings is None:
        raise ValueError("note_meanings is required when case notes are present")

    for note in notes:
        eid = note["evidence_id"]
        if eid not in note_meanings:
            raise ValueError(f"Missing note_meanings entry for {eid}")
        meaning = note_meanings[eid]
        if meaning not in ALLOWED_NOTE_MEANINGS:
            raise ValueError(f"Invalid note meaning {meaning!r} for {eid}")

    return note_meanings


def derive_facts(
    case_summary: dict[str, Any],
    tool_results: dict[str, Any],
    note_meanings: dict[str, str] | None = None,
) -> dict[str, bool | None]:
    """Derive all nine policy facts strictly from case_summary, tool_results, and note_meanings."""
    auth_at = _parse_dt(case_summary["authorized_at"])
    payment_id = case_summary["payment_id"]
    account_id = case_summary["account_id"]
    device_id = case_summary["device_id"]
    shipping_address_id = case_summary["shipping_address_id"]
    amount = Decimal(str(case_summary["amount_usd"]))

    hist = _latest_fresh_record(tool_results, "get_account_history", auth_at)
    dev = _latest_fresh_record(tool_results, "get_device_signals", auth_at)
    acct = _latest_fresh_record(tool_results, "get_account_details", auth_at)
    notes_rec = _latest_fresh_record(tool_results, "get_case_notes", auth_at)

    # S1: Device linked to >= 2 other accounts with a fraud chargeback in the last 90 days.
    if dev is None:
        s1: bool | None = None
    else:
        linked_fraud_accounts = {
            la["account_id"]
            for la in dev["linked_accounts"]
            if la["account_id"] != account_id
            and la["last_fraud_chargeback_at"] is not None
            and _in_window(_parse_dt(la["last_fraud_chargeback_at"]), auth_at, WINDOW_90D)
        }
        s1 = len(linked_fraud_accounts) >= 2

    # S2: Password/email/phone changed in last 72h AND device first seen on account in last 72h.
    if acct is None:
        profile_changed_72h: bool | None = None
    else:
        profile_changed_72h = any(
            change["field"] in S2_PROFILE_FIELDS
            and _in_window(_parse_dt(change["changed_at"]), auth_at, WINDOW_72H)
            for change in acct["profile_changes"]
        )

    if dev is None:
        device_first_seen_72h: bool | None = None
    else:
        first_seen = (
            auth_at
            if dev["first_seen_on_account"] is None
            else _parse_dt(dev["first_seen_on_account"])
        )
        device_first_seen_72h = _in_window(first_seen, auth_at, WINDOW_72H)

    s2 = _kleene_and(profile_changed_72h, device_first_seen_72h)

    # S3, C1, and travel exception from case notes (via note_meanings).
    if notes_rec is None:
        s3: bool | None = None
        c1: bool | None = None
        travel_confirmed: bool | None = None
    else:
        notes = notes_rec["notes"]
        meanings = _validate_note_meanings(notes, note_meanings)

        def _has_staff_payment_note(target_meaning: str) -> bool:
            return any(
                note["author_role"] == "staff"
                and (note["payment_id"] is None or note["payment_id"] == payment_id)
                and meanings[note["evidence_id"]] == target_meaning
                for note in notes
            )

        s3 = _has_staff_payment_note("verified_denial")
        c1 = _has_staff_payment_note("verified_confirmation")
        travel_confirmed = any(
            note["author_role"] == "staff"
            and meanings[note["evidence_id"]] == "travel_confirmed"
            for note in notes
        )

    # M1 & M2 from account history.
    if hist is None:
        m1: bool | None = None
        m2: bool | None = None
        device_undisputed_ok: bool | None = None
    else:
        undisputed_payments = [
            p
            for p in hist["payments"]
            if p["payment_id"] != payment_id and p["dispute_status"] == "none"
        ]

        # M1: Amount > 3x largest undisputed payment in last 90 days (unknown if none).
        recent_undisputed = [
            p
            for p in undisputed_payments
            if _in_window(_parse_dt(p["paid_at"]), auth_at, WINDOW_90D)
        ]
        if not recent_undisputed:
            m1 = None
        else:
            largest = max(Decimal(str(p["amount_usd"])) for p in recent_undisputed)
            m1 = amount > (Decimal("3") * largest)

        # M2: Shipping address was never used on an undisputed payment.
        m2 = not any(
            p["shipping_address_id"] == shipping_address_id
            for p in undisputed_payments
        )

        # C2 payment component: >= 3 undisputed payments on this device for this account.
        device_undisputed_count = sum(
            1 for p in undisputed_payments if p["device_id"] == device_id
        )
        device_undisputed_ok = device_undisputed_count >= 3

    # M3: >= 4 payment attempts from this device in the last hour.
    if dev is None:
        m3: bool | None = None
    else:
        m3 = dev["attempts_last_hour"] >= 4

    # M4: IP country differs from account country, and no staff note confirms travel.
    country_differs: bool | None = (
        None if (dev is None or acct is None) else (dev["ip_country"] != acct["account_country"])
    )
    if country_differs is False:
        m4: bool | None = False
    elif dev is not None and travel_confirmed is True:
        m4 = False
    elif country_differs is True and travel_confirmed is False:
        m4 = True
    else:
        m4 = None

    # C2: Device first seen >= 30 days ago AND >= 3 undisputed payments on this account.
    if dev is None:
        device_old_enough: bool | None = None
    elif dev["first_seen_on_account"] is None:
        device_old_enough = False
    else:
        device_old_enough = (auth_at - _parse_dt(dev["first_seen_on_account"])) >= WINDOW_30D

    c2 = _kleene_and(device_old_enough, device_undisputed_ok)

    return {
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "M1": m1,
        "M2": m2,
        "M3": m3,
        "M4": m4,
        "C1": c1,
        "C2": c2,
    }


def _matches_rule_2(facts: dict[str, bool | None]) -> bool:
    return facts["S3"] is True and facts["C1"] is False


def _matches_rule_3(facts: dict[str, bool | None]) -> bool:
    return (
        (facts["S1"] is True or facts["S2"] is True)
        and any(facts[m] is True for m in SUPPORTING_RISKS)
        and facts["C1"] is False
    )


def _matches_rule_4(facts: dict[str, bool | None]) -> bool:
    return facts["C1"] is True and all(facts[s] is False for s in STRONG_RISKS)


def _matches_rule_5(facts: dict[str, bool | None]) -> bool:
    return (
        facts["C2"] is True
        and all(facts[s] is False for s in STRONG_RISKS)
        and all(facts[m] is not None for m in SUPPORTING_RISKS)
        and sum(facts[m] is True for m in SUPPORTING_RISKS) <= 1
    )


def _could_satisfy_decisive_rule(facts: dict[str, bool | None]) -> bool:
    """True if some assignment of unknown facts triggers rule 2, 3, 4, or 5."""
    unknown_keys = [k for k in FACT_CODES if facts[k] is None]
    if not unknown_keys:
        return False

    for values in product((False, True), repeat=len(unknown_keys)):
        candidate = dict(facts)
        for key, val in zip(unknown_keys, values):
            candidate[key] = val
        if (
            _matches_rule_2(candidate)
            or _matches_rule_3(candidate)
            or _matches_rule_4(candidate)
            or _matches_rule_5(candidate)
        ):
            return True
    return False


def decide(
    amount_usd: float,
    facts: dict[str, bool | None],
) -> tuple[str, str]:
    """Return (decision, reason_code) for the given case_summary and facts."""
    amount = Decimal(str(amount_usd))
    if amount >= OVER_LIMIT_USD:
        return "escalate", "OVER_LIMIT"

    if _matches_rule_2(facts):
        return "decline", "CUSTOMER_DENIED"
    if _matches_rule_3(facts):
        return "decline", "CORROBORATED_RISK"
    if _matches_rule_4(facts):
        return "approve", "CUSTOMER_CONFIRMED"
    if _matches_rule_5(facts):
        return "approve", "ESTABLISHED_PATTERN"

    if facts["C1"] is True and any(facts[s] is True for s in STRONG_RISKS):
        return "escalate", "CONFLICTING_EVIDENCE"
    if _could_satisfy_decisive_rule(facts):
        return "escalate", "INSUFFICIENT_EVIDENCE"
    if (
        (facts["S1"] is True or facts["S2"] is True)
        and all(facts[m] is False for m in SUPPORTING_RISKS)
    ):
        return "escalate", "UNSUPPORTED_RISK"
    return "escalate", "NOT_CLEARED"


def unknown_facts(facts: dict[str, bool | None]) -> list[str]:
    return [code for code in FACT_CODES if facts[code] is None]


def conflicting_facts(facts: dict[str, bool | None]) -> list[str]:
    if facts["C1"] is True:
        true_strong = [s for s in STRONG_RISKS if facts[s] is True]
        if true_strong:
            return ["C1", *true_strong]
    return []


def label_records(
    case_summary: dict[str, Any],
    tool_results: dict[str, Any],
    note_meanings: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute facts, decision, and reason_code from finished (or partial) records."""
    facts = derive_facts(case_summary, tool_results, note_meanings)
    decision, reason_code = decide(case_summary["amount_usd"], facts)
    return {
        "facts": facts,
        "decision": decision,
        "reason_code": reason_code,
    }


def label_case(case: dict[str, Any]) -> dict[str, Any]:
    """Convenience wrapper accepting a full case object."""
    note_meanings = case.get("hidden", {}).get("note_meanings")
    return label_records(case["case_summary"], case["tool_results"], note_meanings)


def assert_matches_intended(
    computed_facts: dict[str, bool | None],
    intended_facts: dict[str, bool | None],
) -> None:
    """Stop with an error if computed facts differ from a pattern's intended facts."""
    mismatches = {
        code: {"intended": intended_facts.get(code), "computed": computed_facts.get(code)}
        for code in FACT_CODES
        if computed_facts.get(code) != intended_facts.get(code)
    }
    if mismatches:
        raise ValueError(f"Computed facts differ from intended facts: {mismatches}")
