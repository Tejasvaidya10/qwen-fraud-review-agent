"""Rules baseline: investigate one case and recommend an action.

This module gets the case summary and a function that calls a tool. It has no
other input, so it cannot see labels or hidden outcomes. It is written
separately from evaluator/, which checks the labels, and must not import it.

Facts are True, False or None (unknown). Their codes are defined in
contract/prompt_text.json.
"""

from datetime import datetime, timedelta
from functools import lru_cache
from itertools import product

HISTORY, DEVICE = "get_account_history", "get_device_signals"
ACCOUNT, NOTES = "get_account_details", "get_case_notes"

FACTS = ("S1", "S2", "S3", "M1", "M2", "M3", "M4", "C1", "C2")
STRONG, SUPPORTING = FACTS[:3], FACTS[3:7]
SOURCES = {
    "S1": {DEVICE}, "S2": {ACCOUNT, DEVICE}, "S3": {NOTES},
    "M1": {HISTORY}, "M2": {HISTORY}, "M3": {DEVICE}, "M4": {DEVICE, ACCOUNT, NOTES},
    "C1": {NOTES}, "C2": {DEVICE, HISTORY},
}
# Notes first, because a verified denial settles the case in one call.
CALL_ORDER = (NOTES, DEVICE, ACCOUNT, HISTORY)
MAX_ATTEMPTS = 2

AMOUNT_LIMIT = 5000
FRESH = timedelta(hours=24)
CHARGEBACK_WINDOW = timedelta(days=90)
CHANGE_WINDOW = timedelta(hours=72)
PAYMENT_WINDOW = timedelta(days=90)
ESTABLISHED_AGE = timedelta(days=30)


def _cents(amount_usd):
    return round(amount_usd * 100)


def _both(a, b):
    if a is False or b is False:
        return False
    return None if a is None or b is None else True


def _age(stamp, paid):
    return paid - datetime.fromisoformat(stamp)


def _in_window(stamp, paid, window):
    return timedelta(0) <= _age(stamp, paid) <= window


class Evidence:
    """Facts worked out from the tool results returned so far."""

    def __init__(self, summary, results, reader):
        self.summary, self.results, self.reader = summary, results, reader
        self.paid = datetime.fromisoformat(summary["authorized_at"])
        self.facts = dict.fromkeys(FACTS)
        self.cited_notes = {"S3": [], "C1": [], "M4": []}
        self._notes()
        self._records()

    def usable(self, tool):
        """The tool's result, or None if it is missing, failed or stale."""
        result = self.results.get(tool)
        if result is None or "error" in result or _age(result["as_of"], self.paid) > FRESH:
            return None
        return result

    def _notes(self):
        self.travel = None
        result = self.usable(NOTES)
        if result is None:
            return
        staff = [n for n in result["notes"] if n["author_role"] == "staff"]
        about_payment = [n for n in staff if n["payment_id"] == self.summary["payment_id"]]
        about_case = [n for n in staff if n["payment_id"] in (self.summary["payment_id"], None)]
        if self.reader is None:
            # Unread notes leave their facts unknown. No staff note at all settles them.
            self.facts["S3"] = self.facts["C1"] = None if about_payment else False
            self.travel = None if about_case else False
            return
        said = [self.reader.customer_statement(n["text"], self.summary["payment_id"]) for n in about_payment]
        self.facts["S3"], self.facts["C1"] = "denied" in said, "confirmed" in said
        self.cited_notes["S3"] = self.cited_notes["C1"] = [n["evidence_id"] for n in about_payment]
        device = self.usable(DEVICE)
        if device:
            travel = [n["evidence_id"] for n in about_case if self.reader.confirms_travel(
                n["text"], n["written_at"], device["ip_country"], self.paid)]
            self.travel, self.cited_notes["M4"] = bool(travel), travel

    def _records(self):
        f, paid = self.facts, self.paid
        history, device, account = map(self.usable, (HISTORY, DEVICE, ACCOUNT))
        new_device = old_device = changed = often_used = None
        if device:
            first_seen = device["first_seen_on_account"]
            device_age = _age(first_seen, paid) if first_seen else timedelta(0)
            new_device, old_device = device_age <= CHANGE_WINDOW, device_age >= ESTABLISHED_AGE
            charged_back = {
                a["account_id"] for a in device["linked_accounts"]
                if a["account_id"] != self.summary["account_id"] and a["last_fraud_chargeback_at"]
                and _in_window(a["last_fraud_chargeback_at"], paid, CHARGEBACK_WINDOW)
            }
            f["S1"] = len(charged_back) >= 2
            f["M3"] = device["attempts_last_hour"] >= 4
            abroad = None if account is None else device["ip_country"] != account["account_country"]
            if abroad is False or self.travel:
                f["M4"] = False
            elif abroad and self.travel is False:
                f["M4"] = True
        if account:
            changed = any(c["field"] in ("password", "email", "phone")
                          and _in_window(c["changed_at"], paid, CHANGE_WINDOW)
                          for c in account["profile_changes"])
        if history:
            undisputed = [p for p in history["payments"] if p["dispute_status"] == "none"]
            recent = [p["amount_usd"] for p in undisputed if _in_window(p["paid_at"], paid, PAYMENT_WINDOW)]
            if recent:
                f["M1"] = _cents(self.summary["amount_usd"]) > 3 * _cents(max(recent))
            f["M2"] = self.summary["shipping_address_id"] not in {p["shipping_address_id"] for p in undisputed}
            often_used = sum(p["device_id"] == self.summary["device_id"] for p in undisputed) >= 3
        f["S2"] = _both(changed, new_device)
        f["C2"] = _both(old_device, often_used)

    def ids_for(self, facts):
        """Evidence IDs of the records that made these facts true or false."""
        ids = set()
        for fact in facts:
            if self.facts[fact] is None:
                continue
            ids.update(self.cited_notes.get(fact, ()))
            ids.update(r["evidence_id"] for t in SOURCES[fact] - {NOTES} if (r := self.usable(t)))
        return sorted(ids)


def _settled(f):
    """The approve or decline rule that applies to these facts, if any."""
    strong, supporting = [f[k] for k in STRONG], [f[k] for k in SUPPORTING]
    if f["C1"] is False:
        if f["S3"]:
            return "decline", "CUSTOMER_DENIED"
        if (f["S1"] or f["S2"]) and any(supporting):
            return "decline", "CORROBORATED_RISK"
    if any(s is not False for s in strong):
        return None
    if f["C1"]:
        return "approve", "CUSTOMER_CONFIRMED"
    if f["C2"] and None not in supporting and sum(supporting) <= 1:
        return "approve", "ESTABLISHED_PATTERN"
    return None


@lru_cache(maxsize=None)
def _could_settle(values):
    """Whether some way of filling in the unknown facts leads to approve or decline."""
    if _settled(dict(zip(FACTS, values))):
        return True
    if None not in values:
        return False
    i = values.index(None)
    return any(_could_settle(values[:i] + (guess,) + values[i + 1:]) for guess in (True, False))


@lru_cache(maxsize=None)
def _decide(values):
    f = dict(zip(FACTS, values))
    if settled := _settled(f):
        return settled
    if f["C1"] and any(f[k] for k in STRONG):
        return "escalate", "CONFLICTING_EVIDENCE"
    if _could_settle(values):
        return "escalate", "INSUFFICIENT_EVIDENCE"
    if f["S1"] or f["S2"]:
        return "escalate", "UNSUPPORTED_RISK"
    return "escalate", "NOT_CLEARED"


def decide(facts):
    return _decide(tuple(facts[k] for k in FACTS))


@lru_cache(maxsize=None)
def _can_change(values, open_facts):
    options = [(True, False, None) if k in open_facts else (v,) for k, v in zip(FACTS, values)]
    return any(_decide(filled) != _decide(values) for filled in product(*options))


def next_tool(evidence):
    """The next tool worth calling, or None when no result could change the outcome."""
    waiting = [t for t in CALL_ORDER if t not in evidence.results]
    open_facts = {k for k in FACTS if evidence.facts[k] is None and SOURCES[k] & set(waiting)}
    if DEVICE not in waiting and evidence.usable(DEVICE) is None:
        open_facts.discard("M4")  # without the IP country, nothing else can settle it
    if not _can_change(tuple(evidence.facts[k] for k in FACTS), frozenset(open_facts)):
        return None
    return next(t for t in waiting if any(t in SOURCES[k] for k in open_facts))


def _deciding_facts(reason, facts):
    true = [k for k in FACTS if facts[k]]
    return {
        "OVER_LIMIT": [],
        "CUSTOMER_DENIED": ["S3", "C1"],
        "CORROBORATED_RISK": [k for k in true if k not in ("S3", "C2")] + ["C1"],
        "CUSTOMER_CONFIRMED": [*STRONG, "C1"],
        "CONFLICTING_EVIDENCE": [k for k in true if k in (*STRONG, "C1")],
        "UNSUPPORTED_RISK": [k for k in true if k in STRONG] + [*SUPPORTING, "C1"],
    }.get(reason, FACTS)


def investigate(summary, call_tool, reader=None):
    """Call tools until the outcome is settled, then return a recommendation.

    call_tool(name) returns a tool result or a tool error. reader reads note
    text (see notes.py). With no reader, note text is never looked at.
    """
    results = {}
    evidence = Evidence(summary, results, reader)
    decision, reason = "escalate", "OVER_LIMIT"
    if summary["amount_usd"] < AMOUNT_LIMIT:
        while tool := next_tool(evidence):
            for _ in range(MAX_ATTEMPTS):
                results[tool] = call_tool(tool)
                if "error" not in results[tool]:
                    break
            evidence = Evidence(summary, results, reader)
        decision, reason = decide(evidence.facts)
    facts = evidence.facts
    true, unknown = ([k for k in FACTS if facts[k] is v] for v in (True, None))
    return {
        "decision": decision,
        "reason_code": reason,
        "evidence_ids": evidence.ids_for(_deciding_facts(reason, facts)),
        "unknown_facts": unknown,
        "conflicting_facts": [k for k in true if k in (*STRONG, "C1")] if reason == "CONFLICTING_EVIDENCE" else [],
        "explanation": f"Rules matched {reason}. True: {', '.join(true) or 'none'}. "
                       f"Unknown: {', '.join(unknown) or 'none'}.",
    }
