"""Derive facts, decision and reason code from a case's records.

Implements the review rules stated in contract/prompt_text.json. Written separately from the data
generator's own labeler, so that a disagreement between the two shows a bug.
Facts are True, False or None (unknown).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from functools import lru_cache
from itertools import product

HISTORY, DEVICE = "get_account_history", "get_device_signals"
ACCOUNT, NOTES = "get_account_details", "get_case_notes"
TOOLS = (HISTORY, DEVICE, ACCOUNT, NOTES)
FACTS = ("S1", "S2", "S3", "M1", "M2", "M3", "M4", "C1", "C2")
FACT_TOOLS = {
    "S1": {DEVICE}, "S2": {ACCOUNT, DEVICE}, "S3": {NOTES},
    "M1": {HISTORY}, "M2": {HISTORY}, "M3": {DEVICE}, "M4": {DEVICE, ACCOUNT, NOTES},
    "C1": {NOTES}, "C2": {DEVICE, HISTORY},
}
AMOUNT_LIMIT = 5000
MAX_ATTEMPTS = 2


def when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def cents(amount_usd: float) -> int:
    """Whole cents, so that exactly 3 times an amount never counts as more."""
    return round(amount_usd * 100)


def _and(a, b):
    if a is False or b is False:
        return False
    return None if a is None or b is None else True


def usable(result: dict | None, paid_at: datetime) -> dict | None:
    """The result if it is a success and not stale, otherwise None."""
    if not result or "error" in result:
        return None
    return None if paid_at - when(result["as_of"]) > timedelta(hours=24) else result


def derive_facts(summary: dict, results: dict, note_meanings: dict) -> dict:
    """`results` maps a tool name to its latest response. Omit uncalled tools."""
    paid = when(summary["authorized_at"])
    history, device, account, notes = (usable(results.get(t), paid) for t in TOOLS)

    def within(stamp, **window):
        return timedelta(0) <= paid - when(stamp) <= timedelta(**window)

    f = dict.fromkeys(FACTS)
    travel = None
    if notes:
        staff = [
            note_meanings.get(n["evidence_id"]) for n in notes["notes"]
            if n["author_role"] == "staff" and n["payment_id"] in (summary["payment_id"], None)
        ]
        own = [
            note_meanings.get(n["evidence_id"]) for n in notes["notes"]
            if n["author_role"] == "staff" and n["payment_id"] == summary["payment_id"]
        ]
        f["S3"], f["C1"] = "verified_denial" in own, "verified_confirmation" in own
        travel = "travel_confirmed" in staff
    first_seen = None
    if device:
        first_seen = when(device["first_seen_on_account"]) if device["first_seen_on_account"] else paid
        others = {a["account_id"] for a in device["linked_accounts"]
                  if a["account_id"] != summary["account_id"]
                  and a["last_fraud_chargeback_at"] and within(a["last_fraud_chargeback_at"], days=90)}
        f["S1"] = len(others) >= 2
        f["M3"] = device["attempts_last_hour"] >= 4
        same_country = device["ip_country"] == account["account_country"] if account else None
        if same_country or travel:
            f["M4"] = False
        elif same_country is False and travel is False:
            f["M4"] = True
    changed = None
    if account:
        changed = any(c["field"] in ("password", "email", "phone") and within(c["changed_at"], hours=72)
                      for c in account["profile_changes"])
    f["S2"] = _and(changed, None if first_seen is None else paid - first_seen <= timedelta(hours=72))
    enough = None
    if history:
        good = [p for p in history["payments"] if p["dispute_status"] == "none"]
        recent = [p["amount_usd"] for p in good if within(p["paid_at"], days=90)]
        f["M1"] = cents(summary["amount_usd"]) > 3 * cents(max(recent)) if recent else None
        f["M2"] = all(p["shipping_address_id"] != summary["shipping_address_id"] for p in good)
        enough = sum(p["device_id"] == summary["device_id"] for p in good) >= 3
    f["C2"] = _and(None if first_seen is None else paid - first_seen >= timedelta(days=30), enough)
    return f


def record_facts(summary: dict, results: dict) -> dict:
    """The facts that need no note to be read. M4 also needs one, so only the country is compared."""
    facts = derive_facts(summary, results, {})
    paid = when(summary["authorized_at"])
    device, account = usable(results.get(DEVICE), paid), usable(results.get(ACCOUNT), paid)
    differs = device["ip_country"] != account["account_country"] if device and account else None
    return {k: facts[k] for k in ("S1", "S2", "M1", "M2", "M3", "C2")} | {"ip_country_differs": differs}


def with_facts(summary: dict, results: dict, response: dict) -> dict:
    """A tool response as the model sees it: the record, then what all usable records so far show.

    `results` maps a tool name to its latest response, this one included.
    """
    if "error" in response:
        return response
    current = usable(response, when(summary["authorized_at"])) is not None
    return {**response, "record_facts": {"record_usable": current, **record_facts(summary, results)}}


def _rule(f: dict):
    strong, support = (f["S1"], f["S2"], f["S3"]), (f["M1"], f["M2"], f["M3"], f["M4"])
    if f["S3"] and f["C1"] is False:
        return "decline", "CUSTOMER_DENIED"
    if (f["S1"] or f["S2"]) and any(support) and f["C1"] is False:
        return "decline", "CORROBORATED_RISK"
    if all(s is False for s in strong):
        if f["C1"]:
            return "approve", "CUSTOMER_CONFIRMED"
        if f["C2"] and None not in support and sum(support) <= 1:
            return "approve", "ESTABLISHED_PATTERN"
    return None


@lru_cache(maxsize=None)
def _decide(values: tuple) -> tuple[str, str]:
    f = dict(zip(FACTS, values))
    if hit := _rule(f):
        return hit
    if f["C1"] and (f["S1"] or f["S2"] or f["S3"]):
        return "escalate", "CONFLICTING_EVIDENCE"
    unknown = [k for k in FACTS if f[k] is None]
    if any(_rule({**f, **dict(zip(unknown, fill))}) for fill in product((True, False), repeat=len(unknown))):
        return "escalate", "INSUFFICIENT_EVIDENCE"
    if f["S1"] or f["S2"]:
        return "escalate", "UNSUPPORTED_RISK"
    return "escalate", "NOT_CLEARED"


def decide(amount_usd: float, facts: dict) -> tuple[str, str]:
    if amount_usd >= AMOUNT_LIMIT:
        return "escalate", "OVER_LIMIT"
    return _decide(tuple(facts[k] for k in FACTS))


def useful_tools(summary: dict, facts: dict, results: dict, attempts: dict) -> set[str]:
    """Tools whose result could still change the decision or reason code."""
    if summary["amount_usd"] >= AMOUNT_LIMIT:
        return set()
    open_tools = {t for t in TOOLS
                  if t not in results or ("error" in results[t] and attempts.get(t, 0) < MAX_ATTEMPTS)}
    device_gone = DEVICE not in open_tools and usable(results.get(DEVICE), when(summary["authorized_at"])) is None
    return set(_useful(tuple(facts[k] for k in FACTS), frozenset(open_tools), device_gone))


@lru_cache(maxsize=None)
def _useful(values: tuple, open_tools: frozenset, device_gone: bool) -> frozenset:
    f = dict(zip(FACTS, values))
    movable = [k for k in FACTS if f[k] is None and FACT_TOOLS[k] & open_tools
               and not (k == "M4" and device_gone)]
    base = _decide(values)
    tools = {t for k in movable for t in FACT_TOOLS[k] & open_tools}
    for fill in product((True, False, None), repeat=len(movable)):
        if _decide(tuple({**f, **dict(zip(movable, fill))}[k] for k in FACTS)) != base:
            return frozenset(tools)
    return frozenset()


def final_results(tool_results: dict) -> dict:
    """The response the agent ends up with for each tool: first success, else the last error."""
    out = {}
    for tool, responses in tool_results.items():
        tries = responses[:MAX_ATTEMPTS]
        out[tool] = next((r for r in tries if "error" not in r), tries[-1])
    return out


def evaluate_case(case: dict) -> dict:
    """Facts, decision and reason code with every tool called."""
    facts = derive_facts(case["case_summary"], final_results(case["tool_results"]),
                         case["hidden"]["note_meanings"])
    decision, reason = decide(case["case_summary"]["amount_usd"], facts)
    return {"facts": facts, "decision": decision, "reason_code": reason}
