"""Checks a recommendation must pass before the service hands it on.

These use only records the tools returned in this review. They cannot read
free text, so they ask whether a note *could* say what the model claims.
"""

from itertools import product

from jsonschema import Draft202012Validator

from evaluator import policy
from evaluator.contract import schemas

SPEC = schemas()
SCHEMA = Draft202012Validator(SPEC["recommendation"])
H, D, A = policy.HISTORY, policy.DEVICE, policy.ACCOUNT
STRONG = {"S1": {D}, "S2": {D, A}}
SUPPORTING = {"M1": {H}, "M2": {H}, "M3": {D}, "M4": {D, A}}


def matches_schema(recommendation: object) -> bool:
    return SCHEMA.is_valid(recommendation)


def problems(recommendation: dict, summary: dict, results: dict, seen_ids: set[str]) -> list[str]:
    """Why a schema-valid recommendation must not be used. Empty if it may be."""
    decision, reason = recommendation["decision"], recommendation["reason_code"]
    found = []
    if reason not in SPEC["allowed_reason_codes"][decision]:
        found.append("reason_code_not_allowed_for_decision")
    if not set(recommendation["evidence_ids"]) <= seen_ids:
        found.append("cites_evidence_not_returned")
    # Escalating is always safe, because a person then decides.
    if not found and decision != "escalate" and not _supported(recommendation, summary, results):
        found.append("evidence_does_not_support_decision")
    return found


def _supported(recommendation, summary, results):
    cited = set(recommendation["evidence_ids"])
    cited_tools = {t for t, r in results.items() if r.get("evidence_id") in cited}
    notes = policy.usable(results.get(policy.NOTES), policy.when(summary["authorized_at"]))
    staff = [n for n in notes["notes"] if n["author_role"] == "staff"] if notes else []
    own = [n["evidence_id"] for n in staff if n["payment_id"] == summary["payment_id"]]
    general = [n["evidence_id"] for n in staff if n["payment_id"] is None]
    wanted = recommendation["decision"], recommendation["reason_code"]

    for travel, denied, confirmed in product((False, True), repeat=3):
        if (travel and not own + general) or ((denied or confirmed) and not own):
            continue
        facts = policy.derive_facts(summary, results,
                                    {i: "travel_confirmed" for i in own + general} if travel else {})
        if notes:
            facts |= {"S3": denied, "C1": confirmed}
        if travel and wanted[1] == "ESTABLISHED_PATTERN" and A not in cited_tools and not cited & set(own + general):
            continue  # nothing cited shows the IP country is explained
        if policy.decide(summary["amount_usd"], facts) == wanted and _cites(wanted[1], facts, cited, cited_tools, own):
            return True
    return False


def _cites(reason, facts, cited, cited_tools, own_notes):
    """Whether the records behind the deciding facts are among those cited."""
    if reason in ("CUSTOMER_CONFIRMED", "CUSTOMER_DENIED"):
        return bool(cited & set(own_notes))
    if reason == "ESTABLISHED_PATTERN":
        return {H, D} <= cited_tools
    return all(any(facts[k] and tools <= cited_tools for k, tools in group.items())
               for group in (STRONG, SUPPORTING))
