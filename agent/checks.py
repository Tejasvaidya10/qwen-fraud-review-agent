"""Checks a recommendation must pass before the service hands it on.

These use only records the tools returned in this review. They cannot read
free text, so they ask whether a note *could* say what the model claims.
"""

from itertools import product

from jsonschema import Draft202012Validator

from evaluator import policy
from evaluator.contract import note_reading, schemas

SPEC = schemas()
SCHEMA = Draft202012Validator(SPEC["recommendation"])
READING = Draft202012Validator(note_reading()[1])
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


def payment_notes(summary: dict, results: dict) -> list[dict]:
    """The staff notes about this payment, which are the only ones that can hold a verified statement."""
    notes = policy.usable(results.get(policy.NOTES), policy.when(summary["authorized_at"]))
    return [n for n in notes["notes"] if n["author_role"] == "staff" and n["payment_id"] == summary["payment_id"]] if notes else []


def verified_statement(text: str, reading: dict | None) -> str | None:
    """made_it or did_not_make_it, if the reading quotes an identity check that is really in the note."""
    quote = " ".join((reading["identity_check"] or "").split())
    if not quote or quote.lower() not in " ".join(text.split()).lower():
        return None
    return reading["customer_says"]


def reading_problems(recommendation: dict, summary: dict, results: dict, readings: dict) -> list[str]:
    """Why the separate readings of the notes do not back an approve or decline that passed `problems`."""
    notes = payment_notes(summary, results)
    if not notes:
        return []
    if not all(READING.is_valid(readings.get(n["evidence_id"])) for n in notes):
        return ["note_reading_unusable"]
    said = {verified_statement(n["text"], readings[n["evidence_id"]]) for n in notes}
    agreed = _supported(recommendation, summary, results, [("did_not_make_it" in said, "made_it" in said)])
    return [] if agreed else ["note_reading_disagrees"]


def missing_records(summary: dict, results: dict, attempts: dict, note_facts: object, readings: dict) -> list[str]:
    """Tools that could still change the outcome, given what this review has seen.

    What the notes say comes from the separate readings if there are any, or else from what the model wrote.
    """
    said = note_facts if isinstance(note_facts, dict) else {}
    facts = policy.derive_facts(summary, results, {})
    if policy.usable(results.get(policy.NOTES), policy.when(summary["authorized_at"])):
        denied, confirmed = said.get("S3") is True, said.get("C1") is True
        if readings:
            found = {verified_statement(n["text"], readings[n["evidence_id"]])
                     for n in payment_notes(summary, results) if READING.is_valid(readings.get(n["evidence_id"]))}
            denied, confirmed = "did_not_make_it" in found, "made_it" in found
        facts |= {"S3": denied, "C1": confirmed}
        if facts["M4"] is None and said.get("M4") is False:
            facts["M4"] = False  # a note confirms the travel, so the account's country no longer matters
    useful = policy.useful_tools(summary, facts, results, attempts)
    return [t for t in policy.TOOLS if t in useful]


EVERY_READING = tuple(product((False, True), repeat=2))


def _supported(recommendation, summary, results, statements=EVERY_READING):
    """`statements` holds the possible (S3, C1) pairs."""
    cited = set(recommendation["evidence_ids"])
    cited_tools = {t for t, r in results.items() if r.get("evidence_id") in cited}
    notes = policy.usable(results.get(policy.NOTES), policy.when(summary["authorized_at"]))
    staff = [n for n in notes["notes"] if n["author_role"] == "staff"] if notes else []
    own = [n["evidence_id"] for n in staff if n["payment_id"] == summary["payment_id"]]
    general = [n["evidence_id"] for n in staff if n["payment_id"] is None]
    wanted = recommendation["decision"], recommendation["reason_code"]

    for travel, (denied, confirmed) in product((False, True), statements):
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
