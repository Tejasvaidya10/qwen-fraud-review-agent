"""Works out the facts, decision and reason code from finished records.

Tejas writes the two functions below from the review policy, without looking at
evaluator/policy.py or patterns.py. The generator compares the result with what
each pattern intended and stops if they differ.

A tool response is a dict from contract/tool_schemas.json: a record, or
{"error": ..., "retryable": ...} if the call failed. Times are ISO 8601 text.
"""


def derive_facts(case_summary: dict, results: dict, note_meanings: dict) -> dict:
    """Return the nine facts as {"S1": True, "S2": None, ...}: True, False, or None for unknown.

    case_summary   the case summary the model sees
    results        {tool name: its latest response}. A tool that has not been called is
                   missing, because traces call this after every step. It never looks ahead.
    note_meanings  {note evidence ID: meaning}. It can list notes that are not in results
                   yet, so only use entries for notes that are.

    S2, M4 and C2 need more than one record. If the records so far already make one of
    them false, return False even when another record is missing.
    """
    raise NotImplementedError


def decide(amount_usd: float, facts: dict) -> tuple[str, str]:
    """Return (decision, reason code), such as ("approve", "ESTABLISHED_PATTERN").

    Must work with any mix of True, False and None in facts.
    """
    raise NotImplementedError
