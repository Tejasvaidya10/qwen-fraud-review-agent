"""Turns a finished case into the conversation the model learns from.

After each result the facts are worked out again by label.py from only what has been
returned so far. The policy itself is not repeated here: whether a tool is still worth
calling is found by asking label.decide what each possible answer would lead to.
"""

from functools import lru_cache
from itertools import product

from data_gen import config as c
from data_gen.notes import explain
from data_gen.records import parse
from evaluator.contract import as_text, prompt
from evaluator.policy import with_facts

# The facts named by the rule behind each reason code.
DECIDING = {
    "CUSTOMER_CONFIRMED": ("C1", *c.STRONG),
    "ESTABLISHED_PATTERN": ("C2", *c.STRONG, *c.SUPPORTING),
    "CUSTOMER_DENIED": ("S3", "C1"),
    "CORROBORATED_RISK": (*c.STRONG, *c.SUPPORTING, "C1"),
    "OVER_LIMIT": (),
    "CONFLICTING_EVIDENCE": ("C1", *c.STRONG),
    "INSUFFICIENT_EVIDENCE": c.FACTS,
    "UNSUPPORTED_RISK": (*c.STRONG, *c.SUPPORTING),
    "NOT_CLEARED": c.FACTS,
}
# Where only the facts that turned out true matter, not the ones that are false.
ONLY_TRUE = {"CORROBORATED_RISK", "CONFLICTING_EVIDENCE"}


class Outcomes:
    """Remembers what label.decide says, because the same questions come up in every case."""

    def __init__(self, label):
        self.label = label
        self.decide = lru_cache(maxsize=None)(self._decide)
        self.changes = lru_cache(maxsize=None)(self._changes)

    def _decide(self, over_limit, values):
        amount = c.AMOUNT_LIMIT if over_limit else c.MIN_AMOUNT
        return tuple(self.label.decide(amount, dict(zip(c.FACTS, values))))

    def _changes(self, over_limit, options, moving):
        """Can the facts in `moving` change the outcome, for some value of the other open facts?"""
        seen = {}
        for values in product(*options):
            fixed = tuple(v for f, v in zip(c.FACTS, values) if f not in moving)
            result = self.decide(over_limit, values)
            if seen.setdefault(fixed, result) != result:
                return True
        return False


class Investigation:
    """What is known part-way through a case."""

    def __init__(self, case, outcomes):
        self.case, self.label, self.outcomes = case, outcomes.label, outcomes
        self.amount = case["case_summary"]["amount_usd"]
        self.over_limit = self.amount >= c.AMOUNT_LIMIT
        self.results, self.attempts = {}, dict.fromkeys(c.TOOLS, 0)

    def outcome(self, values):
        return self.outcomes.decide(self.over_limit, values)

    def facts(self):
        return self.label.derive_facts(self.case["case_summary"], self.results, self.case["hidden"]["note_meanings"])

    def pending(self, tool):
        """Not called yet, or failed once and due a retry."""
        return self.attempts[tool] == 0 or ("error" in self.results[tool] and self.attempts[tool] < 2)

    def stale(self, tool):
        age = parse(self.case["case_summary"]["authorized_at"]) - parse(self.results[tool]["as_of"])
        return age.total_seconds() > c.STALE_HOURS * 3600

    def usable(self, tool):
        return tool in self.results and "error" not in self.results[tool] and not self.stale(tool)

    def lost(self, tool):
        return not self.pending(tool) and not self.usable(tool)

    def open(self, fact):
        """Could a call that is still possible say something about this unknown fact?"""
        if fact == "M4" and self.lost(c.DEVICE):
            return False                   # nothing else gives the IP country
        return any(self.pending(t) for t in c.TOOLS if t in c.SOURCES[fact])

    def useful(self):
        """Tools whose result could still change the decision or the reason code."""
        facts = self.facts()
        # None stays an option, because the call can fail.
        options = tuple((None, True, False) if facts[f] is None and self.open(f) else (facts[f],) for f in c.FACTS)
        return [t for t in c.TOOLS if self.pending(t) and self.outcomes.changes(
            self.over_limit, options, frozenset(f for f in c.FACTS if t in c.SOURCES[f]))]

    def call(self, tool):
        response = self.case["tool_results"][tool][self.attempts[tool]]
        self.attempts[tool] += 1
        self.results[tool] = response
        return response


def unknown_that_matter(state, facts):
    """Unknown facts the outcome depends on, including ones a rule only needs to be known."""
    options = [(True, False) if facts[f] is None else (facts[f],) for f in c.FACTS]
    out = []
    for i, fact in enumerate(c.FACTS):
        if facts[fact] is None:
            for values in product(*options):
                if len({state.outcome(values[:i] + (v,) + values[i + 1:]) for v in (True, False, None)}) > 1:
                    out.append(fact)
                    break
    return out


def cited(state, facts, code, unknown):
    """Evidence IDs behind the deciding facts, in the order they were seen.

    A record that leaves an unknown fact open counts too. For example, a recent profile
    change matters when the device record that would settle S2 is missing.
    """
    deciding = [f for f in DECIDING[code] if facts[f] is not None
                and (facts[f] or f == "C1" or code not in ONLY_TRUE)]
    meanings, ids = state.case["hidden"]["note_meanings"], []
    kinds = {"S3": "verified_denial", "C1": "verified_confirmation", "M4": "travel_confirmed"}
    wanted_notes = {kinds[f] for f in deciding if f in kinds}
    wanted_tools = {t for f in (*deciding, *unknown) for t in c.SOURCES[f]}
    for tool, response in state.results.items():
        if tool not in wanted_tools or not state.usable(tool):
            continue
        if tool == c.NOTES:
            ids += [n["evidence_id"] for n in response["notes"] if meanings[n["evidence_id"]] in wanted_notes]
        else:
            ids.append(response["evidence_id"])
    if not ids:
        # Nothing usable came back, so point to the records that were too old.
        for response in state.results.values():
            ids += [response["evidence_id"]] if "evidence_id" in response else [n["evidence_id"] for n in response.get("notes", [])]
    return ids


def recommend(rng, state, templates):
    facts = state.facts()
    decision, code = state.label.decide(state.amount, facts)
    # Leave out facts whose tools were never tried, since nothing showed they can't be settled.
    unknown = [f for f in unknown_that_matter(state, facts) if not state.open(f)] if code == "INSUFFICIENT_EVIDENCE" else []
    unusable = [t for t in c.TOOLS if state.lost(t) and any(t in c.SOURCES[f] for f in unknown)]
    return {
        "note_facts": {f: facts[f] for f in ("S3", "C1", "M4")},
        "decision": decision,
        "reason_code": code,
        "evidence_ids": cited(state, facts, code, unknown),
        "unknown_facts": unknown,
        "conflicting_facts": [f for f in (*c.STRONG, "C1") if facts[f]] if code == "CONFLICTING_EVIDENCE" else [],
        "explanation": explain(rng, templates, code, facts, state.amount, unusable, unknown),
    }


def trace(rng, case, outcomes, templates, held_out=False) -> dict:
    summary = case["case_summary"]
    messages = [{"role": "system", "content": prompt()[0]}, {"role": "user", "content": as_text(summary)}]
    state, retry = Investigation(case, outcomes), None
    while useful := state.useful():
        tool = retry if retry in useful else rng.choice(useful)
        response = state.call(tool)
        retry = tool if "error" in response else None
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": tool, "arguments": {"case_id": summary["case_id"]}}}]})
        messages.append({"role": "tool", "name": tool, "content": as_text(with_facts(summary, state.results, response))})
    final = recommend(rng, state, templates)
    if (final["decision"], final["reason_code"]) != (case["hidden"]["decision"], case["hidden"]["reason_code"]):
        raise ValueError(f"{summary['case_id']}: the trace ends in {final['reason_code']}, "
                         f"but the full records give {case['hidden']['reason_code']}")
    messages.append({"role": "assistant", "content": as_text(final)})
    row = {"case_id": summary["case_id"], "messages": messages}
    return {**row, "split": "eval"} if held_out else row
