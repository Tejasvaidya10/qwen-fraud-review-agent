"""Adds examples of the service's second look to the training traces, and practises the usual order of calls.

    python -m data_gen.second_looks train.jsonl traces.jsonl out/

`train.jsonl` and `traces.jsonl` come from data_gen.next_round. The cases stay the same. Each investigation is
written again, mostly in the order the model itself uses, and some cases get an extra row in which:

- a first answer came too early, the service sends it back, and the missing record is fetched; or
- every record is there, but the first answer cites or reads them wrongly, and only the answer is corrected.

Some cases with a payment from another country are also investigated a second time with the account record first.
In the usual order the model rarely sees such an account together with a note that confirms the trip.

The first answer in those rows is a mistake made on purpose. Every message before the second look is marked
"train": false, so the model sees it but does not learn to write it.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from agent import checks
from agent.loop import SECOND_LOOK
from data_gen import config as c
from data_gen import label as tejas_label
from data_gen.make import save
from data_gen.next_round import load
from data_gen.notes import Templates, explain
from data_gen.traces import Investigation, Outcomes, cited, recommend
from evaluator.contract import as_text, prompt
from evaluator.policy import record_facts, with_facts

SEED = 20270101
USUAL = (c.HISTORY, c.DEVICE, c.NOTES, c.ACCOUNT)  # the order main-3 nearly always follows
USUAL_SHARE = 0.7
ACCOUNT_FIRST = (c.ACCOUNT, c.HISTORY, c.DEVICE, c.NOTES)
NO_TRIP = 60  # second investigations without a confirmed trip, next to all of those with one
MISSING_ACCOUNT, MISSING_OTHER, WRONG_CITATION, WRONG_READING = 200, 50, 60, 140


class Conversation:
    """A case being investigated, and the messages so far."""

    def __init__(self, case, outcomes):
        self.state, self.case_id = Investigation(case, outcomes), case["case_summary"]["case_id"]
        self.summary, self.retry = case["case_summary"], None
        self.messages = [{"role": "system", "content": prompt()[0]}, {"role": "user", "content": as_text(self.summary)}]

    def next_tool(self, rng, usual):
        useful = self.state.useful()
        if not useful or self.retry in useful:
            return self.retry if useful else None
        return next(t for t in USUAL if t in useful) if usual else rng.choice(useful)

    def call(self, tool):
        response = self.state.call(tool)
        self.retry = tool if "error" in response else None
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": tool, "arguments": {"case_id": self.case_id}}}]})
        self.messages.append({"role": "tool", "name": tool, "content": as_text(
            with_facts(self.summary, self.state.results, response))})

    def finish(self, rng, templates, usual):
        """Make every call that is still useful, then give the right answer."""
        while tool := self.next_tool(rng, usual):
            self.call(tool)
        final = recommend(rng, self.state, templates)
        self.messages.append({"role": "assistant", "content": as_text(final)})
        return final

    def send_back(self, answer):
        self.messages.append({"role": "assistant", "content": as_text(answer)})
        for message in self.messages:
            if message["role"] == "assistant":
                message["train"] = False
        self.messages.append({"role": "user", "content": SECOND_LOOK})

    def fails_check(self, answer):
        """Would the service send this answer back?"""
        plain = {k: v for k, v in answer.items() if k != "note_facts"}
        results = self.state.results
        seen = {r["evidence_id"] for r in results.values() if "evidence_id" in r}
        seen |= {n["evidence_id"] for r in results.values() for n in r.get("notes", [])}
        return bool(checks.problems(plain, self.summary, results, seen))


def rare_moment(facts):
    """A fraud-linked device with nothing to support it yet. main-3 stopped here without the account record."""
    return facts["S1"] and not any(facts[f] for f in ("M1", "M2", "M3"))


def looks_established(facts):
    """A known device, nothing strong and at most one risk. main-3 wrongly stopped at about half of these."""
    return facts["C2"] and not facts["S1"] and sum(facts[f] is True for f in ("M1", "M2", "M3")) <= 1


def ordinary(rng, case, outcomes, templates):
    """One investigation, in the usual order for most cases.

    Two moments are always practised, once the other three records are in: the rare one, which needs the account
    record, and an established device that does not need it. The second keeps stopping as familiar as looking.
    """
    probe, usual = Conversation(case, outcomes), rng.random() < USUAL_SHARE
    while tool := probe.next_tool(rng, usual=True):
        if tool == c.ACCOUNT and set(probe.state.results) == set(USUAL[:3]) and rare_moment(probe.state.facts()):
            usual = True
        probe.call(tool)
    if set(probe.state.results) == set(USUAL[:3]) and looks_established(probe.state.facts()):
        usual = True
    talk = Conversation(case, outcomes)
    talk.finish(rng, templates, usual)
    return {"case_id": talk.case_id, "messages": talk.messages}


def abroad_again(rng, cases, outcomes, templates):
    """A second investigation, account first, of cases where the payment and the account differ in country."""
    trips, others = [], []
    for case in cases:
        talk = Conversation(case, outcomes)
        while useful := talk.state.useful():
            talk.call(talk.retry if talk.retry in useful else next(t for t in ACCOUNT_FIRST if t in useful))
        results = talk.state.results
        if not record_facts(talk.summary, results)["ip_country_differs"]:
            continue
        settled = not talk.state.facts()["M4"] and talk.state.usable(c.NOTES)
        talk.messages.append({"role": "assistant", "content": as_text(recommend(rng, talk.state, templates))})
        (trips if settled else others).append({"case_id": talk.case_id, "again": True, "messages": talk.messages})
    return trips + rng.sample(others, min(NO_TRIP, len(others)))


def released_answer(rng, talk, facts, templates):
    """An approve or decline that would follow if `facts` were true, or None."""
    state = talk.state
    decision, code = state.label.decide(state.amount, facts)
    if decision == "escalate":
        return None
    return {"note_facts": {f: facts[f] for f in ("S3", "C1", "M4")}, "decision": decision, "reason_code": code,
            "evidence_ids": cited(state, facts, code, []), "unknown_facts": [], "conflicting_facts": [],
            "explanation": explain(rng, templates, code, facts, state.amount, [], [])}


def came_too_early(rng, case, outcomes, templates, tool_wanted):
    """Stop just before a useful call to `tool_wanted`, with the open facts taken as harmless, or one of them as a risk."""
    talk = Conversation(case, outcomes)
    while tool := talk.next_tool(rng, usual=True):
        # The account comes last in the usual order. For the others, stop before whichever one is wanted.
        if tool == tool_wanted and talk.retry is None:
            facts = talk.state.facts()
            for risk in (None, "S2", "M4"):
                early = released_answer(rng, talk, {f: f == risk if v is None else v for f, v in facts.items()}, templates)
                if early and talk.fails_check(early):
                    early["note_facts"] = {f: facts[f] for f in early["note_facts"]}
                    talk.send_back(early)
                    talk.finish(rng, templates, usual=True)
                    return talk.messages
        talk.call(tool)
    return None


def cites_wrongly(rng, case, outcomes, templates):
    """The right approve or decline, but a record it depends on is not cited."""
    talk = Conversation(case, outcomes)
    final = talk.finish(rng, templates, usual=True)
    talk.messages.pop()
    for leave_out in rng.sample(final["evidence_ids"], len(final["evidence_ids"])):
        early = final | {"evidence_ids": [e for e in final["evidence_ids"] if e != leave_out]}
        if final["decision"] != "escalate" and early["evidence_ids"] and talk.fails_check(early):
            talk.send_back(early)
            talk.finish(rng, templates, usual=True)
            return talk.messages
    return None


def reads_wrongly(rng, case, outcomes, templates):
    """Every record is there, but one or two facts are read wrongly, so a payment is approved or declined."""
    talk = Conversation(case, outcomes)
    final = talk.finish(rng, templates, usual=True)
    talk.messages.pop()
    facts = talk.state.facts()
    known = [f for f in c.FACTS if facts[f] is not None]
    tries = [(f,) for f in rng.sample(known, len(known))] + [tuple(rng.sample(known, 2)) for _ in range(12) if len(known) > 1]
    for flip in tries:
        early = released_answer(rng, talk, facts | {f: not facts[f] for f in flip}, templates)
        if early and early["evidence_ids"] and early["decision"] != final["decision"] and talk.fails_check(early):
            talk.send_back(early)
            talk.finish(rng, templates, usual=True)
            return talk.messages
    return None


def second_looks(rng, cases, outcomes, templates):
    """Extra rows. A case is used for one of them at most."""
    pool = [x for x in cases if x["case_summary"]["amount_usd"] < c.AMOUNT_LIMIT]
    rng.shuffle(pool)
    rows, used = [], set()

    def add(kind, count, make):
        """Take answers of each kind evenly, so the right ending can't be guessed from the message alone."""
        found = {}
        for case in pool:
            if case["case_summary"]["case_id"] not in used and (messages := make(case)):
                found.setdefault(json.loads(messages[-1]["content"])["decision"], []).append((case, messages))
        taken = 0
        while taken < count and any(found.values()):
            for group in found.values():
                if group and taken < count:
                    case, messages = group.pop()
                    used.add(case["case_summary"]["case_id"])
                    rows.append({"case_id": case["case_summary"]["case_id"], "second_look": kind, "messages": messages})
                    taken += 1

    add("missing_account", MISSING_ACCOUNT, lambda x: came_too_early(rng, x, outcomes, templates, c.ACCOUNT))
    for tool in (c.NOTES, c.DEVICE):
        add("missing_other", MISSING_OTHER // 2, lambda x: came_too_early(rng, x, outcomes, templates, tool))
    add("wrong_citation", WRONG_CITATION, lambda x: cites_wrongly(rng, x, outcomes, templates))
    add("wrong_reading", WRONG_READING, lambda x: reads_wrongly(rng, x, outcomes, templates))
    return rows


def calls(row):
    return [m["tool_calls"] for m in row["messages"] if m.get("tool_calls")]


def build(cases, old_rows, label=tejas_label, templates=None):
    """Return all rows: investigations, second looks, then the note questions and held-out rows unchanged."""
    templates, outcomes = templates or Templates(), Outcomes(label)
    rng = random.Random(f"second-looks-{SEED}")
    rows = [ordinary(rng, x, outcomes, templates) for x in cases] + second_looks(rng, cases, outcomes, templates)
    first = {r["case_id"]: calls(r) for r in rows if "second_look" not in r}
    rows += [r for r in abroad_again(rng, cases, outcomes, templates) if calls(r) != first[r["case_id"]]]
    return rows + [r for r in old_rows if r.get("task") or r.get("split") == "eval"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if (args.out / "traces.jsonl").exists():
        parser.error(f"{args.out} already has traces.jsonl")
    rows = build(load(args.cases), load(args.traces))
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "traces.jsonl", rows)
    print(dict(Counter(r.get("second_look") or ("again" if "again" in r else r.get("task")) or r.get("split") or "investigation" for r in rows)))


if __name__ == "__main__":
    main()
