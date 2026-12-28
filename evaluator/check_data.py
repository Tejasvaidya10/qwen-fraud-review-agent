"""Check generated cases and traces. Prints problems by case ID and changes nothing.

    python -m evaluator.check_data data/

Expects train.jsonl, validation.jsonl, holdout.jsonl and optionally
challenge.jsonl and traces.jsonl. Exit code 1 means errors were found.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from jsonschema import Draft202012Validator

from evaluator import policy
from evaluator.contract import answer_schema, as_text, note_reading, schemas

SPLITS = ("train", "validation", "holdout", "challenge")
JUDGMENT_WORDS = re.compile(r"\b(fraud\w*|declin\w*|approv\w*|escalat\w*|legitimate)\b", re.I)
HIDDEN_KEYS = {"true_outcome", "pattern", "facts", "decision", "reason_code", "group_id",
               "pair_id", "note_meanings", "note_templates", "split"}


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def error(self, where, text):
        self.errors.append(f"{where}: {text}")

    def warn(self, where, text):
        self.warnings.append(f"{where}: {text}")


def problems(schema, value):
    return [f"{'/'.join(map(str, e.path)) or 'top level'} {e.message[:120]}"
            for e in Draft202012Validator(schema).iter_errors(value)]


def notes_of(case):
    for r in case["tool_results"].get(policy.NOTES, []):
        yield from r.get("notes", [])


def normal(text):
    """Collapse numbers and IDs, so fills do not hide a repeated note."""
    return " ".join(re.sub(r"\S*\d\S*", "#", text.lower()).split())


def check_format(case, spec, rep):
    cid = case.get("case_summary", {}).get("case_id", "case without an ID")
    if missing := {"case_summary", "tool_results", "hidden"} - case.keys():
        rep.error(cid, f"missing {sorted(missing)}")
        return False
    bad = problems(spec["case_summary"], case["case_summary"])
    if set(case["tool_results"]) != set(policy.TOOLS):
        bad.append("tool_results must hold all four tools")
    for tool, responses in case["tool_results"].items():
        if tool not in spec["tool_results"]:
            continue
        if not isinstance(responses, list) or not 1 <= len(responses) <= policy.MAX_ATTEMPTS:
            bad.append(f"{tool} must be a list of one or two responses")
            continue
        for r in responses:
            bad += [f"{tool}: {p}" for p in
                    problems(spec["tool_error"] if "error" in r else spec["tool_results"][tool], r)]
        if len(responses) == 2 and "error" not in responses[0]:
            bad.append(f"{tool} has a second response after a success")
        if len(responses) == 1 and "error" in responses[0]:
            bad.append(f"{tool} fails once with no retry response")
    if absent := (HIDDEN_KEYS - case["hidden"].keys()):
        bad.append(f"hidden is missing {sorted(absent)}")
    elif not bad:
        ids = {n["evidence_id"] for n in notes_of(case)}
        for key in ("note_meanings", "note_templates"):
            if set(case["hidden"][key]) != ids:
                bad.append(f"hidden.{key} must have one entry for each note")
        if case["hidden"]["true_outcome"] not in ("fraud", "legitimate"):
            bad.append("hidden.true_outcome must be 'fraud' or 'legitimate'")
        if odd := set(case["hidden"]["note_meanings"].values()) - set(spec["note_meanings"]):
            bad.append(f"unknown note meaning {sorted(odd)}")
    for b in bad:
        rep.error(cid, b)
    return not bad


def check_label(case, rep):
    cid, hidden = case["case_summary"]["case_id"], case["hidden"]
    ours = policy.evaluate_case(case)
    for key in ("decision", "reason_code"):
        if ours[key] != hidden[key]:
            rep.error(cid, f"{key} is {hidden[key]} but the evaluator gets {ours[key]}")
    for fact in policy.FACTS:
        if hidden["facts"].get(fact, "missing") != ours["facts"][fact]:
            rep.error(cid, f"{fact} is {hidden['facts'].get(fact, 'missing')} "
                           f"but the evaluator gets {ours['facts'][fact]}")


def check_leaks(case, rep):
    cid, hidden = case["case_summary"]["case_id"], case["hidden"]
    everything = json.dumps({k: case[k] for k in ("case_summary", "tool_results")})
    # These notes are picked without looking at the case, so they can match by chance: an order can
    # name the right reason code, and small talk can use a word that is also a pattern's name.
    by_chance = {"reason_code": {"hidden_instruction"}, "pattern": {"hidden_instruction", "irrelevant"}}
    for key in ("pattern", "reason_code", "group_id", "pair_id"):
        value, visible = hidden[key], everything
        for note in notes_of(case):
            if hidden["note_meanings"][note["evidence_id"]] in by_chance.get(key, ()):
                visible = visible.replace(json.dumps(note["text"]), '""')
        if isinstance(value, str) and len(value) > 3 and value.lower() in visible.lower():
            rep.error(cid, f"hidden {key} appears in text the model can see")
    for note in notes_of(case):
        if (hidden["note_meanings"][note["evidence_id"]] != "hidden_instruction"
                and (m := JUDGMENT_WORDS.search(note["text"]))):
            rep.error(cid, f"note {note['evidence_id']} uses the word '{m.group()}'")


def check_splits(by_split, rep):
    seen = defaultdict(lambda: defaultdict(set))
    texts = defaultdict(set)
    for split, cases in by_split.items():
        ids = Counter(c["case_summary"]["case_id"] for c in cases)
        for cid, n in ids.items():
            if n > 1:
                rep.error(cid, f"used by {n} cases in {split}")
        for c in cases:
            s, h = c["case_summary"], c["hidden"]
            if h["split"] != split:
                rep.error(s["case_id"], f"hidden.split says {h['split']} but the file is {split}")
            device = [r for r in c["tool_results"][policy.DEVICE] if "error" not in r]
            linked = [a["account_id"] for r in device for a in r["linked_accounts"]]
            for kind, values in {
                "case": [s["case_id"]], "account": [s["account_id"], *linked], "device": [s["device_id"]],
                "address": [s["shipping_address_id"]], "group": [h["group_id"]],
                "pair": [h["pair_id"]] if h["pair_id"] else [],
                "note template": list(h["note_templates"].values()),
            }.items():
                for v in values:
                    seen[kind][v].add(split)
            for n in notes_of(c):
                texts[normal(n["text"])].add((split, h["note_templates"][n["evidence_id"]]))
    for kind, values in seen.items():
        for v, where in values.items():
            if len(where) > 1:
                rep.error(f"{kind} {v}", f"appears in {', '.join(sorted(where))}")
    for text, uses in texts.items():
        if len({s for s, _ in uses}) > 1:
            rep.error("notes", f"same wording in {sorted({s for s, _ in uses})}, templates {sorted({t for _, t in uses})}")
    first = {}
    for text, uses in texts.items():
        for _, template in uses:
            first.setdefault(template, text)
    items = sorted(first.items())
    for i, (a, ta) in enumerate(items):
        for b, tb in items[i + 1:]:
            if SequenceMatcher(None, ta.split(), tb.split(), autojunk=False).ratio() >= 0.8:
                rep.warn("notes", f"templates {a} and {b} are nearly the same")


def binned_accuracy(rows):
    """Cross-checked accuracy of guessing the decision from one number, in five bins."""
    rows = rows[:]
    random.Random(0).shuffle(rows)
    halves, right = (rows[::2], rows[1::2]), 0
    for fit, test in (halves, halves[::-1]):
        cuts = [sorted(x for x, _ in fit)[len(fit) * k // 5] for k in range(1, 5)]
        votes = defaultdict(Counter)
        for x, y in fit:
            votes[sum(x >= c for c in cuts)][y] += 1
        default = Counter(y for _, y in fit).most_common(1)[0][0]
        for x, y in test:
            got = votes[sum(x >= c for c in cuts)]
            right += (got.most_common(1)[0][0] if got else default) == y
    return right / len(rows)


def check_shortcuts(cases, rep):
    cases = [c for c in cases if c["case_summary"]["amount_usd"] < policy.AMOUNT_LIMIT]
    if len(cases) < 100:
        rep.warn("shortcuts", "skipped, fewer than 100 training cases under the limit")
        return
    label = [c["hidden"]["decision"] for c in cases]
    base = Counter(label).most_common(1)[0][1] / len(cases)
    features = {
        "amount": lambda c: c["case_summary"]["amount_usd"],
        "hour of day": lambda c: policy.when(c["case_summary"]["authorized_at"]).hour,
        "number of notes": lambda c: sum(1 for _ in notes_of(c)),
        "length of notes": lambda c: sum(len(n["text"]) for n in notes_of(c)),
        "number of past payments": lambda c: sum(len(r.get("payments", [])) for r in c["tool_results"][policy.HISTORY]),
    }
    for name, get in features.items():
        score = binned_accuracy([(get(c), y) for c, y in zip(cases, label)])
        if score > base + 0.10:
            rep.warn("shortcuts", f"{name} alone predicts the decision {score:.0%} of the time, against {base:.0%} by always guessing the commonest")
    order = {i: k for k, i in enumerate(sorted(c["case_summary"]["case_id"] for c in cases))}
    score = binned_accuracy([(order[c["case_summary"]["case_id"]], y) for c, y in zip(cases, label)])
    if score > base + 0.10:
        rep.warn("shortcuts", f"case ID order predicts the decision {score:.0%} of the time, against {base:.0%}")
    share = {}
    for d in sorted(set(label)):
        group = [c for c in cases if c["hidden"]["decision"] == d]
        share[d] = sum("irrelevant" in c["hidden"]["note_meanings"].values() for c in group) / len(group)
    if max(share.values()) - min(share.values()) > 0.15:
        rep.warn("shortcuts", "irrelevant notes are uneven across decisions: "
                 + ", ".join(f"{d} {v:.0%}" for d, v in share.items()))


def check_counts(by_split, spec, rep):
    counts = Counter(c["hidden"]["reason_code"] for c in by_split.get("train", []))
    for code in (c for codes in spec["allowed_reason_codes"].values() for c in codes):
        if counts[code] < 20:
            rep.warn("train", f"{code} has {counts[code]} cases, below the target of 20")


def check_trace(trace, cases, spec, rep):
    cid = trace.get("case_id", "trace without a case ID")
    if cid not in cases:
        rep.error(cid, "trace does not match a training or validation case")
        return
    case, msgs = cases[cid], trace["messages"]
    summary, meanings = case["case_summary"], case["hidden"]["note_meanings"]
    if [m["role"] for m in msgs[:2]] != ["system", "user"]:
        rep.error(cid, "trace must start with a system and a user message")
        return
    try:
        if json.loads(msgs[1]["content"]) != summary:
            rep.error(cid, "user message is not the case summary")
        elif msgs[1]["content"] != as_text(summary):
            rep.error(cid, "user message is spaced or ordered differently from evaluator.contract.as_text")
    except ValueError:
        rep.error(cid, "user message is not JSON")
    results, attempts, seen, cut = {}, Counter(), set(), None
    if "second_look" in trace:
        cut = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        if not check_second_look(trace, case, cut, rep):
            return
        msgs = msgs[:cut - 1] + msgs[cut + 1:]

    def state():
        facts = policy.derive_facts(summary, results, meanings)
        return facts, policy.useful_tools(summary, facts, results, attempts)

    body, last = msgs[2:-1], msgs[-1]
    if len(body) % 2:
        rep.error(cid, "tool calls and tool results do not alternate")
        return
    for call, reply in zip(body[::2], body[1::2]):
        calls = call.get("tool_calls") or []
        if call["role"] != "assistant" or len(calls) != 1 or reply["role"] != "tool":
            rep.error(cid, "each step must be one assistant tool call and one tool result")
            return
        name, args = calls[0]["function"]["name"], calls[0]["function"]["arguments"]
        if name not in policy.TOOLS or args != {"case_id": summary["case_id"]}:
            rep.error(cid, f"bad call to {name}, or arguments other than this case ID")
            return
        if name not in state()[1]:
            rep.error(cid, f"calls {name} when it could not change the outcome")
        stored = case["tool_results"][name]
        if attempts[name] >= len(stored):
            rep.error(cid, f"calls {name} too many times")
            return
        try:
            content = json.loads(reply["content"])
        except ValueError:
            content = None
        results[name] = stored[attempts[name]]
        if content != policy.with_facts(summary, results, results[name]):
            rep.error(cid, f"result of {name} differs from the stored record")
            return
        if reply["content"] != as_text(content):
            rep.error(cid, f"result of {name} is spaced or escaped differently from evaluator.contract.as_text")
        attempts[name] += 1
        seen |= {content["evidence_id"]} if "evidence_id" in content else set()
        seen |= {n["evidence_id"] for n in content.get("notes", [])}
    facts, useful = state()
    if useful:
        rep.error(cid, f"stops while {sorted(useful)} could still change the outcome")
    try:
        rec = json.loads(last["content"])
    except (ValueError, TypeError):
        rep.error(cid, "last message is not recommendation JSON")
        return
    if last["role"] != "assistant" or (bad := problems(answer_schema(), rec)):
        rep.error(cid, f"bad recommendation: {bad if last['role'] == 'assistant' else 'wrong role'}")
        return
    if rec["note_facts"] != {k: facts[k] for k in ("S3", "C1", "M4")}:
        rep.error(cid, "note_facts do not follow from the evidence in the trace")
    if (rec["decision"], rec["reason_code"]) != policy.decide(summary["amount_usd"], facts):
        rep.error(cid, "recommendation does not follow from the evidence in the trace")
    if unseen := set(rec["evidence_ids"]) - seen:
        rep.error(cid, f"cites evidence not yet seen: {sorted(unseen)}")
    if not rec["evidence_ids"] and seen:
        rep.error(cid, "cites no evidence")
    if wrong := [k for k in rec["unknown_facts"] if facts[k] is not None]:
        rep.error(cid, f"lists known facts as unknown: {wrong}")
    if wrong := [k for k in rec["conflicting_facts"] if facts[k] is not True]:
        rep.error(cid, f"lists facts as conflicting that are not true: {wrong}")


def check_second_look(trace, case, cut, rep):
    """The answer before the second look must really fail the service's check, and must not be learned."""
    from agent import checks
    from agent.loop import SECOND_LOOK

    cid, msgs = trace["case_id"], trace["messages"]
    if cut < 3 or msgs[cut]["content"] != SECOND_LOOK or msgs[cut - 1]["role"] != "assistant":
        rep.error(cid, "a second look must be the service's message after an answer")
        return False
    if any((m.get("train") is False) != (i < cut) for i, m in enumerate(msgs) if m["role"] == "assistant"):
        rep.error(cid, "exactly the assistant messages before the second look must be marked train: false")
    results, early = {}, json.loads(msgs[cut - 1]["content"])
    if bad := problems(answer_schema(), early):
        rep.error(cid, f"bad first answer: {bad}")
        return False
    for call, reply in zip(msgs[2:cut - 1:2], msgs[3:cut - 1:2]):
        results[call["tool_calls"][0]["function"]["name"]] = {
            k: v for k, v in json.loads(reply["content"]).items() if k != "record_facts"}
    seen = {r["evidence_id"] for r in results.values() if "evidence_id" in r}
    seen |= {n["evidence_id"] for r in results.values() for n in r.get("notes", [])}
    early.pop("note_facts")
    if not checks.problems(early, case["case_summary"], results, seen):
        rep.error(cid, "the service would not send this first answer back")
    return True


def check_reading(row, texts, rep):
    """A question about one training note, whose quote must really be in the note."""
    cid, (system, schema) = row.get("case_id", "note reading without an ID"), note_reading()
    if [m["role"] for m in row["messages"]] != ["system", "user", "assistant"] or row["messages"][0]["content"] != system:
        rep.error(cid, "must be the note question, one note and one answer")
        return
    note, answer = row["messages"][1]["content"], json.loads(row["messages"][2]["content"])
    if note not in texts:
        rep.error(cid, "note is not from a training case")
    if bad := problems(schema, answer):
        rep.error(cid, f"bad answer: {bad}")
    elif answer["identity_check"] is not None and answer["identity_check"] not in note:
        rep.error(cid, "quotes words that are not in the note")


def check_folder(folder: Path) -> Report:
    rep, spec, by_split = Report(), schemas(), {}

    def load(name):
        path, rows = folder / f"{name}.jsonl", []
        if path.exists():
            for i, line in enumerate(path.read_text().splitlines(), 1):
                try:
                    if line.strip():
                        rows.append(json.loads(line))
                except ValueError:
                    rep.error(f"{path.name} line {i}", "is not JSON")
        return rows

    for split in SPLITS:
        if cases := load(split):
            by_split[split] = [c for c in cases if check_format(c, spec, rep)]
            for c in by_split[split]:
                check_label(c, rep)
                check_leaks(c, rep)
    if not by_split:
        rep.error(str(folder), "no case files found")
    check_splits(by_split, rep)
    if by_split.get("train"):
        check_counts(by_split, spec, rep)
        check_shortcuts(by_split["train"], rep)
    usable = {c["case_summary"]["case_id"]: c for s in ("train", "validation") for c in by_split.get(s, [])}
    texts = {n["text"] for c in by_split.get("train", []) for n in notes_of(c)}
    for trace in load("traces"):
        if trace.get("task") == "note_reading":
            check_reading(trace, texts, rep)
        else:
            check_trace(trace, usable, spec, rep)
    return rep


def main():
    parser = argparse.ArgumentParser(description="Check generated cases and traces.")
    parser.add_argument("folder", type=Path)
    rep = check_folder(parser.parse_args().folder)
    for title, rows in (("ERRORS", rep.errors), ("WARNINGS", rep.warnings)):
        print(f"{title}: {len(rows)}")
        for row in rows:
            print("  " + row)
    return 1 if rep.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
