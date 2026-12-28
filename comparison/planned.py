"""The comparisons fixed before the third round's results existed.

    PYTHONPATH=gate python -m comparison.planned labels.jsonl cases.jsonl \\
        --candidate tuned/reviews.jsonl --other prompted/reviews.jsonl rules.jsonl

Three measures, candidate minus other, on the same cases:
  1. accuracy on the cases that need a note
  2. accuracy on all cases
  3. mean policy cost on all cases
A case needs a note if every way of settling it cites one (comparison.report.needs_note).

Intervals resample whole groups of related cases. A lead is called clear only if the
98.33% interval leaves out zero, so that three measures together keep a 5% error rate.
A second interval resamples note wordings instead, because cases that share a wording
tend to be right or wrong together. It is shown next to the first and decides nothing.
"""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from release_gate import inputs

from comparison.report import needs_note

RESAMPLES = 10_000
SEED = 20270104
LEVELS = (0.95, 1 - 0.05 / 3)
STAGES = ("first", "final", "service")
# The kinds of note that can settle a fact or look as if they do.
WORDINGS = {"verified_denial", "verified_confirmation", "unverified_claim", "travel_confirmed"}


def rows_of(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def decision(row, stage, is_valid=lambda answer: True):
    """What one stage decided. None: no usable answer.

    first: the model's answer before any second look. final: after it.
    service: after the checks, where a withheld or unusable answer goes to a person.
    """
    answer = row["recommendation"] if row["status"] == "completed" else None
    if stage == "first":
        answer = row.get("first_recommendation") or answer
    if answer and not is_valid(answer):
        answer = None                      # as in the gate's metrics
    if stage == "service" and (answer is None or row.get("problems")):
        return "escalate"
    return answer["decision"] if answer else None


def outcomes(path, stage, labels, costs, is_valid=lambda answer: True):
    """{case ID: (right, cost)}. A missing case counts as no answer."""
    rows = {r["service"]["case_id"]: r for r in rows_of(path)}
    out = {}
    for cid, label in labels.items():
        got = decision(rows[cid], stage, is_valid) if cid in rows else None
        if got == "approve" and label["is_fraud"]:
            cost = costs["fraud_approved"]
        elif got == "decline" and not label["is_fraud"]:
            cost = costs["legitimate_declined"]
        else:
            cost = {"escalate": costs["escalated"], None: costs["no_valid_recommendation"]}.get(got, 0)
        out[cid] = (got in label["justified_decisions"], cost)
    return out


def clusters(cases, labels, by_wording):
    """Lists of case IDs that are resampled together."""
    out = defaultdict(list)
    for case in cases:
        cid, hidden = case["case_summary"]["case_id"], case["hidden"]
        wordings = sorted(hidden["note_templates"][e] for e, kind in hidden["note_meanings"].items() if kind in WORDINGS)
        together = tuple(wordings) if by_wording and wordings else labels[cid]["group_id"]
        out[together].append(cid)
    return [out[k] for k in sorted(out, key=str)]


def intervals(change, groups):
    """{level: (lower, upper)} for the mean change per case."""
    sums = [(sum(change[c] for c in g), len(g)) for g in groups]
    rng, means = random.Random(SEED), []
    for _ in range(RESAMPLES):
        picked = rng.choices(sums, k=len(sums))
        means.append(sum(s for s, _ in picked) / sum(n for _, n in picked))
    means.sort()
    last = len(means) - 1
    return {level: (means[math.floor((1 - level) / 2 * last)], means[math.ceil((1 + level) / 2 * last)]) for level in LEVELS}


def compare(cases, labels, candidate, other):
    """The three planned rows for two sets of outcomes."""
    chosen = {"accuracy, needs a note": (0, needs_note), "accuracy, all cases": (0, lambda label: True),
              "mean cost, all cases": (1, lambda label: True)}
    out = []
    for name, (index, keep) in chosen.items():
        kept = {c for c, label in labels.items() if keep(label)}
        change = {c: candidate[c][index] - other[c][index] for c in kept}
        some = [x for x in cases if x["case_summary"]["case_id"] in kept]
        groups = intervals(change, clusters(some, labels, False))
        low, high = groups[LEVELS[1]]
        out.append({
            "measure": name, "cases": len(kept), "disagreements": sum(bool(v) for v in change.values()),
            "candidate": sum(candidate[c][index] for c in kept) / len(kept),
            "other": sum(other[c][index] for c in kept) / len(kept), "change": sum(change.values()) / len(kept),
            "ci95": groups[LEVELS[0]], "ci98": (low, high),
            "ci95_by_wording": intervals(change, clusters(some, labels, True))[LEVELS[0]],
            "clear": low > 0 or high < 0})
    return out


def table(title, rows):
    lines = [f"### {title}", "", "| Measure | Cases | Candidate | Other | Change | 95% | 98.33% | 95% by wording | Clear |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        spans = ["{:+.3f} to {:+.3f}".format(*r[k]) for k in ("ci95", "ci98", "ci95_by_wording")]
        lines.append(f"| {r['measure']} | {r['cases']} | {r['candidate']:.3f} | {r['other']:.3f} | {r['change']:+.3f} | "
                     + " | ".join(spans) + f" | {'yes' if r['clear'] else 'no'} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--other", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    config = json.loads((inputs.GATE_DIR / "config.json").read_text())["gate_config"]
    contract = inputs.Contract()
    costs = config["measurement"]["cost_per_case"]
    labels = {r["case_id"]: r for r in rows_of(args.labels)}
    cases = [c for c in rows_of(args.cases) if c["case_summary"]["case_id"] in labels]
    if len(cases) != len(labels):
        parser.error("the cases and labels are not the same cases")
    for other in args.other:
        for stage in STAGES:
            rows = compare(cases, labels, *(outcomes(p, stage, labels, costs, contract.is_valid) for p in (args.candidate, other)))
            print(table(f"{args.candidate} minus {other}, {stage} answers", rows) + "\n")


if __name__ == "__main__":
    main()
