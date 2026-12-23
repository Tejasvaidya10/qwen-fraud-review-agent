"""Write the final report: tables, charts and the numbers behind them.

    PYTHONPATH=gate python -m comparison.report --labels labels.jsonl \\
        --tuned runs/tuned/results.jsonl --prompted runs/prompted/results.jsonl \\
        --rules runs/rules/results.jsonl --out report/

Writes report.md, report.json and the charts as SVG files. Every rate comes from
the release gate's metrics. Add --made-up when the results are not real: the
notice then appears on every page and chart.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from release_gate import inputs, metrics

from comparison import charts
from comparison.compare import score

NAMES = {"tuned": "Fine-tuned Qwen", "prompted": "Prompted Qwen", "rules": "Rules", "rules_other": "Rules, other note mode"}
CHARTED = ("tuned", "prompted", "rules")
NOTICE = "MADE-UP RESULTS. They test this report and say nothing about any model."
MAIN = "policy_action_accuracy"
WRONG_WHEN_AUTOMATIC = "automatic_error_share"

# metric: (name, which direction is better, or None where neither is)
QUALITY = {
    MAIN: ("Right action under the policy", "higher"),
    "reason_code_accuracy": ("Right action and reason", "higher"),
    "fraud_approved_rate": ("Fraud cases approved", "lower"),
    "approval_fraud_share": ("Approvals that are fraud", "lower"),
    "legitimate_declined_rate": ("Legitimate cases declined", "lower"),
    "escalation_rate": ("Cases escalated", None),
    "automatic_resolution_rate": ("Cases decided without a person", None),
    WRONG_WHEN_AUTOMATIC: ("Wrong when decided without a person", "lower"),
    "mean_cost": ("Average cost per case (points)", "lower"),
}
INVESTIGATION = {
    "critical_evidence_rate": ("Deciding evidence obtained, where no person is needed", "higher"),
    "unsupported_decision_rate": ("Answers not citing the deciding evidence", "lower"),
    "fabricated_evidence_rate": ("Answers citing evidence never returned", "lower"),
    "invalid_tool_call_rate": ("Tool calls that were not valid", "lower"),
    "failed_tool_call_rate": ("Tool calls that failed", None),
    "tool_calls_per_case": ("Tool calls per case", None),
    "completion_rate": ("Cases with a valid answer", "higher"),
    "timeout_rate": ("Cases that timed out", "lower"),
}
ALL = QUALITY | INVESTIGATION
NOT_SHARES = metrics.NOT_PROPORTIONS
DECISIONS = ("approve", "decline", "escalate")


def add_automatic_errors(scores):
    """Wrong approvals and declines, out of all approvals and declines."""
    for method in scores.values():
        for case in method.values():
            automatic = case["automatic_resolution_rate"][0]
            case[WRONG_WHEN_AUTOMATIC] = (automatic and not case[MAIN][0], automatic)


def needs_note(label):
    """Whether every way of settling the case cites a note."""
    return all(any(e.startswith("NOTE-") for e in ids) for ids in label["critical_evidence"])


def subset(scores, labels, keep):
    """Main metric only, for the cases where keep(label) is true."""
    chosen = {cid: label for cid, label in labels.items() if keep(label)}
    return chosen, {name: {cid: {MAIN: method[cid][MAIN]} for cid in chosen} for name, method in scores.items()}


def check_same_conditions(paths):
    """Compare the run.json files that agent.batch leaves beside the results."""
    runs = {}
    for name in ("tuned", "prompted"):
        file = Path(paths[name]).parent / "run.json"
        if not file.exists():
            return f"Not checked: {NAMES[name]} has no run.json beside its results."
        runs[name] = inputs.load_json(file)
    for part in ("cases", "config", "contract"):
        if runs["tuned"].get(part) != runs["prompted"].get(part):
            raise inputs.InputError(f"the two Qwen runs used a different {part}; see their run.json files")
    return "Both Qwen runs used the same cases, service config and prompt files."


def model_versions(results):
    versions = {}
    for name, rows in results.items():
        found = {r["service"]["model_version"] for r in rows.values()}
        if len(found) != 1:
            raise inputs.InputError(f"{NAMES[name]}: results name several model versions: {sorted(found)}")
        versions[name] = found.pop()
    if len(set(versions.values())) != len(versions):
        raise inputs.InputError(f"two methods have the same model version: {versions}")
    return versions


def confusion(results, labels):
    """{right action: {what the method did: cases}}. Cases with several right actions are left out."""
    contract = inputs.Contract()
    out = {d: Counter() for d in DECISIONS}
    for cid, label in labels.items():
        if len(label["justified_decisions"]) != 1:
            continue
        row = results.get(cid)
        valid = row and row["status"] == "completed" and contract.is_valid(row["recommendation"])
        out[label["justified_decisions"][0]][row["recommendation"]["decision"] if valid else "no valid answer"] += 1
    return out


def latency(results):
    times = [r["latency_ms"] for r in results.values()]
    return {"p50": metrics.percentile(times, 0.5), "p95": metrics.percentile(times, 0.95)}


def correct_by(scores, labels, key):
    """{value of key: {"cases": n, method: right answers}}"""
    out = {}
    for cid, label in sorted(labels.items(), key=lambda item: key(item[1])):
        row = out.setdefault(key(label), {"cases": 0, **dict.fromkeys(scores, 0)})
        row["cases"] += 1
        for name, method in scores.items():
            row[name] += int(method[cid][MAIN][0])
    return out


def build(paths, labels_path, measurement):
    """Every number in the report."""
    labels, results, scores = score(labels_path, paths, measurement)
    add_automatic_errors(scores)
    versions, conditions = model_versions(results), check_same_conditions(paths)
    references = [n for n in paths if n != "tuned"]

    def changes(scored, cases):
        return {n: metrics.paired_change(scored["tuned"], scored[n], cases, measurement) for n in references}

    evidence = {}
    for title, keep in (("Needs a note", needs_note), ("Settled by records", lambda label: not needs_note(label))):
        cases, scored = subset(scores, labels, keep)
        if cases:
            evidence[title] = {
                "cases": len(cases),
                "methods": {n: metrics.summarize(s, cases, measurement)[MAIN] for n, s in scored.items()},
                "changes": {n: c[MAIN] for n, c in changes(scored, cases).items()},
            }
    service = next(iter(results["tuned"].values()))["service"]
    return {
        "cases": len(labels),
        "groups": len({label["group_id"] for label in labels.values()}),
        "fraud": sum(label["is_fraud"] for label in labels.values()),
        "versions": {k: service[k] for k in ("dataset_version", "policy_version", "schema_version")},
        "model_versions": versions,
        "same_conditions": conditions,
        "files": {n: hashlib.sha256(Path(p).read_bytes()).hexdigest() for n, p in {"labels": labels_path, **paths}.items()},
        "missing": {n: len(labels.keys() - r.keys()) for n, r in results.items()},
        "cost_per_case": measurement["cost_per_case"],
        "methods": {n: metrics.summarize(s, labels, measurement) for n, s in scores.items()},
        "changes": changes(scores, labels),
        "evidence": evidence,
        "patterns": correct_by(scores, labels, lambda label: label["slice"]),
        "reasons": correct_by(scores, labels, lambda label: " or ".join(sorted(label["justified_reason_codes"]))),
        "confusion": {n: confusion(r, labels) for n, r in results.items()},
        "latency_ms": {n: latency(r) for n, r in results.items()},
        "wrong_cases": {n: sorted(c for c, s in method.items() if not s[MAIN][0]) for n, method in scores.items()},
    }


def _number(metric, value, signed=False):
    if metric in NOT_SHARES:
        return f"{value:{'+' if signed else ''}.2f}"
    return f"{100 * value:+.1f}" if signed else f"{100 * value:.1f}%"


def _cell(metric, row, signed=False):
    if row["value"] is None:
        return "n/a"
    value, lower, upper = (_number(metric, row[k], signed) for k in ("value", "lower", "upper"))
    return f"{value} ({lower} to {upper})"


def verdict(metric, change):
    """What the interval of a paired change supports."""
    better = ALL[metric][1]
    if change["value"] is None:
        return "n/a"
    if change["value"] == change["lower"] == change["upper"] == 0:
        return "same"
    if change["lower"] <= 0 <= change["upper"]:
        return "unclear"
    if better is None:
        return "higher" if change["value"] > 0 else "lower"
    return "better" if (change["value"] > 0) == (better == "higher") else "worse"


def _table(heads, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [heads, ["---"] * len(heads), *rows])


def _metric_table(report, group):
    return _table(["", *(NAMES[n] for n in report["methods"])],
                  [[title, *(_cell(m, s[m]) for s in report["methods"].values())] for m, (title, _) in group.items()])


def _change_table(report):
    refs = report["changes"]
    rows = []
    for metric, (title, _) in ALL.items():
        cells = []
        for change in refs.values():
            cells += [_cell(metric, change[metric], signed=True), verdict(metric, change[metric])]
        rows.append([title, *cells])
    return _table(["", *(h for n in refs for h in (f"Against {NAMES[n]}", "Reading"))], rows)


def _count_table(first, groups, methods):
    return _table([first, "Cases", *(NAMES[n] for n in methods)],
                  [[name, g["cases"], *(f"{g[n]} ({100 * g[n] / g['cases']:.0f}%)" for n in methods)]
                   for name, g in groups.items()])


def markdown(report, notice):
    methods, images = report["methods"], charts_for(report, "")
    did = [*DECISIONS, "no valid answer"]
    parts = [f"> **{notice}**"] if notice else []
    parts += [
        "# Fine-tuned Qwen, prompted Qwen and rules compared",
        f"{report['cases']} synthetic cases in {report['groups']} related groups, {report['fraud']} of them fraud. "
        "All methods answered the same cases.",
        "Ranges are 95% intervals that resample whole groups of related cases. The main measure is the right action under "
        "the policy. The others are supporting detail: with this many comparisons, one or two can look clear by chance.",
        "The labels come from the written policy that the rules apply. So the rules should be right wherever records alone "
        "settle a case, and a language model can only beat them where a note has to be read.",
    ]
    if any(report["missing"].values()):
        parts.append("**Missing cases count as failures:** " + ", ".join(
            f"{NAMES[n]} {k}" for n, k in report["missing"].items() if k) + ".")

    def image(name, alt):
        return f"![{alt}]({name}.svg)" if name in images else ""

    parts += [
        "## Decisions", image("accuracy", "Right action by method, overall and by the evidence needed"), _metric_table(report, QUALITY),
        "Cost points per case: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in report["cost_per_case"].items()) + ".",
        "## Change from fine-tuning, and against the rules", image("changes", "Fine-tuned Qwen minus each other method"),
        "Fine-tuned Qwen minus each other method on the same cases, in percentage points except for cost and calls per case. \"Unclear\" means the interval includes zero.",
        _change_table(report),
        "## Cases that need a note",
        "A case needs a note if every way of settling it cites one.",
        _table(["", "Cases", *(NAMES[n] for n in methods), *(f"Fine-tuned minus {NAMES[n]}" for n in report["changes"])],
               [[title, e["cases"], *(_cell(MAIN, c) for c in e["methods"].values()),
                 *(_cell(MAIN, c, signed=True) for c in e["changes"].values())] for title, e in report["evidence"].items()]),
        "## Errors and review workload", image("errors", "Error rates by method"),
        image("workload", "Share decided without a person against share of those that were wrong"),
        "Each method gives one point, not a curve, because none of them reports how sure it is.",
        "## By pattern", image("patterns", "Right action by pattern"),
        "Right actions. Small groups say little on their own.",
        _count_table("Pattern", report["patterns"], methods),
        "## By reason code", _count_table("Right reason code", report["reasons"], methods),
        "## What each method did",
    ]
    for name, table in report["confusion"].items():
        parts += [f"**{NAMES[name]}**", _table(["Right action", *(f"Said {d}" if d in DECISIONS else "No valid answer" for d in did)],
                                               [[right, *(row[d] for d in did)] for right, row in table.items()])]
    parts += [
        "## Investigation", _metric_table(report, INVESTIGATION),
        "## Time per case",
        _table(["", "Median", "95th percentile"], [[NAMES[n], f"{t['p50'] / 1000:.2f} s", f"{t['p95'] / 1000:.2f} s"]
                                                    for n, t in report["latency_ms"].items()]),
        "As recorded in each results file. The rules' time leaves out tool delays, so don't compare it with the models'.",
        "## What was compared", report["same_conditions"],
        _table(["", "Model version", "Results file SHA-256"],
               [[NAMES[n], f"`{v}`", f"`{report['files'][n]}`"] for n, v in report["model_versions"].items()]),
        "Dataset `{dataset_version}`, policy `{policy_version}`, schema `{schema_version}`. ".format(**report["versions"])
        + f"Labels SHA-256 `{report['files']['labels']}`.",
        "The cases are synthetic, so none of this shows how a method would do on real payments.",
    ]
    return "\n\n".join(p for p in parts if p) + "\n"


def charts_for(report, notice):
    """{file name: SVG}"""
    methods = report["methods"]
    legend = {n: NAMES[n] for n in CHARTED}
    refs = {n: f"Against {NAMES[n]}" for n in CHARTED if n in report["changes"]}
    with_intervals = "Dots are values, lines are 95% intervals"

    def by_method(metric):
        return {n: methods[n][metric] for n in CHARTED}

    def evidence_label(title, entry):
        return f"{title} ({entry['cases']})"

    everything = f"All cases ({report['cases']})"
    out = {
        "accuracy": charts.dot_plot(
            "Right action under the policy", f"Share of cases. {with_intervals}",
            [(everything, by_method(MAIN))]
            + [(evidence_label(t, e), {n: e["methods"][n] for n in CHARTED}) for t, e in report["evidence"].items()],
            legend, notice),
        "changes": charts.dot_plot(
            "Fine-tuned Qwen minus each other method", f"Change in right actions, in percentage points. {with_intervals}",
            [(everything, {n: report["changes"][n][MAIN] for n in refs})]
            + [(evidence_label(t, e), {n: e["changes"][n] for n in refs}) for t, e in report["evidence"].items()],
            refs, notice, signed=True),
        "errors": charts.dot_plot(
            "Costly errors", f"Lower is better. {with_intervals}",
            [(ALL[m][0], by_method(m)) for m in ("fraud_approved_rate", "legitimate_declined_rate")], legend, notice),
        "patterns": charts.dot_plot(
            "Right action by pattern", "Share of cases, with the number of cases in brackets. No intervals are drawn",
            [(f"{name.replace('_', ' ')} ({g['cases']})",
              {n: {"value": g[n] / g["cases"], "lower": None, "upper": None} for n in CHARTED})
             for name, g in report["patterns"].items()], legend, notice, show_values=False),
    }
    points = {n: (methods[n]["automatic_resolution_rate"]["value"], methods[n][WRONG_WHEN_AUTOMATIC]["value"]) for n in CHARTED}
    points = {n: p for n, p in points.items() if p[1] is not None}
    if points:
        out["workload"] = charts.scatter(
            "Review workload and mistakes", "Further right means less work for reviewers. Lower means fewer wrong decisions",
            "Cases decided without a person", "Wrong, out of those", points, legend, notice)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, required=True)
    for name in CHARTED:
        parser.add_argument(f"--{name}", type=Path, required=True, metavar="FILE", help=f"results of {NAMES[name]}")
    parser.add_argument("--rules-other", type=Path, metavar="FILE", help="the other note mode of the rules, for the tables only")
    parser.add_argument("--made-up", action="store_true", help="mark every page and chart as made up")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = {n: getattr(args, n) for n in NAMES if getattr(args, n)}
    measurement = inputs.load_json(inputs.GATE_DIR / "config.json")["gate_config"]["measurement"]
    try:
        report = build(paths, args.labels, measurement)
    except inputs.InputError as exc:
        print(exc, file=sys.stderr)
        return 2
    # Fixture names give made-up results away even without the flag.
    named = [*report["versions"].values(), *report["model_versions"].values()]
    notice = NOTICE if args.made_up or any("fixture" in v.lower() for v in named) else ""
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps({"made_up": bool(notice), **report}, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(markdown(report, notice), encoding="utf-8")
    for name, svg in charts_for(report, notice).items():
        (args.out / f"{name}.svg").write_text(svg, encoding="utf-8")
    print(f"Report written to {args.out / 'report.md'}" + (f"\n{notice}" if notice else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
