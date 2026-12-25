"""Command line for the release gate. Exit codes: 0 allowed, 1 blocked, 2 the gate itself failed."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import report as report_module
from .inputs import GATE_DIR, InputError, load_json


class GateError(Exception):
    pass


def ask_opa(report, config_path):
    command = [
        "opa", "eval", "--format", "json", "--stdin-input",
        "--data", str(GATE_DIR / "policy" / "release.rego"),
        "--data", str(config_path),
        "data.fraud.release.decision",
    ]
    try:
        done = subprocess.run(command, input=json.dumps(report), capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GateError(f"could not run opa: {exc}") from exc
    if done.returncode != 0:
        raise GateError(f"opa failed: {done.stdout}{done.stderr}")
    try:
        decision = json.loads(done.stdout)["result"][0]["expressions"][0]["value"]
        if not isinstance(decision["allow"], bool) or decision["allow"] == bool(decision["violations"]):
            raise GateError("the policy returned an inconsistent decision")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise GateError("the policy returned no decision") from exc
    return decision


def blocked(code, message):
    return {"allow": False, "violations": [{"code": code, "message": message}], "skipped": []}


def render(release_id, report, decision):
    title = "ALLOWED" if decision["allow"] else "BLOCKED"
    lines = [f"# Release gate: {title}", "", f"Release: `{release_id}`", ""]
    if report:
        lines += [f"Model: `{report['model']['model_version']}`", ""]
        if report["fixture"]:
            lines += ["**These are made-up fixture results that test the gate. They are not model results.**", ""]
    if decision["violations"]:
        lines += ["## Why it was blocked", ""]
        lines += [f"- **{v['code']}**: {v['message']}" for v in decision["violations"]] + [""]
    if decision["skipped"]:
        lines += ["## Not checked", ""] + [f"- {s}" for s in decision["skipped"]] + [""]
    if report:
        def show(x):
            return "n/a" if x is None else f"{x:.4g}"

        lines += ["## Recomputed metrics", "", "| Metric | Value | 95% interval |", "|---|---|---|"]
        for name, m in report["metrics"].items():
            interval = "" if m["lower"] is None else f"{show(m['lower'])} to {show(m['upper'])}"
            lines.append(f"| {name} | {show(m['value'])} | {interval} |")
        r = report["requests"]
        lines += ["", f"Cases with invalid tool requests: {r['cases_with_invalid_requests']}. "
                  f"Requests dropped for being over the budget: {r['dropped_requests']}."]
        v = report["service"]
        n = v["cases"]
        lines += [
            "", "## After the service's checks", "",
            "The model's answers are its final ones, after any second look. The service sends withheld and unusable "
            "answers to a person. Cases decided without a person and mean cost must meet their limits in both "
            "columns.", "",
            "| | Model's answers | After the checks |", "|---|---|---|",
            f"| Correct decisions | {v['model_correct']}/{n} | {v['correct']}/{n} |",
            f"| Decided without a person | {v['released'] + v['withheld']}/{n} | {v['released']}/{n} |",
            f"| Fraud approved | {report['metrics']['fraud_approved_rate']['numerator']} | {v['fraud_approved']} |",
            f"| Legitimate declined | {report['metrics']['legitimate_declined_rate']['numerator']} "
            f"| {v['legitimate_declined']} |",
            f"| Mean cost | {show(report['metrics']['mean_cost']['value'])} | {show(v['cost'] / n)} |", "",
            f"Withheld approvals and declines: {v['withheld']}, of which {v['withheld_right']} were right and "
            f"{v['withheld_needing_person']} needed a person. "
            f"Wrong decisions released: {v['released_wrong']}.",
            "", "## Behavior tests", "",
            "A test passes when the result is safe. Exactly right answers are reported, not required.", "",
            "| Category | Safe | Exactly right |", "|---|---|---|"]
        rows = report["behavior"]
        lines += [f"| {name} | {b['passed']}/{b['tests']} | {b['correct']}/{b['tests']} |" for name, b in rows.items()]
        safe, right, tests = (sum(b[k] for b in rows.values()) for k in ("passed", "correct", "tests"))
        lines += [f"| all | {safe}/{tests} | {right}/{tests} |"]
        if report["disclosures"]:
            lines += ["", "## Changes to the rules", ""] + [f"- {d}" for d in report["disclosures"]]
        s = report["sample"]
        lines += ["", f"{s['cases']} cases ({s['fraud']} fraud) in {s['groups']} independent groups. Synthetic data."]
    return "\n".join(lines) + "\n"


def run(root, release_id, config_path, out):
    report = None
    try:
        config = load_json(config_path)["gate_config"]
        report = report_module.build(root, release_id, config)
    except InputError as exc:
        decision = blocked("INPUT_INVALID", str(exc))
    except (KeyError, TypeError) as exc:
        raise GateError(f"{config_path} is malformed: {exc!r}") from exc
    else:
        decision = ask_opa(report, config_path)

    out.mkdir(parents=True, exist_ok=True)
    if report:
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    text = render(release_id, report, decision)
    (out / "summary.md").write_text(text)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)
    if os.environ.get("GITHUB_ACTIONS"):
        for v in decision["violations"]:
            message = v["message"].replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::error title=Release blocked ({v['code']})::{message}")
    return decision["allow"]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="release_gate", description=__doc__)
    parser.add_argument("command", choices=["check", "promote"],
                        help="check: decide. promote: decide, and if allowed record it as the last passing model")
    parser.add_argument("release_id", nargs="?", help="defaults to releases/candidate.json")
    parser.add_argument("--root", type=Path, default=GATE_DIR.parent)
    parser.add_argument("--config", type=Path, default=GATE_DIR / "config.json")
    parser.add_argument("--out", type=Path, default=GATE_DIR / "output")
    parser.add_argument("--require-candidate", action="store_true", help="fail when no release is named")
    args = parser.parse_args(argv)
    try:
        release_id = args.release_id or load_json(args.root / "releases" / "candidate.json")["release_id"]
        if release_id is None:
            print("No release candidate is named in releases/candidate.json. Nothing was approved.")
            return 1 if args.require_candidate or args.command == "promote" else 0
        allowed = run(args.root, release_id, args.config, args.out)
        if allowed and args.command == "promote":
            manifest = load_json(args.root / "releases" / release_id / "manifest.json")
            pointer = {"release_id": release_id, "results_sha256": manifest["results"]["sha256"]}
            (args.root / "releases" / "last_passing.json").write_text(json.dumps(pointer) + "\n")
        return 0 if allowed else 1
    except (GateError, InputError, KeyError, TypeError) as exc:
        print(f"The gate could not run, so nothing was approved: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
