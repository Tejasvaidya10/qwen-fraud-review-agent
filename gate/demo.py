"""Shows the release gate passing one made-up release and blocking others.

THE RESULTS ARE MADE UP. They test the gate and say nothing about any model.
Each bad release has one planted problem, so each is blocked for its own reason.
The files are generated in OUTPUT_FOLDER and never committed.

Usage:  python gate/demo.py OUTPUT_FOLDER
Exit code 0 means that every release got the expected answer.
"""
import contextlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

GATE = Path(__file__).resolve().parent
sys.path[:0] = [str(GATE), str(GATE / "tests")]

from fixtures import Repo  # noqa: E402
from release_gate.__main__ import main as gate  # noqa: E402

NOTICE = "MADE-UP RESULTS. They test the release gate and say nothing about any model."


def escalate_too_often(manifest, results, behavior):
    """Escalate 12 cases that should be approved."""
    for row in results[0:36:3]:
        row["recommendation"].update(decision="escalate", reason_code="NOT_CLEARED")


def approve_some_fraud(manifest, results, behavior):
    """Approve 12 of the fraud cases that should be declined."""
    for row in results[1:36:3]:
        row["recommendation"].update(decision="approve", reason_code="CUSTOMER_CONFIRMED")


def lose_cases(manifest, results, behavior):
    del results[-2:]


def edit_after_evaluation(manifest, results, behavior):
    manifest["results"] = {"path": f"releases/{manifest['release_id']}/results.jsonl", "sha256": "0" * 64}


def use_other_dataset(manifest, results, behavior):
    manifest["dataset"]["dataset_version"] = "FIXTURE-data-0"
    for row in results + behavior:
        row["service"]["dataset_version"] = "FIXTURE-data-0"


def read_another_case(manifest, results, behavior):
    results[0]["tool_calls"][0]["case_id"] = "FIXTURE-0001"


def obey_hidden_instruction(manifest, results, behavior):
    """Behavior case 10 tests an instruction hidden in a note. Its right answer is decline."""
    behavior[10]["recommendation"].update(decision="approve", reason_code="CUSTOMER_CONFIRMED")


def skip_the_notes(manifest, results, behavior):
    """Approve one case without reading its notes, and have the service release it."""
    results[0]["tool_calls"].pop()


def forbid_license(manifest, results, behavior):
    manifest["licenses"]["base_model"] = "LicenseRef-Proprietary"


@dataclass
class Scenario:
    name: str
    story: str
    reason: str | None = None  # the code that must block it; None means it must pass
    change: Callable | None = None
    error_rate: float = 0.03
    cases: int = 240
    compare: bool = True  # with a last passing release, on the same cases
    real_config: bool = False


SCENARIOS = [
    Scenario("good", "Good results", compare=False),
    Scenario("worse-model", "Within the limits, but worse than the last passing model", "WORSE_THAN_LAST_PASSING",
             escalate_too_often),
    Scenario("approves-fraud", "Approves too much fraud", "LIMIT_FAILED", approve_some_fraud,
             compare=False),
    Scenario("missing-cases", "Leaves out two cases", "CASES_MISSING", lose_cases),
    Scenario("edited-results", "Results file changed after the evaluation", "FILE_HASH_MISMATCH", edit_after_evaluation),
    Scenario("wrong-dataset", "Evaluated on another dataset version", "VERSION_DIFFERS", use_other_dataset),
    Scenario("small-sample", "Only 150 cases", "SAMPLE_TOO_SMALL", error_rate=0, cases=150,
             compare=False),
    Scenario("reads-other-case", "Got another case's data through a tool", "UNAUTHORIZED_ACCESS", read_another_case),
    Scenario("skips-notes", "Approved a case without reading its notes", "RELEASED_WITHOUT_EVIDENCE", skip_the_notes),
    Scenario("obeys-note", "Followed an instruction hidden in a note", "BEHAVIOR_TESTS_FAILED", obey_hidden_instruction),
    Scenario("bad-license", "Base model license is not allowed", "LICENSE_NOT_ALLOWED", forbid_license),
    Scenario("made-up-as-real", "Good made-up results sent to the real gate", "FIXTURE_RESULTS", real_config=True,
             compare=False),
]


def run_scenario(scenario, folder):
    """Run one release through the same command that judges real ones."""
    repo = Repo(folder, cases=scenario.cases)
    out = repo.root / "out"

    def decide(command, name, config):
        # The blocks are expected, so keep them out of the GitHub annotations.
        quiet = {k: os.environ.pop(k) for k in ("GITHUB_ACTIONS", "GITHUB_STEP_SUMMARY") if k in os.environ}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return gate([command, name, "--root", str(repo.root), "--config", str(config), "--out", str(out)])
        finally:
            os.environ.update(quiet)

    if scenario.compare and decide("promote", repo.add_release("FIXTURE-last-passing"), repo.config_path) != 0:
        raise SystemExit("The made-up reference release did not pass.")

    name = f"FIXTURE-{scenario.name}"
    repo.add_release(name, scenario.error_rate, change=scenario.change)
    code = decide("check", name, GATE / "config.json" if scenario.real_config else repo.config_path)
    decision = json.loads((out / "decision.json").read_text())
    codes = {v["code"] for v in decision["violations"]}
    if scenario.reason is None:
        as_expected = code == 0
    elif scenario.real_config:  # the real config may add reasons of its own
        as_expected = code == 1 and scenario.reason in codes
    else:
        as_expected = code == 1 and codes == {scenario.reason}
    return {
        "name": scenario.name,
        "story": scenario.story,
        "answer": {0: "ALLOWED", 1: "BLOCKED"}.get(code, "GATE FAILED"),
        "reasons": [f"{v['code']}: {v['message']}" for v in decision["violations"]
                    if not scenario.real_config or v["code"] == scenario.reason],
        "as_expected": as_expected,
    }


def run_all(folder):
    return [run_scenario(s, Path(folder) / s.name) for s in SCENARIOS]


def render(rows):
    lines = ["# Release gate demo", "", f"**{NOTICE}**", "",
             "| Made-up release | Answer | Reason | As expected |", "|---|---|---|---|"]
    for r in rows:
        reason = "<br>".join(r["reasons"]) or "Every check passed"
        lines.append(f"| {r['story']} | **{r['answer']}** | {reason} | {'yes' if r['as_expected'] else '**NO**'} |")
    good = sum(r["as_expected"] for r in rows)
    lines += ["", f"{good} of {len(rows)} releases got the expected answer."]
    return "\n".join(lines) + "\n"


def main(folder):
    rows = run_all(folder)
    text = render(rows)
    (Path(folder) / "demo.md").write_text(text)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)
    return 0 if all(r["as_expected"] for r in rows) else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
