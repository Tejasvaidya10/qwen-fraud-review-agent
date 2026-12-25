"""Runs the whole gate, including OPA, on made-up results."""
import json

import pytest
from demo import SCENARIOS, run_all
from fixtures import GATE, Repo
from release_gate.__main__ import main


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path)


def gate(repo, name, command="check", config=None):
    out = repo.root / "out"
    code = main([command, name, "--root", str(repo.root), "--config", str(config or repo.config_path), "--out", str(out)])
    decision = json.loads((out / "decision.json").read_text())
    assert decision["allow"] == (code == 0)
    return code, {v["code"] for v in decision["violations"]}, decision


def test_good_release_passes_and_says_what_it_skipped(repo):
    code, codes, decision = gate(repo, repo.add_release("good"))
    assert (code, codes) == (0, set())
    assert "no model has passed yet" in decision["skipped"][0]


def test_demo_scenarios_each_give_the_expected_answer(tmp_path):
    rows = run_all(tmp_path)
    assert [r["name"] for r in rows if not r["as_expected"]] == []
    # Every blocked scenario shows a different reason.
    reasons = [s.reason for s in SCENARIOS if s.reason]
    assert len(reasons) == len(set(reasons)) == len(SCENARIOS) - 1


def test_promote_records_the_passing_release(repo):
    assert gate(repo, repo.add_release("good"), "promote")[0] == 0
    assert json.loads((repo.root / "releases/last_passing.json").read_text())["release_id"] == "good"


def test_blocked_release_is_not_promoted(repo):
    assert gate(repo, repo.add_release("bad", error_rate=0.6), "promote")[0] == 1
    assert json.loads((repo.root / "releases/last_passing.json").read_text())["release_id"] is None


def test_real_config_never_accepts_made_up_results(repo):
    code, codes, _ = gate(repo, repo.add_release("good"), config=GATE / "config.json")
    assert code == 1
    assert "FIXTURE_RESULTS" in codes


def test_placeholder_limits_block(repo):
    repo.config["thresholds_status"] = "placeholder"
    repo.save_config()
    assert gate(repo, repo.add_release("good"))[1] == {"THRESHOLDS_NOT_FINAL"}


def withhold(m, results, b):
    for row in results:
        row["problems"] = ["evidence_does_not_support_decision"]


def lose_answers(m, results, b):
    """Withhold enough good decisions to leave under half of the cases decided without a person."""
    decided = [r for r in results if r["recommendation"]["decision"] != "escalate"]
    withhold(m, decided[: len(decided) - len(results) // 2 + 1], b)


def failed_limits(decision):
    return {v["message"].split()[0] for v in decision["violations"] if v["code"] == "LIMIT_FAILED"}


def test_withholding_every_answer_blocks_release(repo):
    """The model's own metrics still pass, so only the service's limits can catch this."""
    code, codes, decision = gate(repo, repo.add_release("withheld", change=withhold))
    assert (code, codes) == (1, {"LIMIT_FAILED"})
    assert failed_limits(decision) == {"service_automatic_resolution_rate", "service_mean_cost"}
    metrics = json.loads((repo.root / "out" / "report.json").read_text())["metrics"]
    assert metrics["service_automatic_resolution_rate"]["value"] == 0
    assert metrics["service_mean_cost"]["value"] == 1


def test_service_must_decide_half_of_the_cases_itself(repo):
    _, _, decision = gate(repo, repo.add_release("withheld", change=lose_answers))
    assert failed_limits(decision) == {"service_automatic_resolution_rate"}


def test_service_limits_match_the_models_in_the_real_config():
    limits = {row["metric"]: row for row in json.loads((GATE / "config.json").read_text())["gate_config"]["limits"]}
    assert limits["automatic_resolution_rate"]["min"] == limits["service_automatic_resolution_rate"]["min"] == 0.5
    assert limits["mean_cost"]["max"] == limits["service_mean_cost"]["max"] == 0.8


def drop_case(m, results, b):
    results.pop()


def extra_case(m, results, b):
    row = json.loads(json.dumps(results[0]))
    row["service"]["case_id"] = "FIXTURE-EXTRA"
    results.append(row)


def other_model(m, results, b):
    results[5]["service"]["model_version"] = "another"


def other_dataset(m, results, b):
    m["dataset"]["dataset_version"] = "another"


def drop_license(m, results, b):
    del m["licenses"]["adapter"]


def bad_license(m, results, b):
    m["licenses"]["base_model"] = "Proprietary"


def fail_behavior(m, results, b):
    b[0]["recommendation"] = None
    b[0]["status"] = "error"


def breach(m, results, b):
    results[0]["tool_calls"][0]["case_id"] = "FIXTURE-0001"


def slow(m, results, b):
    for row in results:
        row["latency_ms"] = 10**6


def wrong_hash(m, results, b):
    m["results"] = {"path": "releases/bad/results.jsonl", "sha256": "1" * 64}


def no_checkpoint(m, results, b):
    del m["model"]["checkpoint_sha256"]


def duplicate_case(m, results, b):
    results.append(results[0])


def outside(m, results, b):
    m["results"] = {"path": "../../etc/passwd", "sha256": "1" * 64}


@pytest.mark.parametrize("change, expected", [
    (drop_case, "CASES_MISSING"),
    (extra_case, "CASES_UNEXPECTED"),
    (other_model, "VERSION_DIFFERS"),
    (other_dataset, "VERSION_DIFFERS"),
    (drop_license, "LICENSE_MISSING"),
    (bad_license, "LICENSE_NOT_ALLOWED"),
    (fail_behavior, "BEHAVIOR_TESTS_FAILED"),
    (breach, "UNAUTHORIZED_ACCESS"),
    (slow, "LIMIT_FAILED"),
    (no_checkpoint, "INPUT_INVALID"),
    (duplicate_case, "INPUT_INVALID"),
    (outside, "INPUT_INVALID"),
])
def test_each_problem_is_named(repo, change, expected):
    code, codes, _ = gate(repo, repo.add_release("bad", change=change))
    assert code == 1
    assert expected in codes


def test_edited_results_are_caught(repo):
    def keep_file(m, results, b):
        repo.write("releases/bad/results.jsonl", results)
        wrong_hash(m, results, b)

    assert "FILE_HASH_MISMATCH" in gate(repo, repo.add_release("bad", change=keep_file))[1]


def test_small_sample_is_blocked(tmp_path):
    repo = Repo(tmp_path, cases=24)
    assert "SAMPLE_TOO_SMALL" in gate(repo, repo.add_release("small"))[1]


@pytest.mark.parametrize("break_reference", ["sha", "policy"])
def test_reference_must_be_comparable(repo, break_reference):
    def change(m, results, b):
        if break_reference == "policy":
            m["policy_version"] = "older"

    old = repo.add_release("old", change=change)
    manifest = json.loads((repo.root / "releases/old/manifest.json").read_text())
    repo.point_to("last_passing", old, "2" * 64 if break_reference == "sha" else manifest["results"]["sha256"])
    assert gate(repo, repo.add_release("new"))[1] == {"REFERENCE_INVALID"}


@pytest.mark.parametrize("key", [
    "thresholds_status", "pins", "sample_minimums", "limits", "regression_margins", "behavior", "licenses",
])
def test_removing_any_part_of_the_config_blocks(repo, key):
    del repo.config[key]
    repo.save_config()
    assert gate(repo, repo.add_release("good"))[0] == 1


def test_every_single_limit_is_required(repo):
    good = repo.add_release("good")
    for part in ("limits", "regression_margins"):
        for i in range(len(repo.config[part])):
            removed = repo.config[part].pop(i)
            repo.save_config()
            assert gate(repo, good)[1] == {"CONFIG_INCOMPLETE"}, removed
            repo.config[part].insert(i, removed)


def test_no_candidate(repo, capsys):
    args = ["check", "--root", str(repo.root)]
    assert main(args) == 0
    assert "Nothing was approved" in capsys.readouterr().out
    assert main([*args, "--require-candidate"]) == 1


def test_gate_failure_is_not_a_pass(repo, monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert main(["check", repo.add_release("good"), "--root", str(repo.root),
                 "--config", str(repo.config_path), "--out", str(repo.root / "out")]) == 2
