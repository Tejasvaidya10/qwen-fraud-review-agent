"""Tests for the final report. Every result here is a made-up FIXTURE, not a model result."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "gate"), str(ROOT / "gate" / "tests")]

from comparison import report  # noqa: E402
from fixtures import make_labels, make_results  # noqa: E402

ERROR_RATES = {"tuned": 0.1, "prompted": 0.3, "rules": 0.2}


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture
def files(tmp_path):
    labels = make_labels(120)
    for i, label in enumerate(labels):
        if i % 4 == 0:
            label["critical_evidence"] = [[f"NOTE-{i:04d}"]]
    paths = {n: save(tmp_path / n / "results.jsonl", make_results(labels, f"FIXTURE-{n}", rate, seed))
             for seed, (n, rate) in enumerate(ERROR_RATES.items())}
    return labels, save(tmp_path / "labels.jsonl", labels), paths


def run(files, out, *extra):
    _, labels, paths = files
    return report.main(["--labels", str(labels), "--out", str(out), *extra,
                        *(a for n, p in paths.items() for a in (f"--{n}", str(p)))])


def rewrite(path, change):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    save(path, rows)


def test_numbers_match_a_hand_count(files, tmp_path):
    assert run(files, tmp_path / "out") == 0
    got = json.loads((tmp_path / "out/report.json").read_text())
    labels, _, paths = files
    for name, path in paths.items():
        said = [json.loads(line)["recommendation"]["decision"] for line in path.read_text().splitlines()]
        right = [d == label["justified_decisions"][0] for d, label in zip(said, labels)]
        automatic = [r for r, d in zip(right, said) if d != "escalate"]
        assert got["methods"][name]["policy_action_accuracy"]["value"] == sum(right) / 120
        assert got["methods"][name]["automatic_error_share"]["value"] == pytest.approx(automatic.count(False) / len(automatic))
        assert got["evidence"]["Needs a note"]["methods"][name]["value"] == sum(right[::4]) / 30
        assert len(got["wrong_cases"][name]) == right.count(False)
        assert sum(g[name] for g in got["patterns"].values()) == sum(right)
        assert sum(sum(row.values()) for row in got["confusion"][name].values()) == 120
    change = got["changes"]["prompted"]["policy_action_accuracy"]["value"]
    assert change == pytest.approx(got["methods"]["tuned"]["policy_action_accuracy"]["value"]
                                   - got["methods"]["prompted"]["policy_action_accuracy"]["value"])


def test_every_file_says_the_results_are_made_up(files, tmp_path):
    run(files, tmp_path / "out")
    texts = {p.name: p.read_text() for p in (tmp_path / "out").iterdir()}
    assert len(texts) == 7
    for name, text in texts.items():
        assert '"made_up": true' in text if name == "report.json" else report.NOTICE in text, name
        if name.endswith(".svg"):
            ET.fromstring(text)
            assert f"({name})" in texts["report.md"]


def test_real_looking_names_need_the_flag(files, tmp_path):
    for path in files[2].values():
        path.write_text(path.read_text().replace("FIXTURE-", "v-"))
    files[1].write_text(files[1].read_text().replace("FIXTURE-", "v-"))
    run(files, tmp_path / "plain")
    run(files, tmp_path / "marked", "--made-up")
    assert report.NOTICE not in (tmp_path / "plain/report.md").read_text()
    assert report.NOTICE in (tmp_path / "marked/report.md").read_text()


def test_missing_and_invalid_answers_are_shown_as_failures(files, tmp_path):
    def drop(rows):
        del rows[:5]
        rows[0].update(status="timeout", recommendation=None)
    rewrite(files[2]["tuned"], drop)
    run(files, tmp_path / "out")
    got = json.loads((tmp_path / "out/report.json").read_text())
    assert got["missing"]["tuned"] == 5
    assert sum(row.get("no valid answer", 0) for row in got["confusion"]["tuned"].values()) == 6
    assert "Missing cases count as failures:** Fine-tuned Qwen 5" in (tmp_path / "out/report.md").read_text()


def test_a_method_that_only_escalates_still_gets_a_report(files, tmp_path):
    def escalate(rows):
        for row in rows:
            row["recommendation"].update(decision="escalate", reason_code="NOT_CLEARED")
    for path in files[2].values():
        rewrite(path, escalate)
    assert run(files, tmp_path / "out") == 0
    assert not (tmp_path / "out/workload.svg").exists()
    assert "workload.svg" not in (tmp_path / "out/report.md").read_text()


def other_dataset(paths): rewrite(paths["tuned"], lambda rows: rows[0]["service"].update(dataset_version="another"))
def two_models(paths): rewrite(paths["tuned"], lambda rows: rows[0]["service"].update(model_version="another"))
def same_file(paths): paths["prompted"].write_text(paths["tuned"].read_text())
def unknown_case(paths): rewrite(paths["rules"], lambda rows: rows[0]["service"].update(case_id="another"))


def other_config(paths):
    for name in ("tuned", "prompted"):
        (paths[name].parent / "run.json").write_text(json.dumps({"cases": 1, "config": name, "contract": 1}))


@pytest.mark.parametrize("change,message", [
    (other_dataset, "different dataset"), (two_models, "several model versions"), (same_file, "same model version"),
    (unknown_case, "have no label"), (other_config, "different config"),
])
def test_unfair_comparisons_are_refused(files, tmp_path, capsys, change, message):
    change(files[2])
    assert run(files, tmp_path / "out") == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("metric,change,expected", [
    ("policy_action_accuracy", (0.1, 0.05, 0.2), "better"), ("policy_action_accuracy", (-0.1, -0.2, -0.05), "worse"),
    ("fraud_approved_rate", (-0.1, -0.2, -0.05), "better"), ("fraud_approved_rate", (0.1, 0.0, 0.2), "unclear"),
    ("escalation_rate", (0.1, 0.05, 0.2), "higher"), ("timeout_rate", (0, 0, 0), "same"), ("mean_cost", (None, None, None), "n/a"),
])
def test_verdict(metric, change, expected):
    assert report.verdict(metric, dict(zip(("value", "lower", "upper"), change))) == expected
