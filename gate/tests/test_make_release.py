"""Builds a release from a made-up final test, then lets the gate judge it."""
import hashlib
import json

import pytest
from fixtures import VERSIONS, Repo, make_labels, make_results
from make_release import make
from release_gate.__main__ import main
from release_gate.inputs import InputError

MODEL = "FIXTURE-8bit"
LICENSES = {"base_model": "Apache-2.0", "adapter": "Apache-2.0", "dataset": "CC-BY-4.0"}


@pytest.fixture
def repo(tmp_path):
    repo = Repo(tmp_path / "repo")
    config = repo.write("agent/config.json", {"version": "1"})
    repo.config["pins"] |= {"eval_config_version": "1", "eval_config_sha256": config["sha256"]}
    repo.save_config()
    return repo


@pytest.fixture
def results(repo, tmp_path):
    """What run_final_test.sh leaves behind, plus a challenge case that has no behavior label."""
    folder = tmp_path / "final"
    extra = make_labels(1, "FIXTURE-TRICKY")
    for name, labels in (("tuned-holdout", repo.labels), ("tuned-challenge", repo.behavior_labels + extra)):
        (folder / name).mkdir(parents=True)
        rows = make_results(labels, MODEL, 0, 1)
        (folder / name / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / name / "run.json").write_text(json.dumps({
            "service": {"model_version": MODEL, **VERSIONS},
            "served_model": f"models/{MODEL}",
            "config": {"version": "1", "sha256": repo.config["pins"]["eval_config_sha256"]},
            "contract": {},
        }))
    for i, (name, peak) in enumerate((("tuned-holdout", 5000), ("tuned-holdout", 7000), ("tuned-challenge", 6000))):
        (folder / name / f"memory-{i}.json").write_text(json.dumps({"peak_memory_mb": peak}))
    (folder / "code_commit").write_text("a" * 40 + "\n")
    model = {"weights_sha256": "b" * 64, "chat_template_sha256": "c" * 64, "conversion": {"bits": 8}}
    (folder / "models.json").write_text(json.dumps(
        {"models": {MODEL: model}, "hardware": "FIXTURE", "packages": {"vllm": "0"}}))
    (folder / "training_manifest.json").write_text(json.dumps(
        {"model_commit": "d" * 40, "fingerprint": {"model_id": "FIXTURE"}}))
    (folder / "adapter").write_bytes(b"FIXTURE")
    return folder


def build(repo, results):
    return make(repo.root, results, "final", "data/labels.jsonl", "data/behavior_labels.jsonl",
                results / "adapter", LICENSES, fixture=True)


def test_the_gate_accepts_a_release_built_from_a_good_run(repo, results):
    manifest = json.loads((build(repo, results) / "manifest.json").read_text())
    assert manifest["serving"]["peak_memory_mb"] == 7000
    assert manifest["model"]["adapter_sha256"] == hashlib.sha256(b"FIXTURE").hexdigest()
    out = repo.root / "out"
    code = main(["check", "final", "--root", str(repo.root), "--config", str(repo.config_path), "--out", str(out)])
    assert json.loads((out / "decision.json").read_text())["violations"] == []
    assert code == 0


def test_a_release_is_never_overwritten(repo, results):
    build(repo, results)
    with pytest.raises(InputError, match="already exists"):
        build(repo, results)


@pytest.mark.parametrize("change, message", [
    (lambda repo, results: repo.write("agent/config.json", {"version": "2"}), "not the file the test used"),
    (lambda repo, results: (results / "tuned-challenge" / "memory-2.json").unlink(), "no memory reading"),
    (lambda repo, results: (results / "tuned-challenge" / "run.json").write_text(
        (results / "tuned-holdout" / "run.json").read_text().replace("models/", "other/")), "different served_model"),
])
def test_inconsistent_results_make_no_release(repo, results, change, message):
    change(repo, results)
    with pytest.raises(InputError, match=message):
        build(repo, results)
    assert not (repo.root / "releases" / "final").exists()
