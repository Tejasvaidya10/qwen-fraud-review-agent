"""Tests that need no GPU, model or server: python -m pytest smoke_test/tests"""

import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import build_notebook
import mac_check
import toy
import traces


@pytest.fixture
def contract(tmp_path):
    toy.write(tmp_path)
    return traces.load_contract(tmp_path / "tool_schemas.json", tmp_path / "prompt_text.json")


def write_traces(folder, records):
    path = folder / "changed.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_load_fixes_layout_but_not_content(tmp_path, contract):
    train, held_out = traces.load_traces(tmp_path / "traces.jsonl", *contract, eval_count=3)
    assert (len(train), len(held_out)) == (9, 3)
    final = train[0]["messages"][-1]["content"]
    assert " " not in final.replace("0 left", "")
    assert list(json.loads(final)) == ["note_facts", *toy.SCHEMAS["recommendation"]["properties"]]
    assert json.loads(final) == json.loads(toy.trace(0)["messages"][-1]["content"])
    call = train[0]["messages"][2]["tool_calls"][0]["function"]
    assert call == {"name": "get_stock", "arguments": {"item": "bolts"}}


def test_marked_rows_are_held_out(tmp_path, contract):
    records = [toy.trace(i) for i in range(4)]
    records[1]["split"] = "eval"
    _, held_out = traces.load_traces(write_traces(tmp_path, records), *contract)
    assert [r["id"] for r in held_out] == ["toy-1"]


def drop_result(messages):
    del messages[3]


def unknown_tool(messages):
    messages[2]["tool_calls"][0]["function"]["name"] = "delete_stock"


def bad_decision(messages):
    messages[-1]["content"] = messages[-1]["content"].replace("order", "burn")


def no_recommendation(messages):
    del messages[4]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (drop_result, "followed by its result"),
        (unknown_tool, "not in the contract"),
        (bad_decision, "recommendation schema"),
        (no_recommendation, "must end with"),
    ],
)
def test_bad_traces_are_reported_by_line(tmp_path, contract, change, error):
    records = [toy.trace(i) for i in range(3)]
    change(records[0]["messages"])
    with pytest.raises(traces.TraceError, match=rf"line 1: .*{error}"):
        traces.load_traces(write_traces(tmp_path, records), *contract, eval_count=1)


class CharTokenizer:
    """One token per character, with a minimal chat template."""

    eos_token = "\x03"

    def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt):
        text = "".join(
            f"<{m['role']}>{m['content']}{json.dumps(m.get('tool_calls', ''))}\x03"
            for m in messages
        )
        return text + "<assistant>" * add_generation_prompt

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        return {
            "input_ids": [ord(c) for c in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_labels_cover_only_what_the_assistant_writes(tmp_path, contract):
    train, _ = traces.load_traces(tmp_path / "traces.jsonl", *contract)
    messages = train[0]["messages"]
    item = traces.encode_trace(CharTokenizer(), messages, contract[0])
    labelled = "".join(chr(t) for t in item["labels"] if t != -100)
    call = json.dumps(messages[2]["tool_calls"])
    assert labelled == f'{call}\x03{messages[4]["content"]}""\x03'


def result(kind, **changes):
    return {
        "id": "a",
        "kind": kind,
        "prompt_matches": True,
        "tokens_agreeing": 100,
        "tokens_compared": 100,
        "valid": True,
        "same_as_colab": True,
        "matches_trace": True,
        "seconds": 1.5,
    } | changes


def test_summary_passes_and_adds_up_time_per_case():
    summary = mac_check.summarize([result("tool_call"), result("recommendation")], 0.95)
    assert summary["problems"] == []
    assert summary["median_seconds_per_case"] == 3.0


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"prompt_matches": False}, "different prompts"),
        ({"tokens_agreeing": 80}, "90.0% is below 95%"),
        ({"valid": False}, "No valid recommendation"),
    ],
)
def test_summary_reports_problems(changes, problem):
    steps = [result("tool_call"), result("recommendation", **changes)]
    (found,) = mac_check.summarize(steps, 0.95)["problems"]
    assert problem in found


def test_folder_cut_short_by_a_disconnect_is_not_complete(tmp_path):
    (tmp_path / "weights").write_bytes(b"x" * 100)
    assert not traces.is_sealed(tmp_path)
    traces.seal(tmp_path)
    assert traces.is_sealed(tmp_path)
    (tmp_path / "weights").write_bytes(b"x" * 40)
    assert not traces.is_sealed(tmp_path)
    (tmp_path / "weights").unlink()
    assert not traces.is_sealed(tmp_path)


def test_first_prompts_match_the_traces_and_keep_every_no_tool_case(tmp_path):
    def case(number, code):
        return {"case_summary": {"case_id": f"c{number}"}, "hidden": {"reason_code": code}}

    path = tmp_path / "validation.jsonl"
    cases = [case(1, "A"), case(2, "A"), case(3, "OVER_LIMIT")]
    path.write_text("".join(json.dumps(c) + "\n" for c in cases))
    prompts = traces.load_first_prompts(path, "Review.", [], 2)
    assert [(p["id"], p["expected_calls"]) for p in prompts] == [("c3", 0), ("c1", 1)]

    held_out = [{"id": "c1", "messages": prompts[1]["messages"]}]
    assert traces.load_first_prompts(path, "Review.", held_out, 2) == prompts
    with pytest.raises(traces.TraceError, match="c1"):
        traces.load_first_prompts(path, "Another prompt.", held_out, 2)


def test_first_reply_summary_counts_the_all_at_once_habit():
    rows = [{"expected_calls": e, "calls": n} for e, n in ((1, 1), (1, 4), (1, 0), (0, 0), (0, 1))]
    assert traces.summarize_first_replies(rows) == {
        "cases_that_need_tools": 3,
        "one_call": 1,
        "several_calls": 1,
        "no_call": 1,
        "cases_that_need_no_tools": 2,
        "called_a_tool_anyway": 1,
    }


def fake_mac(folder, *runs):
    """A copy of the Mac scripts with one made-up download per run. The converter only stops."""
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    names = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    scripts = folder / "smoke_test"
    downloads = folder / "downloads"
    for path in (scripts, downloads, folder / "bin"):
        path.mkdir(parents=True)
    (folder / "bin" / "activate").write_text(f'PATH="{Path(sys.executable).parent}:$PATH"\n')
    for run in runs:
        manifest = {"model_commit": "abc", "fingerprint": {"run_name": run, "model_id": "toy/base"}}
        files = {
            "merged/model.safetensors": struct.pack("<Q", len(header)) + header + bytes(4),
            "manifest.json": json.dumps(manifest),
            "reference.jsonl": "",
            "contract.json": "{}",
        }
        files |= {f"merged/{name}": "{}" for name in names}
        with zipfile.ZipFile(downloads / f"{run}.zip", "w") as z:
            for name, content in files.items():
                z.writestr(f"{run}/{name}", content)
    for name in ("run_mac.sh", "run_validation.sh", "run_final_test.sh", "serve_lib.sh", "describe_model.py"):
        shutil.copy(HERE.parent / name, scripts)
    (scripts / "mac_convert.py").write_text("raise SystemExit('converting')")
    return folder


def run_script(folder, name, *args, **env):
    env = os.environ | {"DOWNLOADS": str(folder / "downloads"), "VENV": str(folder)} | env
    command = ["bash", folder / "smoke_test" / name, *args]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
    return done.stdout


def test_mac_script_refuses_another_runs_download(tmp_path):
    assert "converting" in run_script(fake_mac(tmp_path / "right", "main-2"), "run_mac.sh", "main-2")
    output = run_script(fake_mac(tmp_path / "wrong", "main-1"), "run_mac.sh", "main-2")
    assert "from run main-1, not main-2" in output
    assert "converting" not in output


def test_mac_script_uses_every_zip_that_drive_split_the_folder_into(tmp_path):
    """Drive can put config.json in a small zip of its own."""
    downloads = fake_mac(tmp_path, "main-1") / "downloads"
    with zipfile.ZipFile(downloads / "main-1.zip") as whole:
        for name in whole.namelist():
            with zipfile.ZipFile(downloads / f"part-{Path(name).name}.zip", "w") as part:
                part.writestr(name.removeprefix("main-1/"), whole.read(name))
    (downloads / "main-1.zip").unlink()
    for name in ("contract.json", "manifest.json"):  # downloaded as single files
        with zipfile.ZipFile(downloads / f"part-{name}.zip") as part:
            part.extract(name, downloads)
    assert "converting" in run_script(tmp_path, "run_mac.sh", "main-1")


def test_mac_script_refuses_two_downloaded_models(tmp_path):
    output = run_script(fake_mac(tmp_path, "main-1", "smoke-1"), "run_mac.sh", "main-1")
    assert "2 downloads hold a model" in output
    assert "converting" not in output


FAKE_SERVER = """
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

ANSWER = {"decision": "escalate", "reason_code": "OVER_LIMIT", "evidence_ids": [],
          "unknown_facts": [], "conflicting_facts": [], "explanation": "toy"}
posts = 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"data": [{"id": "fraud-agent", "root": sys.argv[1]}]})

    def do_POST(self):
        global posts
        posts += 1
        if posts == int(os.environ["DIE_AT"]):
            os._exit(1)
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply({"choices": [{"message": {"content": json.dumps(ANSWER), "tool_calls": []}}]})


HTTPServer(("127.0.0.1", int(os.environ["PORT"])), Handler).serve_forever()
"""


def add_stand_ins(folder):
    """Stand-ins for the models, the server and the converter, so a whole script can run."""
    scripts = folder / "smoke_test"
    for name in ("agent", "contract", "evaluator"):
        shutil.copytree(HERE.parent.parent / name, folder / name)
    convert = "import pathlib, sys\np = pathlib.Path(sys.argv[2])\np.mkdir()\n"
    (scripts / "mac_convert.py").write_text(convert + "[(p / f).write_text('{}') for f in ('conversion.json', 'config.json', 'chat_template.jinja', 'model.safetensors')]")
    (scripts / "mac_check.py").write_text("print('PASSED')")
    (scripts / "fake_server.py").write_text(FAKE_SERVER)
    (scripts / "mac_serve.sh").write_text(f'#!/bin/bash\nexec "{sys.executable}" fake_server.py "$1"\n')
    (scripts / "mac_serve.sh").chmod(0o755)
    with open(folder / "bin" / "activate", "a") as f:
        f.write("hf() { mkdir -p models/base; }\n")
    (folder / ".venv-agent" / "bin").mkdir(parents=True)
    (folder / ".venv-agent" / "ready").touch()
    python = folder / ".venv-agent" / "bin" / "python"
    python.write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)


def toy_cases(path, prefix, count):
    summary = {name: "toy" for name in ("payment_id", "account_id", "device_id", "shipping_address_id")}
    summary |= {"amount_usd": 9000, "authorized_at": "2026-01-01T00:00:00Z"}
    notes = {"get_case_notes": [{"as_of": "2026-01-01T00:00:00Z", "notes": []}]}
    cases = [{"case_summary": {"case_id": f"{prefix}-{i}"} | summary, "tool_results": notes} for i in range(count)]
    path.write_text("".join(json.dumps(c) + "\n" for c in cases))
    return traces.sha256_file(path)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def test_validation_continues_after_the_server_dies(tmp_path):
    """The whole script with stand-ins for the models, the server and the converter."""
    fake_mac(tmp_path, "main-1")
    add_stand_ins(tmp_path)
    cases_sha = toy_cases(tmp_path / "downloads" / "validation (1).jsonl", "toy", 4)
    env = {"PORT": free_port(), "POLL": "1", "CASES_SHA": cases_sha, "WITHOUT_FACTS": "1"}

    output = run_script(tmp_path, "run_validation.sh", DIE_AT="3", **env)
    results = tmp_path / "runs" / "validation-main-1"
    assert "Run the same command again" in output
    assert len((results / "tuned" / "reviews.jsonl").read_text().splitlines()) == 2

    output = run_script(tmp_path, "run_validation.sh", DIE_AT="0", **env)
    assert "already converted and checked" in output
    assert "DONE" in output
    for name, folder in (("tuned", "main-1-8bit"), ("prompted", "base-8bit"), ("prompted-without-facts", "base-8bit")):
        rows = [json.loads(r) for r in (results / name / "results.jsonl").read_text().splitlines()]
        assert [r["service"]["case_id"] for r in rows] == [f"toy-{i}" for i in range(4)]
        assert {r["service"]["model_version"] for r in rows} == {folder}
        assert json.loads((results / name / "run.json").read_text())["served_model"] == f"models/{folder}"
    with zipfile.ZipFile(tmp_path / "downloads" / "validation-main-1-results.zip") as z:
        assert {f"validation-main-1/{f}" for f in ("prompted/results.jsonl", "models.json", "code_commit")} <= set(z.namelist())
    versions = [json.loads((results / f / "run.json").read_text())["config"]["used"]["record_facts"]
                for f in ("prompted", "prompted-without-facts")]
    assert versions == [True, False]


def test_validation_can_let_the_service_fetch_records(tmp_path):
    fake_mac(tmp_path, "main-1")
    add_stand_ins(tmp_path)
    cases_sha = toy_cases(tmp_path / "downloads" / "validation.jsonl", "toy", 2)
    env = {"PORT": free_port(), "POLL": "1", "CASES_SHA": cases_sha, "LOOKUPS": "fill_gaps account_first"}
    output = run_script(tmp_path, "run_validation.sh", "main-1", "lookups", DIE_AT="0", **env)
    assert "DONE" in output, output
    for model in ("tuned", "prompted"):
        for way in ("fill_gaps", "account_first"):
            run = tmp_path / "runs" / "validation-main-1-lookups" / f"{model}-{way}" / "run.json"
            assert json.loads(run.read_text())["config"]["used"]["lookups"] == way
    assert (tmp_path / "downloads" / "validation-main-1-lookups-results.zip").exists()


def test_final_test_runs_only_when_frozen_and_never_repeats_a_case(tmp_path):
    fake_mac(tmp_path)
    add_stand_ins(tmp_path)
    models = tmp_path / "smoke_test" / "models"
    for name in ("main-2-8bit", "base-8bit"):
        (models / name).mkdir(parents=True)
        for file in ("conversion.json", "config.json", "chat_template.jinja", "model.safetensors"):
            (models / name / file).write_text('{"bits": 8}')
    (models / "main-2").mkdir()
    (models / "main-2" / "manifest.json").write_text("{}")
    config = tmp_path / "gate" / "config.json"
    config.parent.mkdir()
    config.write_text('{"gate_config": {"thresholds_status": "placeholder"}}')
    (tmp_path / ".gitignore").write_text("runs/\nmodels/\ndownloads/\n.venv-agent/\n__pycache__/\n")

    def commit():
        for command in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.com",
                                                      "-c", "commit.gpgsign=false", "commit", "-qm", "toy"]):
            subprocess.run(["git", *command], cwd=tmp_path, check=True)

    commit()
    downloads = tmp_path / "downloads"
    env = {"PORT": free_port(), "POLL": "1", "HOLDOUT_SHA": toy_cases(downloads / "holdout.jsonl", "toy-h", 3),
           "CHALLENGE_SHA": toy_cases(downloads / "challenge.jsonl", "toy-c", 2),
           "SUPPLEMENTARY_SHA": toy_cases(downloads / "supplementary.jsonl", "toy-s", 1)}

    def run(die_at="0"):
        return run_script(tmp_path, "run_final_test.sh", "main-2", DIE_AT=die_at, **env)

    assert "limits in gate/config.json are not final" in run()
    config.write_text('{"gate_config": {"thresholds_status": "final"}}')
    assert "files were changed on this Mac" in run()
    commit()
    assert "run_validation.sh main-2" in run()
    (models / "main-2-checked").touch()

    assert "continue from the last finished case" in run(die_at="3")
    results = tmp_path / "runs" / "final-main-2"
    first = (results / "tuned-holdout" / "reviews.jsonl").read_text()
    assert len(first.splitlines()) == 2

    weights = models / "main-2-8bit" / "model.safetensors"
    good = weights.read_text()
    weights.write_text("another model")
    assert "A model differs" in run()
    weights.write_text(good)
    (tmp_path / "agent" / "README.md").write_text("changed")
    commit()
    assert "The code changed since this test began" in run()
    subprocess.run(["git", "reset", "-q", "--hard", "HEAD~1"], cwd=tmp_path, check=True)

    assert "DONE" in run()
    assert (results / "tuned-holdout" / "reviews.jsonl").read_text().startswith(first)
    for folder, prefix, count, model in (
        ("tuned-holdout", "toy-h", 3, "main-2-8bit"), ("tuned-challenge", "toy-c", 2, "main-2-8bit"),
        ("prompted-holdout", "toy-h", 3, "base-8bit"), ("prompted-challenge", "toy-c", 2, "base-8bit"),
        ("tuned-supplementary", "toy-s", 1, "main-2-8bit"), ("prompted-supplementary", "toy-s", 1, "base-8bit"),
    ):
        rows = [json.loads(r) for r in (results / folder / "results.jsonl").read_text().splitlines()]
        assert [r["service"]["case_id"] for r in rows] == [f"{prefix}-{i}" for i in range(count)]
        assert {r["service"]["model_version"] for r in rows} == {model}
    with zipfile.ZipFile(downloads / "final-main-2-results.zip") as z:
        assert {"final-main-2/models.json", "final-main-2/code_commit"} <= set(z.namelist())


def test_notebook_is_up_to_date():
    assert build_notebook.NOTEBOOK.read_text(encoding="utf-8") == build_notebook.build()
    training = build_notebook.TRAINING_NOTEBOOK.read_text(encoding="utf-8")
    assert training == build_notebook.build_training()


def sent_back(number):
    """A toy trace whose first answer came too early and was sent back."""
    record = toy.trace(number)
    opening, (call, reply, final) = record["messages"][:-3], record["messages"][-3:]
    early = {**final, "train": False}
    return {**record, "second_look": "missing", "messages": [
        *opening, early, {"role": "user", "content": "Check again."}, call, reply, final]}


def test_an_answer_that_was_sent_back_is_seen_but_not_learned(tmp_path, contract):
    records = [toy.trace(0), sent_back(0), toy.trace(1)]
    train, _ = traces.load_traces(write_traces(tmp_path, records), *contract, eval_count=1)
    assert [r["id"] for r in train] == ["toy-0", "toy-0/second-look"]
    messages = train[1]["messages"]
    assert messages[2]["content"] == messages[-1]["content"], "both answers are in schema order"
    item = traces.encode_trace(CharTokenizer(), messages, contract[0])
    labelled = "".join(chr(t) for t in item["labels"] if t != -100)
    assert labelled == f'{json.dumps(messages[4]["tool_calls"])}\x03{messages[6]["content"]}""\x03'


@pytest.mark.parametrize("position, value, error", [(2, None, "must be marked"), (-1, False, "one to learn from")])
def test_second_look_marks_are_checked(tmp_path, contract, position, value, error):
    record = sent_back(0)
    record["messages"][position] = {**record["messages"][position], "train": value}
    with pytest.raises(traces.TraceError, match=error):
        traces.load_traces(write_traces(tmp_path, [record, toy.trace(1)]), *contract, eval_count=1)
