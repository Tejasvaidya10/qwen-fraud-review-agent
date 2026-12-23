"""Tests that need no GPU, model or server: python -m pytest smoke_test/tests"""

import json
import sys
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
    assert list(json.loads(final)) == list(toy.SCHEMAS["recommendation"]["properties"])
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


def test_notebook_is_up_to_date():
    assert build_notebook.NOTEBOOK.read_text(encoding="utf-8") == build_notebook.build()
