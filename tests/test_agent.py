"""The loop, model client, HTTP service and batch run, against stand-ins for Qwen."""

import asyncio
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import httpx2
import pytest
from agent_fixtures import (
    ESCALATE,
    FAST,
    VERSIONS,
    D,
    H,
    N,
    ScriptedModel,
    answer,
    call,
    case_with_note,
    outcomes,
    run,
)
from fastapi.testclient import TestClient
from test_evaluator import make, make_trace, random_case

from agent import batch, checks
from agent.app import create_app
from agent.common import load_config
from agent.loop import SECOND_LOOK
from agent.model import ModelClient, ModelError
from agent.tools import StoredCase, load_cases
from evaluator import policy
from evaluator.contract import as_text, prompt

sys.path.append(str(Path(__file__).parents[1] / "gate"))
from release_gate import inputs, metrics

GOOD = answer("decline", "CUSTOMER_DENIED", "NOTE-0000")


# Loop

def test_conversation_has_the_shape_of_a_training_trace():
    record = case_with_note("FIXTURE é")
    result, _ = run(record, call(N), GOOD)
    _, user, asked, told, final = result.messages
    assert user == {"role": "user", "content": as_text(record["case_summary"])}
    assert asked["content"] == "" and asked["tool_calls"][0]["function"]["name"] == N
    assert told["content"] == as_text(record["tool_results"][N][0]) and "é" in told["content"]
    assert final["content"] == GOOD and result.usable and result.model_calls == 2


def test_several_calls_in_one_reply_run_in_order():
    result, model = run(make(), [call(H), call(D)], ESCALATE)
    assert outcomes(result) == [(H, "ok"), (D, "ok")]
    ids = [c["id"] for c in model.asked[-1][0][2]["tool_calls"]]
    assert ids == [m["tool_call_id"] for m in model.asked[-1][0] if m["role"] == "tool"]


def test_an_approval_that_skips_the_account_needs_a_cited_travel_note():
    """Only the account or a travel note can explain the IP country, so one of them must be cited."""
    case = make(meanings=["travel_confirmed"])
    A, N = policy.ACCOUNT, policy.NOTES
    seen = {H: "HIST-0001", D: "DEV-0001", A: "ACCT-0001", N: "NOTE-0000"}

    def problems(called, cited):
        rec = json.loads(answer("approve", "ESTABLISHED_PATTERN", *(seen[t] for t in cited)))
        results = {t: case["tool_results"][t][0] for t in called}
        return checks.problems(rec, case["case_summary"], results, {seen[t] for t in called})

    assert problems([H, D, N], [H, D]) == ["evidence_does_not_support_decision"]
    assert problems([H, D, N], [H, D, N]) == []
    assert problems([H, D, A, N], [H, D, A]) == []


def test_answered_tool_is_not_run_again():
    assert outcomes(run(make(), call(H), call(H), ESCALATE)[0]) == [(H, "ok"), (H, "not_permitted")]


UNSUPPORTED = answer("decline", "CORROBORATED_RISK", "DEV-0001")


def second_look(*steps):
    return run(make(), call(D), UNSUPPORTED, *steps, config=replace(FAST, second_look=True))


def test_a_failed_check_gives_the_model_one_more_try():
    result, model = second_look(call(H), ESCALATE)
    assert result.usable and result.recommendation == json.loads(ESCALATE)
    assert result.first_recommendation == json.loads(UNSUPPORTED)
    assert outcomes(result) == [(D, "ok"), (H, "ok")]
    asked = model.asked[-1][0]
    assert [m["role"] for m in asked[-4:]] == ["assistant", "user", "assistant", "tool"]


def test_the_second_look_does_not_name_an_answer():
    codes = {c for group in checks.SPEC["allowed_reason_codes"].values() for c in group}
    assert not [w for w in ({"approve", "decline", "escalate"} | codes) if w.lower() in SECOND_LOOK.lower()]


def test_a_second_failure_is_withheld_without_a_third_try():
    result, model = second_look(UNSUPPORTED)
    assert result.problems == ["evidence_does_not_support_decision"] and not result.usable
    assert len(model.asked) == 3


@pytest.mark.parametrize("step", ["not JSON", ModelError("rejected")])
def test_the_first_answer_stands_if_the_second_is_unusable(step):
    result, _ = second_look(step)
    assert (result.status, result.recommendation) == ("completed", json.loads(UNSUPPORTED))
    assert not result.usable and result.first_recommendation is None


def test_an_answer_that_passes_gets_no_second_look():
    result, model = run(make(), ESCALATE, config=replace(FAST, second_look=True))
    assert result.usable and len(model.asked) == 1


def test_correct_recommendations_are_never_withheld():
    """Follow the policy on random cases. The checks must accept every right answer."""
    rng, decided = random.Random(5), 0
    for n in range(1500):
        record = random_case(rng, n)
        results, seen = {}, set()
        for m in make_trace(record, rng)["messages"]:
            if m["role"] == "tool":
                r = json.loads(m["content"])
                results[m["name"]] = r
                seen |= {r["evidence_id"]} if "evidence_id" in r else {x["evidence_id"] for x in r.get("notes", [])}
        rec = json.loads(make_trace(record, rng)["messages"][-1]["content"]) | {"evidence_ids": sorted(seen)}
        assert checks.problems(rec, record["case_summary"], results, seen) == []
        decided += rec["decision"] != "escalate"
    assert decided > 200


# Model client

def client(handler, **options):
    return ModelClient(transport=httpx2.MockTransport(handler), **options)


def chat(message):
    return httpx2.Response(200, json={"choices": [{"message": message}]})


def test_request_matches_the_smoke_test_server():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return chat({"role": "assistant", "content": "x"})

    model = client(handler)
    asyncio.run(model.complete([], final=False))
    asyncio.run(model.complete([], final=True))
    assert [b["tool_choice"] for b in bodies] == ["auto", "none"]
    assert all(b["tools"] == prompt()[1] and b["temperature"] == 0 for b in bodies)
    assert all(b["parallel_tool_calls"] is False for b in bodies)  # one tool at a time, whichever model is served
    assert "response_format" not in bodies[0] and bodies[1]["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize("replies,kind,sent", [
    ([500, 200], None, 2), ([500, 500, 200], "rejected", 2), ([400, 200], "rejected", 1),
    ([httpx2.ConnectError("x"), 200], None, 2), ([httpx2.ConnectError("x")] * 3, "unreachable", 2),
    ([httpx2.ReadTimeout("x"), 200], "timeout", 1), (["junk"], "rejected", 1)])
def test_model_retries_are_bounded(replies, kind, sent):
    seen = []

    def handler(request):
        reply = replies[len(seen)]
        seen.append(reply)
        if isinstance(reply, Exception):
            raise reply
        if reply == "junk":
            return httpx2.Response(200, text="junk")
        return chat({"content": "ok"}) if reply == 200 else httpx2.Response(reply)

    if kind:
        with pytest.raises(ModelError) as e:
            asyncio.run(client(handler).complete([], False))
        assert e.value.kind == kind
    else:
        assert asyncio.run(client(handler).complete([], False)) == {"content": "ok"}
    assert len(seen) == sent


# HTTP service

def service(*steps, record=None, model=None):
    cases = {"C0": StoredCase(record or case_with_note())}
    app = create_app(cases, model or ScriptedModel(*steps), FAST, VERSIONS)
    return TestClient(app, base_url="http://127.0.0.1")


def test_service_returns_a_checked_recommendation():
    body = service(call(N), GOOD).post("/reviews", json={"case_id": "C0"}).json()
    assert body["recommendation"] == json.loads(GOOD) and body["needs_human_review"] is False
    assert body["service"] == VERSIONS.for_case("C0") and body["tool_calls"][0]["tool"] == N


@pytest.mark.parametrize("steps,status", [
    ([answer("approve", "CUSTOMER_CONFIRMED", "NOTE-9999")], "completed"), (["junk"], "invalid_output"),
    ([ModelError("unreachable")], "error")])
def test_service_withholds_anything_unchecked(steps, status):
    reply = service(*steps).post("/reviews", json={"case_id": "C0"})
    body = reply.json()
    assert reply.status_code == 200 and body["status"] == status
    assert body["recommendation"] is None and body["needs_human_review"] is True and body["problems"]


@pytest.mark.parametrize("body,code", [
    ({}, 422), ({"case_id": ""}, 422), ({"case_id": "x" * 65}, 422), ({"case_id": "../C0"}, 422), ({"case_id": 0}, 422),
    ({"case_id": "C0\n"}, 422), ({"case_id": "C0", "amount_usd": 1}, 422), ({"case_id": "C404"}, 404)])
def test_service_rejects_bad_input_before_calling_the_model(body, code):
    model = ScriptedModel(ESCALATE)
    assert service(model=model).post("/reviews", json=body).status_code == code
    assert model.asked == []


def test_service_refuses_other_host_names():
    assert service(ESCALATE).get("/health", headers={"Host": "evil.example"}).status_code == 400


def test_service_runs_one_review_at_a_time():
    class Slow(ScriptedModel):
        async def complete(self, messages, final):
            await asyncio.sleep(0.1)
            return await super().complete(messages, final)

    async def both():
        app = create_app({"C0": StoredCase(make())}, Slow(ESCALATE), FAST, VERSIONS)
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app), base_url="http://localhost") as http:
            return await asyncio.gather(*[http.post("/reviews", json={"case_id": "C0"}) for _ in range(2)])

    assert sorted(r.status_code for r in asyncio.run(both())) == [200, 503]


def test_health_reports_the_model_server():
    assert service(ESCALATE).get("/health").json()["served_model"] == "FIXTURE"
    down = client(lambda request: httpx2.Response(500))
    assert service(model=down).get("/health").status_code == 503


# Batch evaluation

class PolicyFollower(ScriptedModel):
    """Plays perfectly by reading the fixtures' answer key, to test the plumbing end to end."""

    def __init__(self, records, down_after=None):
        self.records, self.left = {r["case_summary"]["case_id"]: r for r in records}, down_after

    async def complete(self, messages, final):
        summary = json.loads(messages[1]["content"])
        if self.left is not None and len(messages) == 2:
            if self.left == 0:
                raise ModelError("unreachable")
            self.left -= 1
        results, attempts, seen = {}, {}, []
        calls = [c["function"]["name"] for m in messages if m["role"] == "assistant" for c in m["tool_calls"]]
        for name, m in zip(calls, (m for m in messages if m["role"] == "tool")):
            r = json.loads(m["content"])
            results[name], attempts[name] = r, attempts.get(name, 0) + 1
            seen += [r["evidence_id"]] if "evidence_id" in r else [n["evidence_id"] for n in r.get("notes", [])]
        facts = policy.derive_facts(summary, results, self.records[summary["case_id"]]["hidden"]["note_meanings"])
        useful = policy.useful_tools(summary, facts, results, attempts)
        step = (call(min(useful), summary["case_id"]) if useful
                else answer(*policy.decide(summary["amount_usd"], facts), *seen))
        return await ScriptedModel(step).complete(messages, False)


@pytest.fixture
def case_file(tmp_path):
    rng = random.Random(3)
    records = [random_case(rng, n) for n in range(40)]
    path = tmp_path / "FIXTURE.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path, records


def run_batch(case_file, out, model, versions=VERSIONS):
    return asyncio.run(batch.run(case_file, out, load_config(), versions, model))


def test_batch_results_are_accepted_and_scored_by_the_gate(case_file, tmp_path):
    path, records = case_file
    summary = run_batch(path, tmp_path / "out", PolicyFollower(records))
    assert summary["status"] == {"completed": 40} and summary["withheld_by_service"] == {}
    data = (tmp_path / "out" / "results.jsonl").read_bytes()
    contract = inputs.Contract()
    rows = inputs.load_results(inputs.File(data, "", ""), contract, "FIXTURE")
    measurement = json.loads((Path(inputs.GATE_DIR) / "config.json").read_text())["gate_config"]["measurement"]
    for r in records:
        cid = r["case_summary"]["case_id"]
        label = {"case_id": cid, "is_fraud": False, "critical_evidence": [[]], "required_tools": [],
                 "justified_decisions": [r["hidden"]["decision"]], "justified_reason_codes": [r["hidden"]["reason_code"]]}
        score = metrics.score_case(rows[cid], label, contract, measurement)
        assert score["reason_code_accuracy"][0] and not score["invalid_tool_call_rate"][0]
        assert not score["over_budget_rate"][0] and not score["fabricated_evidence_rate"][0]


def test_batch_continues_after_the_model_server_stops(case_file, tmp_path):
    path, records = case_file
    out = tmp_path / "out"
    with pytest.raises(ModelError):
        run_batch(path, out, PolicyFollower(records, down_after=10))
    saved = out / "reviews.jsonl"
    assert len(saved.read_text().splitlines()) == 10 and not (out / "results.jsonl").exists()
    saved.write_text(saved.read_text() + '{"half')
    assert run_batch(path, out, PolicyFollower(records, down_after=30))["cases"] == 40
    assert len({json.loads(x)["service"]["case_id"] for x in (out / "results.jsonl").read_text().splitlines()}) == 40


def test_batch_does_not_mix_two_models_in_one_folder(case_file, tmp_path):
    path, records = case_file
    run_batch(path, tmp_path / "out", PolicyFollower(records))
    with pytest.raises(ValueError, match="new folder"):
        run_batch(path, tmp_path / "out", PolicyFollower(records), replace(VERSIONS, model_version="other"))


def test_case_file_problems_stop_the_start(tmp_path):
    path = tmp_path / "FIXTURE.jsonl"
    path.write_text((json.dumps(make()) + "\n") * 2)
    with pytest.raises(ValueError, match="twice"):
        load_cases(path)
    record = make()
    record["case_summary"]["note"] = "x"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="note"):
        load_cases(path)
