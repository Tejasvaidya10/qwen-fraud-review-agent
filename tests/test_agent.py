"""The loop, model client, HTTP service and batch run, against stand-ins for Qwen."""

import asyncio
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import ANY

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
from evaluator.contract import answer_schema, as_text, note_reading, prompt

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
    notes = record["tool_results"][N][0]
    assert told["content"] == as_text(policy.with_facts(record["case_summary"], {N: notes}, notes)) and "é" in told["content"]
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


GAPS = replace(FAST, lookups="fill_gaps")
A, N = policy.ACCOUNT, policy.NOTES
NOT_CLEARED = answer("escalate", "NOT_CLEARED", note_facts={"S3": False, "C1": False, "M4": None})
APPROVE = answer("approve", "ESTABLISHED_PATTERN", "HIST-0001", "DEV-0001", "ACCT-0001")


def test_a_missing_record_that_matters_is_fetched_and_the_model_answers_again():
    steps = call(H), call(D), call(N), NOT_CLEARED, APPROVE
    result, model = run(make(), *steps, config=GAPS)
    assert result.recommendation == json.loads(APPROVE) and result.usable
    assert outcomes(result) == [(H, "ok"), (D, "ok"), (N, "ok"), (A, "ok")] and result.service_lookups == [A]
    assert result.early_recommendation["reason_code"] == "NOT_CLEARED"
    # The early answer is gone, and the fetched record looks like any other call.
    assert [m["role"] for m in model.asked[-1][0]] == ["system", "user"] + ["assistant", "tool"] * 4
    result, _ = run(make(), *steps)
    assert result.recommendation["reason_code"] == "NOT_CLEARED" and result.service_lookups == []


def test_a_record_that_cannot_matter_is_not_fetched():
    # Two linked fraud accounts and four attempts already decide it.
    decline = answer("decline", "CORROBORATED_RISK", "DEV-0001", note_facts={"S3": False, "C1": False, "M4": None})
    result, _ = run(make(linked=2, attempts=5), call(H), call(D), call(N), decline, config=GAPS)
    assert result.service_lookups == [] and result.early_recommendation is None
    over = run(make(amount=6000), answer("escalate", "OVER_LIMIT"), config=GAPS)[0]
    assert over.tool_calls == []


def test_fetching_keeps_the_tool_budget_and_retries_once():
    result, _ = run(make(retry=[A]), call(H), call(D), call(N), NOT_CLEARED, APPROVE, config=GAPS)
    assert outcomes(result)[3:] == [(A, "timeout"), (A, "ok")] and result.service_lookups == [A, A]
    tight = replace(GAPS, max_tool_calls=3)
    result, _ = run(make(), call(H), call(D), call(N), NOT_CLEARED, config=tight)
    assert len(result.tool_calls) == 3 and result.service_lookups == []


@pytest.mark.parametrize("step", ["not JSON", ModelError("rejected")])
def test_the_early_answer_stands_if_no_valid_one_follows(step):
    result, _ = run(make(), call(H), call(D), call(N), NOT_CLEARED, step, config=GAPS)
    assert result.status == "completed" and result.recommendation["reason_code"] == "NOT_CLEARED"


def test_the_account_can_be_fetched_before_the_model_starts():
    first = replace(FAST, lookups="account_first")
    result, model = run(make(), ESCALATE, config=first)
    assert outcomes(result) == [(A, "ok")] and result.service_lookups == [A]
    assert [m["role"] for m in model.asked[0][0]] == ["system", "user", "assistant", "tool"]
    assert run(make(amount=6000), ESCALATE, config=first)[0].tool_calls == []


def test_the_service_fetches_nothing_by_default():
    assert load_config().lookups == "model"


def test_results_carry_the_facts_from_every_record_so_far():
    record = make(linked=2, attempts=5, ip="FR", changed=10, first_seen=1, stale=[H], retry=[policy.ACCOUNT])
    steps = [call(H), call(D), call(policy.ACCOUNT), call(policy.ACCOUNT)]
    result, _ = run(record, *steps, ESCALATE)
    history, device, failed, account = (json.loads(m["content"]) for m in result.messages if m["role"] == "tool")
    unknown = dict.fromkeys(("S1", "S2", "M1", "M2", "M3", "C2", "ip_country_differs"))
    assert history["record_facts"] == {"record_usable": False, **unknown}
    assert device["record_facts"] == {"record_usable": True, **unknown, "S1": True, "M3": True, "C2": False}
    assert "record_facts" not in failed
    assert account["record_facts"] == device["record_facts"] | {"S2": True, "ip_country_differs": True}


def test_note_facts_are_kept_apart_from_the_recommendation():
    facts = {"S3": True, "C1": False, "M4": None}
    text = json.dumps({"note_facts": facts, **json.loads(GOOD)})
    result, _ = run(case_with_note(), call(N), text)
    assert result.usable and result.note_facts == facts and result.recommendation == json.loads(GOOD)
    assert result.gate_row()["recommendation"] == json.loads(GOOD) and result.messages[-1]["content"] == text
    assert list(answer_schema()["properties"])[0] == "note_facts"


def test_record_facts_can_be_left_out_of_results_and_prompt():
    result, _ = run(make(), call(H), ESCALATE, config=replace(FAST, record_facts=False))
    assert "record_facts" not in result.messages[3]["content"]
    full, short = prompt()[0], prompt(record_facts=False)[0]
    assert "ecord_facts" in full and "ecord_facts" not in short and "Record facts" not in short
    assert short.endswith("Decide from those.") and set(short.split("\n\n")[:-1]) < set(full.split("\n\n"))
    assert client(lambda r: None, record_facts=False).system_prompt == short


REREAD = replace(FAST, reread_notes=True)
CHECKED = "FIXTURE id ok, "


def reading(identity, says):
    return json.dumps({"identity_check": identity, "customer_says": says})


@pytest.mark.parametrize("answer_to_note,problems", [
    (reading("ID  OK", "did_not_make_it"), []),
    (reading(None, "did_not_make_it"), ["note_reading_disagrees"]),
    (reading("", "did_not_make_it"), ["note_reading_disagrees"]),
    (reading("not in the note", "did_not_make_it"), ["note_reading_disagrees"]),
    (reading("id ok", "made_it"), ["note_reading_disagrees"]),
    (reading("id ok", "unclear"), ["note_reading_disagrees"]),
    (reading("id ok", "maybe"), ["note_reading_unusable"]),
    ("junk", ["note_reading_unusable"]), (None, ["note_reading_unusable"])])
def test_a_decision_needs_a_second_reading_that_agrees(answer_to_note, problems):
    result, model = run(case_with_note(CHECKED), call(N), GOOD, config=REREAD, reading=answer_to_note)
    assert result.problems == problems and result.usable == (not problems)
    assert model.read == [CHECKED] and result.recommendation == json.loads(GOOD)
    assert result.model_calls == 3 and list(result.note_readings) == ["NOTE-0000"]


def test_a_denial_found_only_by_the_second_reading_stops_an_approval():
    approve = answer("approve", "ESTABLISHED_PATTERN", "HIST-0001", "DEV-0001", "ACCT-0001")
    steps = [call(t) for t in policy.TOOLS]
    for says, found in (("unclear", []), ("did_not_make_it", ["note_reading_disagrees"])):
        result, _ = run(case_with_note(CHECKED), *steps, approve, config=REREAD, reading=reading("id ok", says))
        assert result.problems == found


@pytest.mark.parametrize("options", [{"role": "customer"}, {"payment_id": None}, {"payment_id": "PAY9"}])
def test_only_staff_notes_about_this_payment_are_read_again(options):
    approve = answer("approve", "ESTABLISHED_PATTERN", "HIST-0001", "DEV-0001", "ACCT-0001")
    result, model = run(case_with_note(**options), *[call(t) for t in policy.TOOLS], approve, config=REREAD)
    assert result.usable and model.read == []


def test_escalations_need_no_second_reading_and_a_note_is_read_once():
    assert run(case_with_note(), call(N), ESCALATE, config=REREAD)[1].read == []
    both = replace(REREAD, second_look=True)
    result, model = run(case_with_note(CHECKED), call(N), GOOD, config=both, reading=reading(None, "unclear"))
    assert model.read == [CHECKED] and result.first_recommendation and not result.usable
    assert result.first_problems == ["note_reading_disagrees"] and 0 <= result.note_reading_ms <= result.latency_ms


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


def test_a_note_is_read_without_tools_or_the_case():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return chat({"role": "assistant", "content": "x"})

    assert asyncio.run(client(handler).read_note("FIXTURE")) == "x"
    system, schema = note_reading()
    assert bodies[0]["messages"] == [{"role": "system", "content": system}, {"role": "user", "content": "FIXTURE"}]
    assert "tools" not in bodies[0] and bodies[0]["response_format"]["json_schema"]["schema"] == schema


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
    config = replace(load_config(), reread_notes=False)  # the fixtures' notes say nothing
    return asyncio.run(batch.run(case_file, out, config, versions, model))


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


def test_every_note_can_be_read_without_changing_a_result(tmp_path):
    path = tmp_path / "FIXTURE.jsonl"
    record = case_with_note(CHECKED, retry=[N])
    path.write_text(json.dumps(record) + "\n")
    config = replace(load_config(), second_look=False)
    for name, all_notes in (("off", False), ("on", True)):
        model = ScriptedModel(ESCALATE, reading=reading(None, "unclear"))
        asyncio.run(batch.run(path, tmp_path / name, config, VERSIONS, model, all_notes))
        row = json.loads((tmp_path / name / "reviews.jsonl").read_text())
        assert model.read == [CHECKED] * all_notes
        assert row.get("all_note_readings") == ({"NOTE-0000": {"answer": reading(None, "unclear"), "ms": ANY}}
                                                if all_notes else None)
        assert "note" not in "".join(json.loads((tmp_path / name / "results.jsonl").read_text()))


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
