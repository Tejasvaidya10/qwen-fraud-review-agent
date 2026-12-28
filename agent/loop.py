"""The investigation loop, shared by the service and the batch evaluation."""

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field

from agent import checks
from agent.common import Config, Versions, event
from agent.model import ModelError
from agent.tools import UNPARSED, Case, CaseTools
from evaluator import policy
from evaluator.contract import as_text

# Says that a check failed, never which answer would pass it.
SECOND_LOOK = (
    "The service checked this recommendation against the rules and the records returned in this review. "
    "The evidence you cited does not support this decision and reason code. Check each fact against the "
    "records again, and call a tool if a record is missing. Then reply with only the recommendation JSON.")


@dataclass
class Review:
    service: dict
    review_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "error"  # completed, invalid_output, timeout or error
    recommendation: dict | None = None  # the model's last answer, even if it fails a check
    first_recommendation: dict | None = None  # set when a second look replaced this answer
    problems: list[str] = field(default_factory=list)
    first_problems: list[str] | None = None  # why the first answer got a second look
    early_recommendation: dict | None = None  # set when the service fetched a missing record and asked again
    service_lookups: list[str] = field(default_factory=list)  # which of tool_calls the service made itself
    tool_calls: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    model_calls: int = 0
    note_facts: dict | None = None  # what the model says it read in the notes, taken off the recommendation
    note_readings: dict[str, dict | None] = field(default_factory=dict)  # by evidence ID, from the separate question
    note_reading_ms: float = 0  # part of latency_ms
    dropped_tool_requests: int = 0  # asked for in one reply, beyond the budget, and never run
    latency_ms: float = 0

    @property
    def usable(self) -> bool:
        return self.status == "completed" and not self.problems

    def gate_row(self) -> dict:
        """One line of results.jsonl, as gate/schemas/case_result.schema.json defines it."""
        return {k: getattr(self, k) for k in ("service", "status", "recommendation", "problems", "tool_calls",
                                              "dropped_tool_requests", "latency_ms")}


def _object(text) -> dict | None:
    """Parse a JSON object, or return None."""
    def refuse(name):
        raise ValueError(name)
    try:
        value = json.loads(text, parse_constant=refuse)
    except (TypeError, ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _answer(text) -> tuple[dict | None, dict | None]:
    """Split a reply into note_facts and the contract's recommendation. A reply without note_facts is accepted."""
    value = _object(text)
    return (value.pop("note_facts", None), value) if value else (None, value)


async def review(case: Case, model, config: Config, versions: Versions) -> Review:
    """Investigate one case. Always returns, whatever the model or a tool does."""
    case_id = case.summary["case_id"]
    result = Review(service=versions.for_case(case_id))
    tools = CaseTools(case, config.tool_timeout_s)
    result.tool_calls = tools.calls
    event("review_started", review_id=result.review_id, **result.service)
    started = time.perf_counter()
    try:
        async with asyncio.timeout(config.case_timeout_s):
            result.messages += [{"role": "system", "content": model.system_prompt},
                                {"role": "user", "content": as_text(case.summary)}]
            if config.lookups == "account_first" and case.summary["amount_usd"] < policy.AMOUNT_LIMIT:
                await _fetch(policy.ACCOUNT, tools, config, result)
            await _judge(await _investigate(model, tools, config, result), case, model, tools, config, result)
            if config.lookups == "fill_gaps":
                await _fill_gaps(case, model, tools, config, result)
            if config.second_look and result.status == "completed" and result.problems:
                await _look_again(case, model, tools, config, result)
    except TimeoutError:
        result.status, result.problems = "timeout", ["case_timeout"]
    except ModelError as e:
        result.status = "timeout" if e.kind == "timeout" else "error"
        result.problems = [f"model_{e.kind}"]
        event("model_failure", review_id=result.review_id, detail=str(e))
    result.latency_ms = round((time.perf_counter() - started) * 1000, 1)
    event("review_finished", review_id=result.review_id, case_id=case_id, status=result.status,
          decision=(result.recommendation or {}).get("decision") if result.usable else None,
          problems=result.problems, tool_calls=len(tools.calls), model_calls=result.model_calls,
          latency_ms=result.latency_ms)
    return result


async def _fetch(tool, tools, config, result):
    """Fetch a record for the model, retrying once. It is shown like a call the model made itself."""
    arguments = json.dumps({"case_id": tools.summary["case_id"]})
    while len(tools.calls) < config.max_tool_calls and tools.attempts.get(tool, 0) < policy.MAX_ATTEMPTS:
        result.service_lookups.append(tool)
        await _run_calls([{"function": {"name": tool, "arguments": arguments}}], "", tools, result.messages,
                         config.record_facts)
        if "error" not in tools.results[tool]:
            break


async def _fill_gaps(case, model, tools, config, result):
    """While a record that could change the outcome is missing, fetch it and let the model answer again.

    The early answer is taken out of the conversation, so the model does not have to argue against itself.
    """
    while result.status == "completed" and len(tools.calls) < config.max_tool_calls and (missing := checks.missing_records(
            case.summary, tools.results, tools.attempts, result.note_facts, result.note_readings)):
        early = result.recommendation, result.problems, result.note_facts
        result.messages.pop()
        result.early_recommendation = result.early_recommendation or early[0]
        await _fetch(missing[0], tools, config, result)
        try:
            await _judge(await _investigate(model, tools, config, result), case, model, tools, config, result)
        except ModelError as e:
            if e.kind != "rejected":
                raise
            result.status = "error"
        if result.status != "completed":
            result.status, (result.recommendation, result.problems, result.note_facts) = "completed", early
            return


async def _look_again(case, model, tools, config, result):
    """Ask once more after a failed check. The first answer stands if no valid one follows."""
    first, problems = result.recommendation, result.problems
    result.first_problems = problems
    result.messages.append({"role": "user", "content": SECOND_LOOK})
    try:
        await _judge(await _investigate(model, tools, config, result), case, model, tools, config, result)
    except ModelError as e:
        if e.kind != "rejected":  # rejected: for example, the conversation no longer fits
            raise
        result.status = "error"
    if result.status == "completed":
        result.first_recommendation = first
    else:
        result.status, result.recommendation, result.problems = "completed", first, problems


async def _investigate(model, tools, config, result) -> str | None:
    """Let the model call tools until it answers or the budget runs out. Returns its answer."""
    messages = result.messages

    async def ask(final):
        result.model_calls += 1
        return await model.complete(messages, final)

    while (left := config.max_tool_calls - len(tools.calls)) > 0:
        reply = await ask(final=False)
        text, calls = reply.get("content") or "", reply.get("tool_calls") or []
        if not calls and "<tool_call>" in text:
            # The server could not parse the call. Say so, and count it, so this cannot repeat for ever.
            calls = [{"function": {"name": UNPARSED, "arguments": ""}}]
            text = ""
        if not calls:
            if checks.matches_schema(_answer(text)[1]):
                messages.append({"role": "assistant", "content": text})
                return text
            break
        result.dropped_tool_requests += max(0, len(calls) - left)
        await _run_calls(calls[:left], text, tools, messages, config.record_facts)
    # Same prompt, but the server now allows nothing except the recommendation format.
    text = (await ask(final=True)).get("content")
    messages.append({"role": "assistant", "content": text or ""})
    return text


async def _run_calls(calls, text, tools, messages, record_facts):
    asked = {"role": "assistant", "content": text, "tool_calls": []}
    messages.append(asked)
    for call in calls:
        name, arguments = call["function"]["name"], _object(call["function"]["arguments"])
        call_id = f"call_{len(tools.calls)}"
        # The server rejects history whose arguments are not an object, so a bad one is shown as {}.
        asked["tool_calls"].append({"id": call_id, "type": "function", "function": {
            "name": name, "arguments": as_text(arguments or {})}})
        response = await tools.call(name, arguments)
        messages.append({"role": "tool", "tool_call_id": call_id, "content": as_text(
            policy.with_facts(tools.summary, tools.results, response) if record_facts else response)})


async def _judge(text, case, model, tools, config, result):
    result.note_facts, result.recommendation = _answer(text)
    if not checks.matches_schema(result.recommendation):
        result.status, result.problems = "invalid_output", ["not_a_valid_recommendation"]
        return
    result.status = "completed"
    result.problems = checks.problems(result.recommendation, case.summary, tools.results, tools.seen_ids)
    if config.reread_notes and not result.problems and result.recommendation["decision"] != "escalate":
        for note in checks.payment_notes(case.summary, tools.results):
            if note["evidence_id"] not in result.note_readings:
                started = time.perf_counter()
                result.model_calls += 1
                result.note_readings[note["evidence_id"]] = _object(await model.read_note(note["text"]))
                result.note_reading_ms += round((time.perf_counter() - started) * 1000, 1)
        result.problems = checks.reading_problems(result.recommendation, case.summary, tools.results,
                                                  result.note_readings)
