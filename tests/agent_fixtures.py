"""FIXTURES for testing the service. Not training data: note text is placeholder wording
that says what the test needs, and no real model is involved."""

import asyncio
import json

from test_evaluator import make

from agent.common import Config, Versions, load_config
from agent.loop import review
from agent.tools import StoredCase
from evaluator import policy

VERSIONS = Versions("FIXTURE-model", "FIXTURE-data", load_config().policy_version)
FAST = Config(version="FIXTURE", policy_version="1.0.0", prompt_version="2.1.0", max_tool_calls=8,
              max_reply_tokens=512, tool_timeout_s=0.05, model_timeout_s=1, case_timeout_s=0.5, second_look=False,
              record_facts=True, reread_notes=False)
H, D, A, N = policy.TOOLS


def call(tool, case_id="C0", **extra):
    return {"tool": tool, "arguments": json.dumps({"case_id": case_id, **extra})}


def answer(decision, reason, *ids, **extra):
    return json.dumps({"decision": decision, "reason_code": reason, "evidence_ids": list(ids), "unknown_facts": [],
                       "conflicting_facts": [], "explanation": "FIXTURE", **extra})


ESCALATE = answer("escalate", "INSUFFICIENT_EVIDENCE")


def message(step):
    """A server reply holding tool calls (a dict or list) or text (a string)."""
    if isinstance(step, str):
        return {"role": "assistant", "content": step, "tool_calls": []}
    steps = step if isinstance(step, list) else [step]
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"x{i}", "type": "function", "function": {"name": s["tool"], "arguments": s["arguments"]}}
        for i, s in enumerate(steps)]}


class ScriptedModel:
    """Stands in for Qwen and plays fixed steps, however bad. The last step repeats."""

    system_prompt = "FIXTURE prompt"

    def __init__(self, *steps, reading=None):
        self.steps, self.asked = list(steps), []
        self.reading, self.read = reading, []  # the answer to every question about one note

    async def complete(self, messages, final):
        self.asked.append((json.loads(json.dumps(messages)), final))
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        if final and not isinstance(step, str):
            step = ESCALATE
        return message(step)

    async def read_note(self, text):
        self.read.append(text)
        return self.reading

    async def served_model(self):
        return "FIXTURE"

    async def close(self):
        pass


def case_with_note(text="FIXTURE note", role="staff", payment_id="PAY0", **options):
    """A fixture case holding one note."""
    record = make(meanings=["irrelevant"], **options)
    record["tool_results"][N][-1]["notes"][0].update(text=text, author_role=role, payment_id=payment_id)
    return record


def run(record, *steps, config=FAST, reading=None):
    case = record if hasattr(record, "fetch") else StoredCase(record)
    model = ScriptedModel(*steps, reading=reading)
    return asyncio.run(review(case, model, config, VERSIONS)), model


def outcomes(result):
    return [(c["tool"], c["outcome"]) for c in result.tool_calls]
