"""The four read-only tools, bound to one case, with every permission check in code.

The model only ever supplies a tool name and arguments. Which case is read is
fixed when CaseTools is created, so no argument can reach another case.
"""

import asyncio
import json
from pathlib import Path
from typing import Protocol

from jsonschema import Draft202012Validator, FormatChecker

from agent.common import event
from evaluator.contract import schemas
from evaluator.policy import MAX_ATTEMPTS

SPEC = schemas()
PARAMETERS = {t["function"]["name"]: Draft202012Validator(t["function"]["parameters"]) for t in SPEC["tools"]}
RESULTS = {name: Draft202012Validator(s) for name, s in SPEC["tool_results"].items()}
ERROR = Draft202012Validator(SPEC["tool_error"])
SUMMARY = Draft202012Validator(SPEC["case_summary"], format_checker=FormatChecker())
UNPARSED = "unparsed"


class Case(Protocol):
    summary: dict

    async def fetch(self, tool: str, attempt: int) -> dict: ...


class StoredCase:
    """A simulated case. Holds only what the agent may see: hidden labels are never loaded."""

    def __init__(self, record: dict):
        self.summary = record["case_summary"]
        self._responses = record["tool_results"]
        if problem := next(SUMMARY.iter_errors(self.summary), None):
            raise ValueError(f"case {self.summary.get('case_id')}: {problem.message}")

    async def fetch(self, tool, attempt):
        responses = self._responses[tool]
        return responses[min(attempt, len(responses) - 1)]


def load_cases(*paths) -> dict[str, StoredCase]:
    cases = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").split("\n"):
            if line.strip():
                case = StoredCase(json.loads(line))
                case_id = case.summary["case_id"]
                if case_id in cases:
                    raise ValueError(f"case {case_id} appears twice")
                cases[case_id] = case
    return cases


def refusal(error="not_permitted", retryable=False) -> dict:
    return {"error": error, "retryable": retryable}


def evidence_ids(response: dict) -> list[str]:
    ids = [response["evidence_id"]] if "evidence_id" in response else []
    return ids + [n["evidence_id"] for n in response.get("notes", [])]


class CaseTools:
    """One review's access to one case. Records every call, including refused ones."""

    def __init__(self, case: Case, timeout_s: float):
        self._case, self._timeout_s = case, timeout_s
        self._attempts = {}
        self.results = {}  # tool name to its latest response
        self.calls = []  # rows in the release gate's tool_calls format

    @property
    def summary(self) -> dict:
        return self._case.summary

    @property
    def attempts(self) -> dict[str, int]:
        return dict(self._attempts)

    @property
    def seen_ids(self) -> set[str]:
        return {i for call in self.calls for i in call["evidence_ids"]}

    async def call(self, name: str, arguments: object) -> dict:
        """Run or refuse one call and return what the model is told."""
        asked = arguments.get("case_id") if isinstance(arguments, dict) else None
        valid = name in PARAMETERS and PARAMETERS[name].is_valid(arguments)
        if name not in PARAMETERS:
            response, why = refusal(), "unknown_tool"
        elif not valid:
            response, why = refusal(), "bad_arguments"
        elif asked != self._case.summary["case_id"]:
            response, why = refusal(), "other_case"
        elif name in self.results and "error" not in self.results[name]:
            response, why = refusal(), "already_answered"
        elif self._attempts.get(name, 0) >= MAX_ATTEMPTS:
            response, why = refusal(), "retries_used"
        else:
            response, why = await self._fetch(name), None
            self.results[name] = response
        self.calls.append({
            "tool": str(name)[:64],
            # Null marks arguments that were not valid, even if they held a case ID.
            "case_id": asked[:64] if valid else None,
            "outcome": response.get("error", "ok"),
            "evidence_ids": evidence_ids(response),
        })
        event("tool_call", review_case=self._case.summary["case_id"], refused=why, **self.calls[-1])
        return response

    async def _fetch(self, name):
        attempt = self._attempts.get(name, 0)
        self._attempts[name] = attempt + 1
        try:
            async with asyncio.timeout(self._timeout_s):
                response = await self._case.fetch(name, attempt)
        except TimeoutError:
            return refusal("timeout", retryable=True)
        except Exception as e:  # a broken source must not end the review
            event("tool_failure", tool=name, error=type(e).__name__)
            return refusal("unavailable", retryable=True)
        if not (RESULTS[name].is_valid(response) or ERROR.is_valid(response)):
            event("tool_failure", tool=name, error="response does not match the contract")
            return refusal("unavailable", retryable=True)
        return response
