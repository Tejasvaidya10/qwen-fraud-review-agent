"""The evaluation config, version labels, and structured logs."""

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from evaluator.contract import ROOT as CONTRACT_DIR
from evaluator.contract import schemas

CONFIG_FILE = Path(__file__).parent / "config.json"
logger = logging.getLogger("agent")
# model: only the model asks for records.
# fill_gaps: when the model answers, the service fetches any record that could still change the outcome.
# account_first: the service fetches the account details before the model starts.
LOOKUPS = ("model", "fill_gaps", "account_first")


@dataclass(frozen=True)
class Config:
    version: str
    policy_version: str
    prompt_version: str
    max_tool_calls: int
    max_reply_tokens: int
    tool_timeout_s: float
    model_timeout_s: float
    case_timeout_s: float
    second_look: bool  # ask the model once more when its answer fails a check
    record_facts: bool  # add the facts that code works out to each tool result
    reread_notes: bool  # release a decision only if a separate reading of its notes agrees
    lookups: str = "model"  # who makes sure records are fetched, one of LOOKUPS


def load_config(path=CONFIG_FILE) -> Config:
    config = Config(**json.loads(Path(path).read_text()))
    if config.lookups not in LOOKUPS:
        raise ValueError(f"{path}: lookups must be one of {', '.join(LOOKUPS)}")
    prompt_version = json.loads((CONTRACT_DIR / "prompt_text.json").read_text())["prompt_version"]
    if config.prompt_version != prompt_version:
        raise ValueError(f"{path} is for prompt {config.prompt_version}, but contract/ has {prompt_version}")
    return config


@dataclass(frozen=True)
class Versions:
    model_version: str
    dataset_version: str
    policy_version: str

    def for_case(self, case_id: str) -> dict:
        """The contract's service_metadata object."""
        return {"case_id": case_id, "model_version": self.model_version,
                "dataset_version": self.dataset_version, "policy_version": self.policy_version,
                "schema_version": schemas()["schema_version"]}


def event(name: str, **fields):
    """One JSON log line. Holds IDs, outcomes and timings, never note text or model prose."""
    logger.info(json.dumps({"event": name, **fields}))


def log_to(stream=sys.stderr):
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers[:] = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
