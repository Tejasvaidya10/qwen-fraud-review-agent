"""Load and check the gate's input files. Any problem raises InputError."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator

GATE_DIR = Path(__file__).resolve().parents[1]


class InputError(Exception):
    pass


def _reject_constant(name):
    raise ValueError(f"{name} is not allowed")


def parse_json(text, where):
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except ValueError as exc:
        raise InputError(f"{where}: not valid JSON ({exc})") from exc


def read_bytes(path):
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise InputError(f"{path}: cannot be read ({exc.strerror})") from exc


def load_json(path):
    try:
        return parse_json(read_bytes(path).decode("utf-8"), path)
    except UnicodeDecodeError as exc:
        raise InputError(f"{path}: not UTF-8") from exc


def _schema(name):
    return Draft202012Validator(load_json(GATE_DIR / "schemas" / name))


def check(validator, value, where):
    error = next(iter(validator.iter_errors(value)), None)
    if error:
        raise InputError(f"{where}: {error.json_path}: {error.message[:300]}")


class Contract:
    """Decisions, reason codes and tools, read from contract/tool_schemas.json."""

    def __init__(self, path=GATE_DIR.parent / "contract" / "tool_schemas.json"):
        raw = load_json(path)
        try:
            self.schema_version = raw["schema_version"]
            self.allowed_reasons = raw["allowed_reason_codes"]
            self.tools = {t["function"]["name"] for t in raw["tools"]}
            self.tool_outcomes = {"ok", *raw["tool_error"]["properties"]["error"]["enum"]}
            self.recommendation = Draft202012Validator(raw["recommendation"])
            self.service = Draft202012Validator(raw["service_metadata"])
        except (KeyError, TypeError) as exc:
            raise InputError(f"{path}: missing {exc}") from exc
        # The metrics need to know which decision is which. If a decision is
        # renamed in the contract, rename it here too.
        self.approve, self.decline, self.escalate = "approve", "decline", "escalate"
        if set(self.allowed_reasons) != {self.approve, self.decline, self.escalate}:
            raise InputError(f"{path}: decisions changed; update Contract in inputs.py")
        self.reason_codes = {c for codes in self.allowed_reasons.values() for c in codes}

    def is_valid(self, recommendation):
        return self.recommendation.is_valid(recommendation) and (
            recommendation["reason_code"] in self.allowed_reasons[recommendation["decision"]]
        )


@dataclass
class File:
    """A file named by the manifest, with the hash claimed and the hash found."""

    data: bytes
    claimed: str
    actual: str


def named_file(root, ref):
    root = Path(root).resolve()
    path = (root / ref["path"]).resolve()
    if not path.is_relative_to(root):
        raise InputError(f"{ref['path']}: outside the repository")
    data = read_bytes(path)
    return File(data, ref["sha256"], hashlib.sha256(data).hexdigest())


def _rows(file, schema, where, case_id):
    try:
        lines = file.data.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise InputError(f"{where}: not UTF-8") from exc
    rows = {}
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        place = f"{where} line {number}"
        row = parse_json(line, place)
        check(schema, row, place)
        key = case_id(row)
        if key in rows:
            raise InputError(f"{place}: case {key} appears twice")
        rows[key] = row
    if not rows:
        raise InputError(f"{where}: no cases")
    return rows


def load_labels(file, contract, where):
    rows = _rows(file, _schema("case_label.schema.json"), where, lambda r: r["case_id"])
    for case_id, row in rows.items():
        if not set(row["justified_decisions"]) <= set(contract.allowed_reasons):
            raise InputError(f"{where}: case {case_id} has an unknown decision")
        if not set(row["justified_reason_codes"]) <= contract.reason_codes:
            raise InputError(f"{where}: case {case_id} has an unknown reason code")
        if not set(row["required_tools"]) <= contract.tools:
            raise InputError(f"{where}: case {case_id} requires an unknown tool")
    return rows


def load_results(file, contract, where):
    rows = _rows(file, _schema("case_result.schema.json"), where, lambda r: r["service"]["case_id"])
    for case_id, row in rows.items():
        check(contract.service, row["service"], f"{where}: case {case_id}: service")
        for call in row["tool_calls"]:
            if call["outcome"] not in contract.tool_outcomes:
                raise InputError(f"{where}: case {case_id} has unknown tool outcome {call['outcome']!r}")
    return rows


def load_manifest(root, release_id):
    path = Path(root) / "releases" / release_id / "manifest.json"
    manifest = load_json(path)
    check(_schema("manifest.schema.json"), manifest, path)
    if manifest["release_id"] != release_id:
        raise InputError(f"{path}: release_id is {manifest['release_id']!r}, folder is {release_id!r}")
    return manifest
