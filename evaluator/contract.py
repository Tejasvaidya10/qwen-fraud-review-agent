"""Load the tool schemas and the prompt text that goes with them."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "contract"


def as_text(value) -> str:
    """JSON as the model sees it. Training traces and the service must write it the same way."""
    return json.dumps(value, ensure_ascii=False)


def schemas() -> dict:
    return json.loads((ROOT / "tool_schemas.json").read_text())


def answer_schema() -> dict:
    """The recommendation as the model writes it: note_facts first, then the contract's fields.

    The service takes note_facts off again, so nothing downstream sees another format.
    """
    facts = json.loads((ROOT / "prompt_text.json").read_text())["note_facts"]
    schema = schemas()["recommendation"]
    return {**schema, "properties": {"note_facts": facts, **schema["properties"]},
            "required": ["note_facts", *schema["required"]]}


def note_reading() -> tuple[str, dict]:
    """The system prompt and answer schema for reading one note on its own."""
    text = json.loads((ROOT / "prompt_text.json").read_text())["note_reading"]
    return text["system_prompt"], text["schema"]


def prompt(record_facts: bool = True) -> tuple[str, list[dict]]:
    """The system prompt and the tool list, with the current wording filled in.

    Without record facts, the prompt leaves out the paragraph and the words about them.
    """
    text = json.loads((ROOT / "prompt_text.json").read_text())
    tools = [{"type": "function", "function": {
        "name": t["function"]["name"],
        "description": text["tool_descriptions"][t["function"]["name"]],
        "parameters": t["function"]["parameters"]}} for t in schemas()["tools"]]
    system = text["system_prompt"]
    if not record_facts:
        paragraphs = [p for p in system.split("\n\n") if not p.startswith("Record facts.")]
        system = "\n\n".join(paragraphs).replace("Decide from those and record_facts.", "Decide from those.")
    return system, tools
