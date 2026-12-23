"""Load the tool schemas and the prompt text that goes with them."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "contract"


def as_text(value) -> str:
    """JSON as the model sees it. Training traces and the service must write it the same way."""
    return json.dumps(value, ensure_ascii=False)


def schemas() -> dict:
    return json.loads((ROOT / "tool_schemas.json").read_text())


def prompt() -> tuple[str, list[dict]]:
    """The system prompt and the tool list, with the current wording filled in."""
    text = json.loads((ROOT / "prompt_text.json").read_text())
    tools = [{"type": "function", "function": {
        "name": t["function"]["name"],
        "description": text["tool_descriptions"][t["function"]["name"]],
        "parameters": t["function"]["parameters"]}} for t in schemas()["tools"]]
    return text["system_prompt"], tools
