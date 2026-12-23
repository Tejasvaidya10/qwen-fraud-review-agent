"""Load traces and tool schemas, and turn traces into prompts and labels.

Used on both Colab and the Mac so that training, the reference outputs and the
Mac checks all see the same text. Only the standard library is needed here.
"""

import hashlib
import json
import sys
from itertools import pairwise
from pathlib import Path

ROLES = {"system", "user", "assistant", "tool"}


class TraceError(ValueError):
    """A trace file does not follow the documented format."""


def compact(value):
    """JSON the way the server writes structured output: no spaces."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_contract(schema_file, prompt_file):
    """Return (tools, recommendation schema) from the files in contract/.

    The tool descriptions are kept with the prompt text, so add them here.
    """
    schemas = json.loads(Path(schema_file).read_text(encoding="utf-8"))
    descriptions = json.loads(Path(prompt_file).read_text(encoding="utf-8"))["tool_descriptions"]
    tools = []
    for tool in schemas["tools"]:
        name = tool["function"]["name"]
        function = {
            "name": name,
            "description": descriptions[name],
            "parameters": tool["function"]["parameters"],
        }
        tools.append({"type": "function", "function": function})
    return tools, schemas["recommendation"]


def in_schema_order(value, schema):
    """Order an object's keys as its schema lists them.

    Structured decoding forces this order, so training text must use it too.
    """
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        ordered = {k: in_schema_order(value[k], properties[k]) for k in properties if k in value}
        ordered.update({k: v for k, v in value.items() if k not in properties})
        return ordered
    if isinstance(value, list):
        return [in_schema_order(v, schema.get("items", {})) for v in value]
    return value


def check_recommendation(text, schema):
    """Parse a recommendation and return (value, error)."""
    import jsonschema

    try:
        value = json.loads(text)
    except (TypeError, ValueError) as e:
        return None, f"not valid JSON: {e}"
    try:
        jsonschema.validate(value, schema)
    except jsonschema.ValidationError as e:
        return None, f"does not match the recommendation schema: {e.message}"
    return value, None


def _normalize_message(message, tool_names):
    role = message.get("role")
    if role not in ROLES:
        raise TraceError(f"unknown role {role!r}")
    content = message.get("content")
    if role == "tool" and isinstance(content, (dict, list)):
        content = json.dumps(content, ensure_ascii=False)
    if content is None and message.get("tool_calls"):
        content = ""
    if not isinstance(content, str):
        raise TraceError(f"{role} message needs text content")

    result = {"role": role, "content": content}
    calls = message.get("tool_calls")
    if calls:
        if role != "assistant":
            raise TraceError("only assistant messages can have tool_calls")
        result["tool_calls"] = []
        for call in calls:
            function = call.get("function", call)
            name, arguments = function.get("name"), function.get("arguments")
            if name not in tool_names:
                raise TraceError(f"tool {name!r} is not in the contract")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise TraceError(f"arguments for {name} must be an object")
            result["tool_calls"].append(
                {"type": "function", "function": {"name": name, "arguments": arguments}}
            )
    return result


def normalize_trace(record, tools, schema):
    """Check one trace and return its messages in the exact form used everywhere."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise TraceError("needs a non-empty messages list")
    names = {t["function"]["name"] for t in tools}
    messages = [_normalize_message(m, names) for m in messages]

    roles = [m["role"] for m in messages]
    if roles[:2] != ["system", "user"]:
        raise TraceError("must start with a system message and a user message")
    for before, after in pairwise(messages):
        if after["role"] == "tool" and not (before["role"] == "tool" or before.get("tool_calls")):
            raise TraceError("a tool message must follow a tool call")
        if before.get("tool_calls") and after["role"] != "tool":
            raise TraceError("a tool call must be followed by its result")
        if before["role"] == after["role"] == "assistant":
            raise TraceError("two assistant messages in a row")
    last = messages[-1]
    if last["role"] != "assistant" or last.get("tool_calls"):
        raise TraceError("must end with the recommendation, not a tool call")

    value, error = check_recommendation(last["content"], schema)
    if error:
        raise TraceError(f"final message {error}")
    last["content"] = compact(in_schema_order(value, schema))
    return messages


def load_traces(path, tools, schema, eval_count=5):
    """Return (training, held-out) lists of {"id", "messages"}.

    Rows marked "split": "eval" are held out. With no such rows, the last
    eval_count rows are held out instead.
    """
    rows, errors = [], []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                rows.append(
                    {
                        "id": str(record.get("case_id", f"line-{number}")),
                        "split": record.get("split"),
                        "messages": normalize_trace(record, tools, schema),
                    }
                )
            except (ValueError, AttributeError) as e:
                errors.append(f"line {number}: {e}")
    if errors:
        raise TraceError(f"{len(errors)} bad line(s) in {path}:\n" + "\n".join(errors[:20]))
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise TraceError("case_id values must be unique")

    if any(r["split"] == "eval" for r in rows):
        train = [r for r in rows if r["split"] != "eval"]
        held_out = [r for r in rows if r["split"] == "eval"]
    else:
        cut = len(rows) - eval_count
        train, held_out = rows[: max(cut, 0)], rows[max(cut, 0) :]
    if not train or not held_out:
        raise TraceError(f"need training and held-out rows, got {len(train)} and {len(held_out)}")
    return train, held_out


def assistant_steps(messages):
    """Yield (index, kind) for each assistant message the model must produce."""
    for i, message in enumerate(messages):
        if message["role"] == "assistant":
            yield i, "tool_call" if message.get("tool_calls") else "recommendation"


def render(tokenizer, messages, tools, add_generation_prompt=False):
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt
    )


def encode_trace(tokenizer, messages, tools):
    """Tokenize a trace, with labels only on what the assistant writes.

    Each assistant step is predicted from the text before it, so a step never
    sees a tool result that arrives later.
    """
    text = render(tokenizer, messages, tools)
    end_marker = tokenizer.eos_token
    spans = []
    for i, _ in assistant_steps(messages):
        prompt = render(tokenizer, messages[:i], tools, add_generation_prompt=True)
        if not text.startswith(prompt):
            raise TraceError("the chat template rewrites earlier turns, so labels would be wrong")
        end = text.index(end_marker, len(prompt)) + len(end_marker)
        spans.append((len(prompt), end))

    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = encoded["input_ids"]
    labels = [-100] * len(input_ids)
    for position, (start, end) in enumerate(encoded["offset_mapping"]):
        if any(a <= start and end <= b and start < end for a, b in spans):
            labels[position] = input_ids[position]
    return {"input_ids": input_ids, "labels": labels}


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python traces.py traces.jsonl tool_schemas.json prompt_text.json")
    try:
        train, held_out = load_traces(sys.argv[1], *load_contract(sys.argv[2], sys.argv[3]))
    except TraceError as e:
        sys.exit(str(e))
    print(f"Format is fine: {len(train)} training and {len(held_out)} held-out traces.")
