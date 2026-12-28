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
    text = json.loads(Path(prompt_file).read_text(encoding="utf-8"))
    descriptions = text["tool_descriptions"]
    tools = []
    for tool in schemas["tools"]:
        name = tool["function"]["name"]
        function = {
            "name": name,
            "description": descriptions[name],
            "parameters": tool["function"]["parameters"],
        }
        tools.append({"type": "function", "function": function})
    # The model writes note_facts before the contract's own fields.
    recommendation = schemas["recommendation"]
    schema = {
        **recommendation,
        "properties": {"note_facts": text["note_facts"], **recommendation["properties"]},
        "required": ["note_facts", *recommendation["required"]],
    }
    return tools, schema


def load_note_reading(prompt_file):
    """Return (system prompt, answer schema) of the separate question about one note."""
    reading = json.loads(Path(prompt_file).read_text(encoding="utf-8"))["note_reading"]
    return reading["system_prompt"], reading["schema"]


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
    if message.get("train") is False:
        if role != "assistant":
            raise TraceError("only assistant messages can be marked train: false")
        result["train"] = False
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
        if after["role"] == "user" and before["role"] != "system" and before.get("train") is not False:
            raise TraceError("an answer that is sent back must be marked train: false")
    last = messages[-1]
    if last["role"] != "assistant" or last.get("tool_calls"):
        raise TraceError("must end with the recommendation, not a tool call")
    if last.get("train") is False:
        raise TraceError("the last message must be one to learn from")

    # The last answer, and any earlier one that the service sent back.
    for message in messages:
        if message["role"] == "assistant" and not message.get("tool_calls"):
            value, error = check_recommendation(message["content"], schema)
            if error:
                raise TraceError(f"{'final message' if message is last else 'earlier answer'} {error}")
            message["content"] = compact(in_schema_order(value, schema))
    return messages


def normalize_reading(record, reading):
    """Check one question about a note, and return its messages as the service sends them."""
    system, schema = reading
    messages = [_normalize_message(m, set()) for m in record["messages"]]
    if [m["role"] for m in messages] != ["system", "user", "assistant"]:
        raise TraceError("a note reading needs a system, a user and an assistant message")
    if messages[0]["content"] != system:
        raise TraceError("the note reading uses a different system prompt from the contract")
    value, error = check_recommendation(messages[-1]["content"], schema)
    if error:
        raise TraceError(f"note reading {error}")
    messages[-1]["content"] = compact(in_schema_order(value, schema))
    return messages


def load_traces(path, tools, schema, eval_count=5, reading=None):
    """Return (training, held-out) lists of {"id", "messages", "tools"}.

    Rows marked "task": "note_reading" hold a question about one note. They are
    asked without tools, and need `reading` from load_note_reading.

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
                is_reading = record.get("task") == "note_reading"
                if is_reading and reading is None:
                    raise TraceError("note readings need the contract's note_reading entry")
                rows.append(
                    {
                        "id": str(record.get("case_id", f"line-{number}"))
                        + ("/second-look" if "second_look" in record else "/again" if "again" in record else ""),
                        "split": record.get("split"),
                        "tools": None if is_reading else tools,
                        "messages": normalize_reading(record, reading)
                        if is_reading
                        else normalize_trace(record, tools, schema),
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
    """Yield (index, kind) for each assistant message the model must learn to produce."""
    for i, message in enumerate(messages):
        if message["role"] == "assistant" and message.get("train") is not False:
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


def seal(folder, name="COMPLETE"):
    """List a folder's files and sizes, once they are all written."""
    files = {
        str(f.relative_to(folder)): f.stat().st_size
        for f in sorted(Path(folder).rglob("*"))
        if f.is_file() and f.name != name
    }
    (Path(folder) / name).write_text(json.dumps(files, indent=1))


def is_sealed(folder, name="COMPLETE"):
    """True if every listed file is there in full.

    Drive uploads in the background and in any order, so a disconnect can leave
    a folder with its last file but not its largest one.
    """
    folder = Path(folder)
    try:
        files = json.loads((folder / name).read_text())
        return bool(files) and all((folder / f).stat().st_size == n for f, n in files.items())
    except (OSError, ValueError):
        return False


def load_first_prompts(path, system, held_out, count):
    """The opening messages of validation cases, with every no-tool case included."""
    cases = [json.loads(line) for line in open(path, encoding="utf-8")]
    needs_none = [c["hidden"]["reason_code"] == "OVER_LIMIT" for c in cases]
    order = sorted(range(len(cases)), key=lambda i: not needs_none[i])[:count]
    prompts = [
        {
            "id": cases[i]["case_summary"]["case_id"],
            "expected_calls": 0 if needs_none[i] else 1,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": json.dumps(cases[i]["case_summary"], ensure_ascii=False),
                },
            ],
        }
        for i in order
    ]
    # These prompts are rebuilt here, so compare them with the ones in the traces.
    openings = {r["id"]: r["messages"][:2] for r in held_out}
    for p in prompts:
        if openings.get(p["id"], p["messages"]) != p["messages"]:
            raise TraceError(f"{p['id']}: the validation file and the traces differ")
    return prompts


def summarize_first_replies(rows):
    """Count how the first reply opens each case. The prompt allows one tool at a time."""
    one, none = ([r["calls"] for r in rows if r["expected_calls"] == n] for n in (1, 0))
    return {
        "cases_that_need_tools": len(one),
        "one_call": sum(n == 1 for n in one),
        "several_calls": sum(n > 1 for n in one),
        "no_call": sum(n == 0 for n in one),
        "cases_that_need_no_tools": len(none),
        "called_a_tool_anyway": sum(n > 0 for n in none),
    }


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python traces.py traces.jsonl tool_schemas.json prompt_text.json")
    try:
        train, held_out = load_traces(
            sys.argv[1],
            *load_contract(sys.argv[2], sys.argv[3]),
            reading=load_note_reading(sys.argv[3]),
        )
    except TraceError as e:
        sys.exit(str(e))
    print(f"Format is fine: {len(train)} training and {len(held_out)} held-out traces.")
