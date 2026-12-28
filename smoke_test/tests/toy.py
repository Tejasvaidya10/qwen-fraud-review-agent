"""A toy shop-stock task for testing the pipeline.

It has nothing to do with fraud and must never be used as training data.
"""

import json

SCHEMAS = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_stock",
                "parameters": {
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                    "required": ["item"],
                    "additionalProperties": False,
                },
            },
        }
    ],
    "recommendation": {
        "type": "object",
        "properties": {
            "decision": {"enum": ["order", "wait"]},
            "reason_code": {"enum": ["LOW", "ENOUGH"]},
            "evidence_ids": {
                "type": "array",
                "items": {"type": "string", "pattern": "^STOCK-[0-9]{2}$"},
            },
            "explanation": {"type": "string", "maxLength": 80},
        },
        "required": ["decision", "reason_code", "evidence_ids", "explanation"],
        "additionalProperties": False,
    },
}

PROMPT_TEXT = {
    "tool_descriptions": {"get_stock": "Units on the shelf."},
    "note_facts": {"type": "object", "properties": {"seen": {"type": "boolean"}}, "required": ["seen"]},
}


def trace(number):
    item = ["bolts", "nails", "tape", "glue", "rope"][number % 5]
    count = (number * 7) % 20
    low = count < 8
    result = {"evidence_id": f"STOCK-{number:02d}", "item": item, "count": count}
    # The keys are deliberately not in schema order, to test that this is fixed.
    final = {
        "reason_code": "LOW" if low else "ENOUGH",
        "decision": "order" if low else "wait",
        "explanation": f"{count} left",
        "evidence_ids": [result["evidence_id"]],
        "note_facts": {"seen": True},
    }
    return {
        "case_id": f"toy-{number}",
        "messages": [
            {"role": "system", "content": "Decide whether to order stock."},
            {"role": "user", "content": f"Item: {item}"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "get_stock", "arguments": json.dumps({"item": item})},
                    }
                ],
            },
            {"role": "tool", "content": json.dumps(result)},
            {"role": "assistant", "content": json.dumps(final, indent=1)},
        ],
    }


def write(folder, count=12):
    (folder / "traces.jsonl").write_text("".join(json.dumps(trace(i)) + "\n" for i in range(count)))
    (folder / "tool_schemas.json").write_text(json.dumps(SCHEMAS))
    (folder / "prompt_text.json").write_text(json.dumps(PROMPT_TEXT))
