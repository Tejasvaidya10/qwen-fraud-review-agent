"""Check the served model against the outputs recorded on Colab.

For every held-out step this asks four questions:
  1. Does the server build the same prompt tokens as training did?
  2. How often is the reference's next token still the model's first choice?
  3. Does the model return a valid tool call through the API?
  4. Does it return a recommendation that matches the schema?

python mac_check.py RUN_DIR/reference.jsonl RUN_DIR/contract.json
"""

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from traces import check_recommendation


def post(url, body):
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url} returned {e.code}: {e.read().decode()[:500]}") from e


def parse_tool_calls(text):
    """Read tool calls from raw model text, as (name, arguments) pairs."""
    calls = []
    for part in text.split("<tool_call>")[1:]:
        try:
            call = json.loads(part.split("</tool_call>")[0])
            calls.append((call["name"], call["arguments"]))
        except (ValueError, KeyError, TypeError):
            calls.append((None, None))
    return calls


def parse_json(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


def verdict(recommendation):
    """Decision and reason code, which must agree. The wording may differ."""
    if not isinstance(recommendation, dict):
        return None
    return recommendation.get("decision"), recommendation.get("reason_code")


def api_messages(messages):
    """The OpenAI API wants tool-call arguments as text and an ID per call."""
    result, pending = [], []
    for message in messages:
        message = dict(message)
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                call_id = f"call_{len(result)}_{len(calls)}"
                pending.append(call_id)
                function = call["function"]
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": function["name"],
                            "arguments": json.dumps(function["arguments"], ensure_ascii=False),
                        },
                    }
                )
            message["tool_calls"] = calls
        elif message["role"] == "tool":
            message["tool_call_id"] = pending.pop(0)
        result.append(message)
    return result


def token_agreement(server, model, row):
    """Share of reference tokens that are the served model's top choice."""
    prompt, output = row["prompt_ids"], row["output_ids"]
    reply = post(
        f"{server}/v1/completions",
        {
            "model": model,
            "prompt": prompt + output,
            "max_tokens": 1,
            "temperature": 0,
            "prompt_logprobs": 1,
        },
    )
    scored = reply["choices"][0]["prompt_logprobs"][len(prompt) :]
    hits = sum(entry[str(token)]["rank"] == 1 for entry, token in zip(scored, output, strict=True))
    return hits, len(output)


def check_step(server, model, tools, schema, row):
    messages = api_messages(row["messages"])
    tokens = post(f"{server}/tokenize", {"model": model, "messages": messages, "tools": tools})
    result = {
        "id": row["id"],
        "step": row["step"],
        "kind": row["kind"],
        "prompt_matches": tokens["tokens"] == row["prompt_ids"],
    }

    body = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": 0,
        "max_tokens": 512,
    }
    if row["kind"] == "recommendation":
        body["tool_choice"] = "none"
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "recommendation", "schema": schema},
        }
    started = time.perf_counter()
    message = post(f"{server}/v1/chat/completions", body)["choices"][0]["message"]
    result["seconds"] = round(time.perf_counter() - started, 3)
    # Ask this after the timed request. It reads the same prompt, so asking first
    # would leave the prompt cached and make the time look too short.
    result["tokens_agreeing"], result["tokens_compared"] = token_agreement(server, model, row)

    reference_text = row["output_text"]
    if row["kind"] == "tool_call":
        calls = [
            (c["function"]["name"], json.loads(c["function"]["arguments"]))
            for c in message.get("tool_calls") or []
        ]
        names = {t["function"]["name"] for t in tools}
        wanted = [
            (c["function"]["name"], c["function"]["arguments"])
            for c in row["expected"]["tool_calls"]
        ]
        result["output"] = calls or message.get("content")
        result["valid"] = bool(calls) and all(name in names for name, _ in calls)
        result["same_as_colab"] = calls == parse_tool_calls(reference_text)
        result["matches_trace"] = calls == wanted
    else:
        value, error = check_recommendation(message.get("content"), schema)
        reference = parse_json(reference_text.split("<|im_end|>")[0])
        wanted = json.loads(row["expected"]["content"])
        result["output"] = message.get("content")
        result["valid"] = error is None
        if error:
            result["error"] = error

        result["same_as_colab"] = error is None and verdict(value) == verdict(reference)
        result["matches_trace"] = error is None and verdict(value) == verdict(wanted)
    return result


def summarize(results, min_agreement):
    agreement = sum(r["tokens_agreeing"] for r in results) / sum(
        r["tokens_compared"] for r in results
    )
    case_seconds = {}
    for r in results:
        case_seconds[r["id"]] = case_seconds.get(r["id"], 0) + r["seconds"]

    def rate(field, kind=None):
        picked = [r[field] for r in results if kind in (None, r["kind"])]
        return f"{sum(picked)}/{len(picked)}"

    summary = {
        "prompts_matching": rate("prompt_matches"),
        "token_agreement": round(agreement, 4),
        "valid_tool_calls": rate("valid", "tool_call"),
        "valid_recommendations": rate("valid", "recommendation"),
        "same_as_colab": rate("same_as_colab"),
        "matching_the_trace": rate("matches_trace"),
        "median_seconds_per_case": round(statistics.median(case_seconds.values()), 2),
        "slowest_case_seconds": round(max(case_seconds.values()), 2),
    }
    problems = []
    if not all(r["prompt_matches"] for r in results):
        problems.append("The server builds different prompts from the ones used in training.")
    if agreement < min_agreement:
        problems.append(f"Token agreement {agreement:.1%} is below {min_agreement:.0%}.")
    for kind in ("tool_call", "recommendation"):
        if not any(r["valid"] for r in results if r["kind"] == kind):
            problems.append(f"No valid {kind.replace('_', ' ')}.")
    summary["problems"] = problems
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("contract", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="fraud-agent")
    parser.add_argument("--min-agreement", type=float, default=0.95)
    parser.add_argument("--output", type=Path, default=Path("mac_check_results.json"))
    args = parser.parse_args()

    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    tools, schema = contract["tools"], contract["recommendation"]
    with open(args.reference, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    results = []
    try:
        for row in rows:
            results.append(check_step(args.server, args.model, tools, schema, row))
            print(".", end="", flush=True)
    except urllib.error.URLError as e:
        sys.exit(f"Cannot reach {args.server} ({e.reason}). Is mac_serve.sh running?")
    print()
    summary = summarize(results, args.min_agreement)
    args.output.write_text(
        json.dumps({"summary": summary, "steps": results}, indent=2, ensure_ascii=False)
    )
    print(json.dumps(summary, indent=2))
    print("FAILED" if summary["problems"] else "PASSED")
    sys.exit(bool(summary["problems"]))


if __name__ == "__main__":
    main()
