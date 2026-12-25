"""Run the loop over a case file and write results in the release gate's format.

    python -m agent.batch data/validation.jsonl runs/prompted --model-version NAME --dataset-version NAME

Run it once per model with the same case file and config. Run it again to
continue after an interruption. Output folder:
  run.json       exactly what was run
  reviews.jsonl  every review with its conversation, for failure analysis
  results.jsonl  the per-case results that the gate reads
"""

import argparse
import asyncio
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

from agent.app import add_model_options, setup
from agent.common import CONFIG_FILE, log_to
from agent.loop import review
from agent.model import ModelError
from agent.tools import load_cases
from evaluator.contract import ROOT as CONTRACT_DIR


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finished(path: Path) -> list[dict]:
    """Reviews already saved. A half-written last line, left by a crash, is dropped."""
    if not path.exists():
        return []
    data = path.read_bytes()
    whole = data[:data.rfind(b"\n") + 1]
    if whole != data:
        path.write_bytes(whole)
    return [json.loads(line) for line in whole.decode().splitlines()]


async def run(case_file, out: Path, config, versions, model) -> dict:
    """Review every case not yet saved. Raises ModelError if the model server goes away."""
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(case_file)
    about = {
        "service": {k: v for k, v in versions.for_case("").items() if k != "case_id"},
        "served_model": await model.served_model(),
        "cases": {"file": Path(case_file).name, "sha256": sha256(case_file), "count": len(cases)},
        "config": {"version": config.version, "sha256": sha256(CONFIG_FILE)},
        "contract": {p.name: sha256(p) for p in sorted(CONTRACT_DIR.glob("*.json"))},
    }
    run_file = out / "run.json"
    if run_file.exists() and json.loads(run_file.read_text()) != about:
        raise ValueError(f"{out} holds a run with another model, case file, config or contract. Use a new folder.")
    run_file.write_text(json.dumps(about, indent=2) + "\n")

    rows = _finished(out / "reviews.jsonl")
    done = {r["service"]["case_id"] for r in rows}
    with open(out / "reviews.jsonl", "a", encoding="utf-8") as f:
        for case_id, case in cases.items():
            if case_id in done:
                continue
            result = await review(case, model, config, versions)
            if "model_unreachable" in result.problems:
                # Not the model's mistake, so do not score it. Run again to continue.
                raise ModelError("unreachable", f"stopped at case {case_id}")
            row = result.gate_row() | {"model_calls": result.model_calls, "messages": result.messages,
                                       "first_recommendation": result.first_recommendation}
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
    extra = ("model_calls", "messages", "first_recommendation")
    (out / "results.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k not in extra}) + "\n" for r in rows))
    times = sorted(r["latency_ms"] for r in rows)
    return {
        "cases": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "withheld_by_service": dict(Counter(p for r in rows if r["status"] == "completed" for p in r["problems"])),
        "second_looks_that_changed_the_answer": sum(bool(r["first_recommendation"]) and r["first_recommendation"] != r["recommendation"] for r in rows),
        "latency_ms": {f"p{q}": times[math.ceil(q / 100 * len(times)) - 1] for q in (50, 95)} if times else {},
    }


async def _main(args):
    config, versions, model = setup(args)
    try:
        return await run(args.cases, args.out, config, versions, model)
    finally:
        await model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path)
    add_model_options(parser)
    args = parser.parse_args()
    log_to()
    try:
        print(json.dumps(asyncio.run(_main(args)), indent=2))
    except (ModelError, ValueError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
