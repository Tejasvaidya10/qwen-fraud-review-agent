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
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from agent.app import add_model_options, setup
from agent.common import CONFIG_FILE, LOOKUPS, log_to
from agent.loop import review
from agent.model import ModelError
from agent.tools import load_cases
from evaluator.contract import ROOT as CONTRACT_DIR
from evaluator.policy import MAX_ATTEMPTS, NOTES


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


async def _read_all(case, model) -> dict:
    """The separate note question for every staff note about the payment, asked after the review is over.

    It changes no result. It shows whether that question finds the misreadings or repeats them.
    """
    notes = {}
    for attempt in range(MAX_ATTEMPTS):
        response = await case.fetch(NOTES, attempt)
        for note in response.get("notes", []):
            if note["author_role"] == "staff" and note["payment_id"] == case.summary["payment_id"]:
                started = time.perf_counter()
                answer = await model.read_note(note["text"])
                notes[note["evidence_id"]] = {"answer": answer, "ms": round((time.perf_counter() - started) * 1000, 1)}
        if "error" not in response:
            break
    return notes


async def run(case_file, out: Path, config, versions, model, all_notes=False) -> dict:
    """Review every case not yet saved. Raises ModelError if the model server goes away."""
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(case_file)
    about = {
        "service": {k: v for k, v in versions.for_case("").items() if k != "case_id"},
        "served_model": await model.served_model(),
        "cases": {"file": Path(case_file).name, "sha256": sha256(case_file), "count": len(cases)},
        "config": {"version": config.version, "sha256": sha256(CONFIG_FILE), "used": asdict(config)},
        "all_notes": all_notes,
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
                                       "first_recommendation": result.first_recommendation,
                                       "first_problems": result.first_problems, "note_facts": result.note_facts,
                                       "note_readings": result.note_readings, "note_reading_ms": result.note_reading_ms,
                                       "early_recommendation": result.early_recommendation,
                                       "service_lookups": result.service_lookups}
            if all_notes:
                row["all_note_readings"] = await _read_all(case, model)
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
    extra = ("model_calls", "messages", "first_recommendation", "first_problems", "note_facts",
             "note_readings", "note_reading_ms", "all_note_readings", "early_recommendation", "service_lookups")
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
        return await run(args.cases, args.out, config, versions, model, args.all_notes)
    finally:
        await model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--all-notes", action="store_true",
                        help="also ask the separate note question about every note, for validation only")
    parser.add_argument("--without-record-facts", action="store_true",
                        help="leave out the facts that code works out, to measure what they add")
    parser.add_argument("--lookups", choices=LOOKUPS, default="model",
                        help="let the service fetch records the model did not ask for, for validation only")
    add_model_options(parser)
    args = parser.parse_args()
    log_to()
    try:
        print(json.dumps(asyncio.run(_main(args)), indent=2))
    except (ModelError, ValueError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
