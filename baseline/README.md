# Rules baseline

Applies the review rules in `contract/prompt_text.json` with ordinary code and no language model. It investigates through the same four tools, retries a failed call once, stops when no further result could change the outcome, and writes results in the release gate's per-case format.

Needs Python 3.11 or later and nothing else.

```bash
python -m baseline.run data/validation.jsonl --notes keywords \
    --dataset-version V --policy-version V --out rules-keywords.jsonl
```

## What it can see

| | `--notes unread` | `--notes keywords` |
|---|---|---|
| Case summary | Yes | Yes |
| All fields of account history, device signals and account details | Yes | Yes |
| Who wrote each note, when, and about which payment | Yes | Yes |
| Note text | No | Through fixed patterns in `notes.py` |
| Labels, note meanings, true outcome, pattern | Never | Never |

With notes unread, any staff note about the payment leaves the customer's statement unknown, so the case is escalated.

`run.py` drops everything except the case summary and tool results when it loads a case. The code does not import `evaluator/`.

## Reading a comparison

- The labels come from the same written rules, so the baseline should be right wherever the deciding facts are in structured fields. A language model can only beat it on cases that turn on note text.
- Pick the stronger mode on validation data and report it as the rules baseline. Report the other one beside it.
- The patterns were widened on the training notes and then the validation notes (version 1.2.0). Only the holdout and challenge scores show how well they read new wording.
- Tune the patterns on training and validation notes only. Raise `RULES_VERSION` after a change, and stop changing them before the holdout is used.
- `latency_ms` is the time the rules take on stored tool responses. It leaves out tool delays.

Known limits of the patterns: they read a note as a whole, know countries but not cities, and read `6/7` as June 7. Instruction-like notes are skipped by a word list, which rewording can get around.

## Compare methods

Labels use `gate/schemas/case_label.schema.json`. The last method named is compared with each of the others, case by case, using the gate's metrics and the settings in `gate/config.json`.

```bash
pip install -r gate/requirements.txt
PYTHONPATH=gate python -m comparison.compare labels.jsonl \
    rules=rules-keywords.jsonl prompted=prompted.jsonl tuned=tuned.jsonl
```

For tables and charts, see `comparison/README.md`.

## Tests

```bash
python -m pytest tests/test_baseline.py
```

All records and notes in the tests are made-up fixtures. Don't copy them into the project data.
