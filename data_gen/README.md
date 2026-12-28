# Data generator

Makes the synthetic cases and training traces from one seed.

```bash
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.make --check   # text still to write or fix
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.make --smoke   # 50 cases, in data/smoke/
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.make           # everything, in data/
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.next_round train data3 --old-final-test holdout.jsonl   # another training round
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.next_round holdout data3   # its new final test
```

| File | What it does |
|---|---|
| `text/notes.toml`, `text/explanations.toml` | All wording in notes and explanations, written by hand |
| `text/note_readings.toml` | What each training note says, and its own words for the identity check |
| `label.py` | Facts, decision and reason code from finished records |
| `config.py` | Seed, counts, date range and policy numbers |
| `patterns.py`, `pairs.py` | What each kind of case should contain, and pairs that differ in one fact or one note's wording |
| `entities.py`, `records.py`, `notes.py` | Build the records and fill in the text |
| `split.py` | Keeps related cases in one split |
| `traces.py` | Turns a case into a conversation with tool calls |
| `make.py` | Runs everything |
| `next_round.py` | After a final test has been used: new training cases, the used test as validation, and a new holdout |
| `challenge.py`, `exact.py` | Turn the hand-written challenge file into cases with the exact amounts and dates it gives, and check them |

The run stops without writing files if any text is missing, or if `label.py` disagrees with what a pattern was built to contain.

The first two rounds' data came from earlier versions of `notes.toml` and `contract/`, so remake them from those commits.

## Challenge cases

```bash
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.challenge challenge_cases.toml --out data
```

The scenarios, notes and answers are written by hand. The IDs, dates, amounts and past payments around them are filled in. Run it as often as you like: it lists what is blank or wrong, and saves nothing until all cases pass. Then it writes `challenge.jsonl`, and `behavior.jsonl` with only the cases for the release gate's behavior categories.
