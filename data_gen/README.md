# Data generator

Makes the synthetic cases and training traces from one seed.

```bash
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.make --check   # text still to write or fix
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.make --smoke   # 50 cases, in data/smoke/
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.make           # everything, in data/
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.extra data more   # 1,800 more training cases, for a second run
```

| File | What it does |
|---|---|
| `text/notes.toml`, `text/explanations.toml` | All wording in notes and explanations, written by hand |
| `label.py` | Facts, decision and reason code from finished records |
| `config.py` | Seed, counts, date range and policy numbers |
| `patterns.py`, `pairs.py` | What each kind of case should contain, and pairs that differ in one fact or one note's wording |
| `entities.py`, `records.py`, `notes.py` | Build the records and fill in the text |
| `split.py` | Keeps related cases in one split |
| `traces.py` | Turns a case into a conversation with tool calls |
| `make.py` | Runs everything |
| `challenge.py`, `exact.py` | Turn the hand-written challenge file into cases with the exact amounts and dates it gives, and check them |

The run stops without writing files if any text is missing, or if `label.py` disagrees with what a pattern was built to contain.

## Challenge cases

```bash
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.challenge challenge_cases.toml --out data
```

The scenarios, notes and answers are written by hand. The IDs, dates, amounts and past payments around them are filled in. Run it as often as you like: it lists what is blank or wrong, and saves nothing until all cases pass. Then it writes `challenge.jsonl`, and `behavior.jsonl` with only the cases for the release gate's behavior categories.
