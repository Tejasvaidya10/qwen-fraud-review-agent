# Data generator

Makes the synthetic cases and training traces from one seed.

```bash
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.make --check   # text still to write or fix
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.make --smoke   # 50 cases, in data/smoke/
uv run --no-project --python 3.13 --with jsonschema python -m data_gen.make           # everything, in data/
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

The run stops without writing files if any text is missing, or if `label.py` disagrees with what a pattern was built to contain.
