# Evaluator

`policy.py` works out the facts, decision and reason code for a case from its records, following the rules in `contract/prompt_text.json`. It is separate from the data generator's labeler so that the two can be compared.

`check_data.py` checks case and trace files for format, wrong labels, leaked words, overlap between splits, repeated notes, shortcuts and trace mistakes.

```bash
uv run --no-project --with jsonschema python -m evaluator.check_data data/
uv run --no-project --with jsonschema --with pytest python -m pytest tests/test_evaluator.py
```

Free-text notes are read through the `note_meanings` labels stored with each case. The evaluator does not interpret note text, so a wrong meaning label is not detected.
