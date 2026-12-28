# Comparison and final report

Compares the fine-tuned Qwen, the prompted Qwen and the rules on the same cases. Every number comes from the release gate's metrics, with the settings in `gate/config.json`.

```bash
pip install -r gate/requirements.txt
python -m evaluator.export_labels data/holdout.jsonl --out labels.jsonl
PYTHONPATH=gate python -m comparison.report --labels labels.jsonl \
    --tuned runs/tuned/results.jsonl --prompted runs/prompted/results.jsonl \
    --rules runs/rules/results.jsonl --rules-other runs/rules-unread/results.jsonl \
    --out report/
```

It writes `report.md`, five charts as SVG files, and `report.json` with every number and the IDs of the wrong cases. `--rules-other` is optional and adds the rules' other note mode to the tables.

It stops if the results come from different datasets or policies, if a file mixes model versions, or if the two Qwen runs used different cases or service settings. The last check needs the `run.json` that `agent.batch` leaves beside its results.

Add `--made-up` when the results are not real. The notice then appears in the report and on every chart. Names that contain `fixture` turn it on by themselves.

`compare.py` prints a shorter table for any number of methods:

```bash
PYTHONPATH=gate python -m comparison.compare labels.jsonl rules=rules.jsonl prompted=prompted.jsonl tuned=tuned.jsonl
```

`planned.py` makes the three comparisons that were fixed before the third round's results existed: accuracy on the cases that need a note, overall accuracy and mean policy cost. It shows them for the first answers, the final answers and the service's outcomes:

```bash
PYTHONPATH=gate python -m comparison.planned labels.jsonl cases.jsonl \
    --candidate runs/tuned/reviews.jsonl --other runs/prompted/reviews.jsonl runs/rules/results.jsonl
```
