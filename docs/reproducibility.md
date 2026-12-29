# Reproducibility

| Part | Can you repeat it from this repository? |
|---|---|
| Tests, gate demo and small sample data | Yes, with no GPU |
| `main-4`'s training data, validation cases and final test cases | Yes, byte for byte |
| `main-4`'s training | Only in part: it continued from `main-3`'s adapter, which is not published |
| The final test's scores | Not exactly, because the models are not published |
| The 25 behavior tests, 15 extra cases and 5 tricky notes | No. They are kept private because later versions may be tested on them |

## Rebuild the data

Needs Python 3.13 and the packages in `agent/requirements.txt`. Run this from the repository root, in a clean clone with its full history. The older test cases come from the commit that made them:

```bash
git worktree add ../old dc860d5
(cd ../old && python -m data_gen.make)
python -m data_gen.next_round train data3 --old-final-test ../old/data/holdout.jsonl
python -m data_gen.second_looks data3/train.jsonl data3/traces.jsonl data4
python -m data_gen.next_round holdout data3
python -m evaluator.export_labels data3/holdout.jsonl --out labels.jsonl
```

Compare the files with `sha256sum`, or `shasum -a 256` on a Mac:

| File | What it is | SHA-256 |
|---|---|---|
| `../old/data/holdout.jsonl` | `main-2`'s final test, 200 cases | `df29016c42766585561afd091196331bf9ae4f2eaec29e907a138908024e6422` |
| `data3/traces.jsonl` | `main-3`'s training data: 2,537 rows and 10 held out | `64e118185b22df878e74bcb20869211ea96a2d82b6ab15a5184aaeb3ff1e7db6` |
| `data3/validation.jsonl` | Validation for `main-3` and `main-4`, 200 cases | `9dabf53952b4d7c5079005a44f43554fb6d9b23a9ee2ef9c9840e845f9e1a2c7` |
| `data4/traces.jsonl` | `main-4`'s training data: 3,126 rows and 10 held out | `41ae2505437d5d476b33ebb6977f6afed035bd8c353e5f8494a28763a365390f` |
| `data3/holdout.jsonl` | `main-4`'s final test, 200 cases | `cd78f3ef70668a639475172ecccd8c160e565bc4bff8c2f083da65bd3949b5be` |
| `labels.jsonl` | The right answers for that test, as pinned in `gate/config.json` | `12e10ad9c3d0fee7a4eda2eb82c5825662c7d8bc0178bfc9982ec7bfc09bb9e1` |

## Repeat the training

[`training/README.md`](../training/README.md) has the steps for the notebook, which is set up for `main-3`. `main-4` ran on Kaggle with `colab_train.py` and `traces.py` from [`smoke_test/`](../smoke_test). Settings that are not listed keep their defaults:

```python
settings = Settings(
    model_id="Qwen/Qwen3-4B-Instruct-2507",
    model_revision="cdbee75f17c01a7cc42f958dc650907174af0554",
    work_dir="/kaggle/working/fraud-agent",
    run_name="main-4",
    start_adapter="/kaggle/working/fraud-agent/start-from-main-3",  # a copy of main-3's adapter folder
    epochs=1,
    learning_rate=1e-4,
    data_file="main-data/traces-main-4.jsonl",
    validation_file="main-data/validation-main-3.jsonl",
    schema_file="/content/contract/tool_schemas.json",
    prompt_file="/content/contract/prompt_text.json",
    expected_train=3126,
    save_steps=40,
)
```

- **Libraries:** `transformers` 5.25.1, `peft` 0.22.0, `bitsandbytes` 0.51.0, `accelerate` 1.16.0 and Kaggle's `torch` 2.11.0, on Python 3.13.
- **Time:** 782 steps and 762 minutes on a T4, in two sessions. The second continued from the checkpoint at step 520.
- **Exactness:** another GPU or version of `torch` can give slightly different weights. To train without `main-3`'s adapter, train `main-3` first. Your result will differ from mine.

## Repeat the evaluation

1. Convert and serve the model on a Mac, and run the validation cases: [`smoke_test/README.md`](../smoke_test/README.md).
2. Score the rules on the same cases: [`baseline/README.md`](../baseline/README.md).
3. Write the comparison report: [`comparison/README.md`](../comparison/README.md).

`main-4`'s final test ran on the code in commit `6475451`. `run_final_test.sh` also asks for the private behavior tests, so for your own model use `agent.batch` on `data3/holdout.jsonl`, as described in [`agent/README.md`](../agent/README.md).

## About the history

This repository was copied from a private one where development continues. The commits, authors and dates are the originals. Two things were changed throughout: the files with the test answers were left out, and pull request numbers were removed from commit titles. That gave every commit a new hash.
