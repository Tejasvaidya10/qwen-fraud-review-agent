# Training method

The goal is a small model that investigates a payment with tools, reads free-text notes and follows a written policy. This page explains how it was trained. To repeat a run, see [reproducibility.md](reproducibility.md).

## Data

No real payments or customers are used. A [generator](../data_gen) builds each case from a seed: a payment summary, the four tools' records, notes and a hidden answer.

- **Text:** note and explanation templates are written by hand. No language model writes case text.
- **Labels:** a labeler and a separately written evaluator each work out the answer from the finished records. A disagreement stops the build.
- **Training examples:** each case becomes a conversation with one tool call at a time, ending in the recommendation. Tools that can no longer change the decision are not called.
- **Hard cases:** pairs of cases that differ in one fact, records that are out of date, tools that fail, notes that conflict and notes that contain instructions.
- **Leak checks:** [`evaluator/check_data.py`](../evaluator/check_data.py) looks for linked cases that cross between sets, labels that leak into text, and shortcuts such as an amount that gives away the answer.

About half the cases are fraud, far more than in real payments.

## Method

QLoRA on [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507): the base model is loaded in 4-bit and only a small adapter is trained. The loss counts only what the model should write, not the prompt, the tool results or the deliberate mistakes that `main-4`'s correction examples start from.

| Setting | Value |
|---|---|
| Adapter | LoRA rank 16, alpha 32, dropout 0.05 |
| Gradient accumulation | 4 |
| Longest example | 4,096 tokens |
| Seed | 7 |
| GPU | One T4 |

The adapter is then merged into the base model, converted to 8-bit MLX and served with vLLM on a MacBook Air M4 with 16 GB of memory. A check compares the converted model with the outputs saved after training.

## The four runs

Each run answered a problem seen in the one before it. After `main-2`'s final test, its 200 cases became the validation set for `main-3` and `main-4`, and a new test was locked. No model was trained on the cases of a test it was judged on.

| Run | Training data | Passes and learning rate | What changed |
|---|---|---|---|
| `main-1` | 600 cases | 3 passes, 0.0002 | First full run |
| `main-2` | 2,400 cases | 2 passes, 0.0002 | More of the cases that need dates compared or links counted |
| `main-3` | 2,100 cases and 437 questions about single notes | 2 passes, 0.0002 | Code works out the record facts, and the model writes down what it read in the notes before deciding |
| `main-4` | 3,126 examples | 1 pass, 0.0001, continuing from a copy of `main-3` | Examples of looking up the record that is missing and of correcting an answer |

`main-1` to `main-3` started from the base model.

Validation scores, right actions:

| Run | Validation set | First answer | After the second look |
|---|---|---|---|
| `main-1` | 150 cases | 119 (79.3%) | The second look did not exist yet |
| `main-2` | the same 150 cases | 126 (84.0%) | 133 (88.7%) |
| `main-3` | 200 other cases | 190 (95.0%) | 186 (93.0%) |
| `main-4` | the same 200 cases | 193 (96.5%) | 193 (96.5%) |

The two validation sets differ, and so do the prompt, tool results and service, so compare `main-1` with `main-2` and `main-3` with `main-4` only. These sets guided the work, so their scores can look better than scores on new cases. The final tests are in [results.md](results.md).

## What to know about `main-4`

- It was chosen although it missed one of its own validation goals: it made 64 of 69 needed account lookups, and the goal was 66. It met every release limit on validation.
- Its loss on a few held-out conversations was higher than `main-3`'s (0.0377 against 0.0261), although its validation accuracy was better.
- `main-3` was trained in three sessions, the first on Colab and two on Kaggle, with different versions of Python and PyTorch. `main-4` was trained on Kaggle in two sessions.
