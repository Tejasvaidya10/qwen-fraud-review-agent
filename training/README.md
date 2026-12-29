# Main training run

`fraud_training.ipynb` trains the review model on Colab. It carries its own code and the contract, so the notebook and two data files are all you need. The code is in `smoke_test/` and is shared with the smoke test. After changing it or `contract/`, run `python smoke_test/build_notebook.py`.

## Before the run
- The data is frozen, and `python -m evaluator.check_data` passes on it.
- This notebook is set up for the third run, `main-3`: 2,100 cases and 437 short questions about single notes, 2 passes. Its data comes from `python -m data_gen.next_round train`. The final test that `main-2` was judged on is now the validation set, and a new holdout is frozen before training.
- `main-4` continued from a copy of `main-3`'s adapter (`start_adapter` in the settings) for 1 pass at a learning rate of 0.0001. Its 3,126 rows come from `python -m data_gen.second_looks`.
- PR checks are green on the commit you take the notebook from.

## Run it
1. In Google Drive, put `traces-main-3.jsonl` and `validation-main-3.jsonl` in `fraud-agent/main-data`. Never upload `holdout.jsonl`.
2. Open the notebook in Colab, pick a T4 GPU, and enter the compute-unit balance in the settings cell.
3. Choose **Runtime > Run all**. Stay until the training progress bar moves, because a wrong file stops the run before that and leaves the GPU connected.

It disconnects by itself when it finishes or fails. The reason for a failure is in `runs/main-3/error.txt`. After an early disconnect, choose **Run all** again with the same settings.

| Step | Estimated time on a T4 |
|---|---|
| Download the model and check the data | 10 minutes |
| Train 1,270 steps (2,537 rows, 2 passes) | 7.5 hours |
| Merge and save to Drive | 10 minutes |
| Reference outputs and first replies | 10 minutes |

That is about 8 hours and 10 to 11 units, worked out from `main-2` (436 minutes, 10.4 units), whose training text was about as long. A checkpoint is saved every 40 steps, about 14 minutes. Drive needs 20 GB free, partly because deleted checkpoints stay in its trash until you empty it.

## Read the result
Everything is in `fraud-agent/runs/main-3/`. In `manifest.json`:

- **`held_out_loss`** is the loss on 10 validation cases after each pass. If it rises while the training loss falls, the model is memorizing, and fewer passes may work better.
- **`first_replies`** shows how the model opens 40 validation cases. The prompt allows one tool at a time, but the smoke-test model called all four at once in 5 of 5 cases. `several_calls` counts that habit. The review service keeps only the first call, so its results would not show it. `called_a_tool_anyway` counts payments of $5,000 or more, where the model should call nothing. The replies are in `first_replies.jsonl`.
- **`units_before`** is the balance from the first session. After the run, read the balance in Colab again and add it as `units_after`.

Then download the run as described in `smoke_test/README.md`, and run `bash smoke_test/run_mac.sh main-3` on the Mac.

To repeat `main-4`, see [`docs/reproducibility.md`](../docs/reproducibility.md).
