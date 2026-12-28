# Review service

Runs the investigation loop: the model asks for tools, the code checks each request, and the result is a checked recommendation. It never acts on a payment. All cases are simulated.

Start the model server first (`smoke_test/mac_serve.sh`). Then, from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r agent/requirements.txt

# Service on http://127.0.0.1:8080
python -m agent.app --cases data/validation.jsonl --model-version NAME --dataset-version NAME
curl http://127.0.0.1:8080/reviews -H 'Content-Type: application/json' -d '{"case_id": "CASE_ID"}'

# Batch evaluation, once for each model
python -m agent.batch data/validation.jsonl runs/prompted --model-version NAME --dataset-version NAME

# Tests, which use stand-ins for the model
python -m pytest tests
```

Use the model and dataset names that will appear in the release manifest. If a batch run stops, run the same command again to continue. `results.jsonl` is in the release gate's format.

## What the code enforces
- Only the four tools in `contract/`, with exactly the arguments listed there.
- Only the case under review. Hidden labels are never loaded.
- One tool call per reply, at most 8 per case, one retry per failed tool, and time limits per tool, model call and case. The limits are in `config.json`; the time limits are starting guesses until measured on the Mac.
- Tool results must match the contract, or the model is told the tool is unavailable.
- A recommendation must match the contract, cite only evidence returned in this review, and, to approve or decline, be possible under the policy given that evidence. Otherwise the service asks the model once more, saying only that the check failed. If the second answer fails too, it withholds it and sets `needs_human_review`.
- Every usable tool result gets `record_facts` added: the facts that code can work out from the records returned so far. The model does no date or amount arithmetic. It chooses the tools, reads the notes, applies the policy and explains.
- The model starts each recommendation with `note_facts`: what it read in the notes. The service takes them off, so the recommendation keeps the contract's format, and saves them in `reviews.jsonl`.
- Before an approve or decline is released, the model reads each staff note about this payment again, alone and in a new conversation. It must quote the identity check, and the quote must be in the note. If the decision does not follow from this second reading, it is treated as a failed check. `reread_notes` in `config.json` turns this off.

Batch results keep what the model said even when the service would withhold it, so its mistakes are counted. `reviews.jsonl` lists the reasons, and the first answer when a second look replaced it, so both can be scored. With `--all-notes`, it also asks the separate note question about every staff note about the payment and saves the answers, which shows how often that question finds a misreading and how often it repeats one. `second_look` in `config.json` turns this off.

## Limits
- The code cannot read note text. It checks the model's two readings against each other and the quote against the note, but the same model does both readings. Whether the model resists misleading notes has to be measured with the real model.
- There is no sign-in. The service listens on this machine only.
- It handles one review at a time and answers 503 when busy.
- `explanation` is model-written text. Show it as plain text.

## Rolling back
Stop the service, start `mac_serve.sh` with the model named in `releases/last_passing.json`, and restart the service with that `--model-version`. The service cannot check that the two match: `/health` shows the folder the server loaded next to the name you gave.
