# Fraud review agent

A small open-weight language model that investigates suspicious card payments with tools and recommends **approve**, **decline** or **escalate**, citing the evidence behind each decision. I am fine-tuning it on Google Colab, serving it on a MacBook Air, and putting a release gate in front of it that can block a worse model.

The project asks two questions:

1. Does fine-tuning improve a small model's investigations over a strong prompt?
2. Does a language model add anything over plain rules?

If the simpler approach wins, that is the result I will report.

> **Status: in progress.** The code below runs and is tested. The dataset and the handwritten challenge cases are built. The main training run and the final comparison are not finished, so **there are no quality results yet**. Gaps are marked _pending_.
>
> All cases are simulated. Nothing here shows how a model would perform on real fraud.

## What the agent does

Each case is one simulated payment that is authorized but not yet captured. The agent sees a short summary and can call four read-only tools:

| Tool | What it returns |
|---|---|
| `get_account_history` | Past payments and disputes |
| `get_device_signals` | Device age, IP country, recent attempts, linked accounts |
| `get_account_details` | Account country and recent profile changes |
| `get_case_notes` | Free-text notes from staff, customers and systems |

It applies a written policy to what it finds and stops when no further result could change the decision. It never acts on a payment.

Some cases are built to be awkward: tools fail, records are stale, notes conflict or contain hidden instructions, and some deciding facts appear only in note text. When the evidence is not enough, the right answer is to escalate, not to guess.

This is the answer format, taken from a generated training example (not model output):

```json
{
  "decision": "decline",
  "reason_code": "CUSTOMER_DENIED",
  "evidence_ids": ["NOTE-7613"],
  "unknown_facts": [],
  "conflicting_facts": [],
  "explanation": "Advise declining this payment because a staff note records a verified customer denial of this payment, with no verified confirmation of the payment on file."
}
```

## How it fits together

```mermaid
flowchart TB
    subgraph data["Simulated data"]
        text["Labeler and<br/>text templates"] --> gen["Case generator"]
        gen --> check["Separate evaluator<br/>checks labels, splits and shortcuts"]
    end
    subgraph colab["Google Colab"]
        train["QLoRA fine-tuning<br/>of Qwen3-4B"] --> merge["Merge adapter<br/>into base model"]
    end
    subgraph mac["MacBook Air M4"]
        convert["Convert to 8-bit MLX"] --> serve["vLLM server"]
        serve <--> loop["Review service<br/>tools, limits and output checks"]
        rules["Rules baseline"]
    end
    subgraph github["GitHub Actions"]
        gate["Release gate<br/>recomputes metrics, applies limits"] --> verdict{"Release allowed<br/>or blocked"}
    end
    check -- "training traces" --> train
    merge --> convert
    check -- "evaluation cases" --> loop
    check -- "evaluation cases" --> rules
    loop -- "per-case results" --> gate
    loop --> compare["Method comparison"]
    rules --> compare
```

| Folder | What it holds |
|---|---|
| [`contract/`](contract) | System prompt, tool schemas and answer format, shared by every other part |
| [`data_gen/`](data_gen) | Builds cases and training traces from one seed |
| [`evaluator/`](evaluator) | Works out each label again, independently, and checks the data for leaks and shortcuts |
| [`training/`](training) | Colab notebook for the main training run |
| [`smoke_test/`](smoke_test) | Training code, a small trial run, model conversion and Mac serving |
| [`agent/`](agent) | The review service and batch evaluation |
| [`baseline/`](baseline) | The same policy as ordinary code, with no language model |
| [`comparison/`](comparison) | Compares methods case by case and writes the final report with charts |
| [`gate/`](gate) | The release gate: Python metrics and Open Policy Agent rules |

## Design choices

- **The model is not trusted.** Code decides which tools and which case it can reach, caps calls and time, and withholds a recommendation that cites evidence the tools never returned or that the evidence cannot support. The [security tests](tests/test_agent_security.py) assume the model has already been fooled.
- **Labels are worked out twice.** The labeler and the evaluator are separate implementations of the policy, and a disagreement is reported as an error.
- **Related cases stay together.** Linked accounts and paired cases never cross between training and evaluation, and one fraud pattern appears only in the final holdout.
- **The gate recomputes the quality metrics.** It works from per-case outputs, not from reported scores. Limits must be merged before the results they judge.
- **The comparison is like for like.** The prompted and fine-tuned models will get the same prompt, tools, limits, 8-bit conversion and server.

## Results

### Final comparison: _pending_

To be run once on 200 held-out cases, with 95% confidence intervals. The 30 challenge cases will be reported separately.

| Metric | Rules | Prompted Qwen | Fine-tuned Qwen |
|---|---|---|---|
| Correct action under the policy | _pending_ | _pending_ | _pending_ |
| Fraud approved | _pending_ | _pending_ | _pending_ |
| Legitimate payments declined | _pending_ | _pending_ | _pending_ |
| Escalated to a person | _pending_ | _pending_ | _pending_ |
| Decisions citing made-up evidence | _pending_ | _pending_ | _pending_ |
| Time per case on the Mac, p50 and p95 | _pending_ | _pending_ | _pending_ |

The labels come from the same policy the rules follow, so rules should be right wherever the facts are in structured fields. The model can only beat them where the answer depends on reading a note.

**What the results show:** _pending_

**Where the model fails:** _pending_

### Release gate on a real, worse model: _pending_

So far the gate has only judged made-up results. In a demo it passed one release and blocked eleven that should not pass. Some of its limits still wait for the validation run, so it currently blocks every release.

### Smoke test: passed

A small run trained on 45 examples to prove that the path from Colab to the Mac works. **It says nothing about decision quality.**

| Check | Result |
|---|---|
| Training on a Colab T4 GPU | 12 minutes, 6.24 GB peak memory |
| Next-token agreement after 8-bit conversion | 99.85% |
| Tool calls in a valid format | 18 of 18 |
| Recommendations in a valid format | 5 of 5 |

## Run it

### Without a GPU or a model

Needs Python 3.13. From the repository root:

```bash
python3.13 -m venv .venv && source .venv/bin/activate

# Service, security, evaluator, generator and baseline tests
pip install -r agent/requirements.txt
python -m pytest tests

# Make 50 simulated cases with training traces, then check them
python -m data_gen.make --smoke
python -m evaluator.check_data data/smoke
```

The check should report 0 errors. It also warns that a set this small has too few cases of each kind.

To see the gate pass a good made-up release and block eleven others, install [Open Policy Agent](https://github.com/open-policy-agent/opa/releases) 1.23, then:

```bash
pip install -r gate/requirements.txt
python gate/demo.py /tmp/gate-demo
```

### With the model

You need a Google account for Colab, and an Apple silicon Mac with macOS 15 or later, 16 GB of memory and about 15 GB of free disk space.

1. **Train:** follow [`training/README.md`](training/README.md) for the main run. For a short trial first, use the smoke test in [`smoke_test/README.md`](smoke_test/README.md), which also covers converting and serving the model on the Mac.
2. **Review cases:** start the model server and the service with [`agent/README.md`](agent/README.md).
3. **Compare methods:** run the rules with [`baseline/README.md`](baseline/README.md), then make the report with [`comparison/README.md`](comparison/README.md).
4. **Gate a release:** see [`gate/README.md`](gate/README.md).

The trained adapter: _pending_

## Limits

- The data is synthetic and the policy's numbers are project assumptions, not industry limits.
- The planned training is one run with one seed, so any gain or loss applies to that run only.
- The service cannot read note text itself. Where a staff note about the payment exists, it relies on the model's reading of it.
- The gate shows that the metrics follow from the submitted outputs. It cannot prove which model produced them.

## Who wrote what

I used Claude, Anthropic's AI model, heavily on this project.

- **Tejas Vaidya:** the project plan, the policy labeler ([`data_gen/label.py`](data_gen/label.py)), and the note and explanation templates ([`data_gen/text/`](data_gen/text)). Some of that text is drawn from my own earlier writing. I also wrote the 30 challenge cases, which are kept apart from training.
- **Claude:** most of the code, including the generator, evaluator, training and serving scripts, review service, baseline and release gate, plus the system prompt and tool descriptions. It also made small format changes to the labeler. I set the goals and approved the changes.

The base model is [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) by the Qwen team, under Apache 2.0.

## License

[MIT](LICENSE). The base model has its own license, Apache 2.0.
