# Fraud review agent

A small open-weight language model that investigates suspicious card payments with tools and recommends **approve**, **decline** or **escalate**, citing the evidence behind each decision. It is fine-tuned on a single T4 GPU, served on a MacBook Air, and judged by a release gate whose limits were frozen before the final tests.

The project asks two questions:

1. Does fine-tuning improve a small model's investigations over a prompt alone?
2. Does a language model add anything over plain rules?

**Answers so far, on 200 simulated test cases:**

1. **Yes.** The fine-tuned model chose the right action in 94.5% of cases. The same model with only the prompt managed 51.5%.
2. **Only on cases that depend on a note.** There the fine-tuned model got 77 of 77 right and the rules 68. Over all cases there is no clear difference, because the rules are better where records settle the case.

> **Status: no model is released.** The release gate blocked both models that reached a final test. The latest, `main-4`, passed 15 of 16 limits but declined too many genuine customers. The next version is being planned.
>
> All cases are simulated. Nothing here shows how a model would perform on real fraud.

**More detail:** [results](docs/results.md) · [training method](docs/training.md) · [reproducibility](docs/reproducibility.md) · [how AI was used](#use-of-ai)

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
    subgraph colab["T4 GPU on Colab or Kaggle"]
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
| [`training/`](training) | Notebook and steps for the main training runs |
| [`smoke_test/`](smoke_test) | Training code, a small trial run, model conversion and Mac serving |
| [`agent/`](agent) | The review service and batch evaluation |
| [`baseline/`](baseline) | The same policy as ordinary code, with no language model |
| [`comparison/`](comparison) | Compares methods case by case and writes the final report with charts |
| [`docs/`](docs) | Full results, training method and how to repeat the work |
| [`gate/`](gate) | The release gate: Python metrics, Open Policy Agent rules and the frozen limits |

## Design choices

- **The model is not trusted.** Code decides which tools and which case it can reach, caps calls and time, and withholds a recommendation that cites evidence the tools never returned or that the evidence cannot support. The [security tests](tests/test_agent_security.py) assume the model has already been fooled.
- **Code does the arithmetic.** Each tool result ends with the facts code can work out from the records, such as whether an amount is unusual. The model chooses the tools, reads the notes, applies the policy and explains.
- **Doubtful answers are checked again.** If an answer fails a check, the model gets one second look without being told the right answer. Before an approve or decline is released, it also reads each staff note about the payment again, separately, and must quote it. An answer that still fails goes to a person.
- **Labels are worked out twice.** The labeler and the evaluator are separate implementations of the policy, and a disagreement is reported as an error.
- **Related cases stay together.** Linked accounts and paired cases never cross between training and evaluation, and one fraud pattern is left out of training, although some training cases resemble it.
- **The gate recomputes the quality metrics.** It works from per-case outputs, not from reported scores. Limits must be merged before the results they judge.
- **The comparison is like for like.** The prompted and fine-tuned models get the same prompt, tools, limits, 8-bit conversion and server.

## Results

### Final test of `main-4`

Run once, in December 2026, on 200 held-out cases: 107 fraud and 93 legitimate. The notes in them use wording that appears in no training case. Brackets give 95% intervals.

| Metric | Rules | Prompted Qwen | Fine-tuned Qwen |
|---|---|---|---|
| Right action under the policy | 95.5% (91.7 to 98.0) | 51.5% (44.4 to 58.3) | 94.5% (90.4 to 97.4) |
| Right action, 77 cases that need a note | 88.3% | 71.4% | 100% |
| Right action, 123 cases settled by records | 100% | 39.0% | 91.1% |
| Fraud approved, of 107 | 6 | 12 | 1 |
| Legitimate payments declined, of 93 | 1 | 34 | 6 |
| Escalated to a person | 43.0% | 3.5% | 37.5% |
| Decisions citing made-up evidence | 0 | 0 | 0 |
| Time per case on the Mac, p50 and p95 | not comparable | 43.7 s, 63.0 s | 16.4 s, 20.3 s |

These are the models' own answers, after any second look. The service then withholds answers that fail its checks and sends them to a person:

| After the service's checks | Prompted Qwen | Fine-tuned Qwen |
|---|---|---|
| Right outcome, counting withheld answers as escalated | 65.5% | 96.0% |
| Decided without a person | 27.5% | 56.0% |
| Wrong decisions released | 2 of 55 | 0 of 112 |

- **The gain comes from training.** Before any second look, the fine-tuned model already led by 45.5 points (95.0% against 49.5%). Its second looks fixed no answers and broke one.
- **The rules remain a strong baseline.** The labels come from the same policy the rules follow, so rules should be right wherever the facts are in structured fields. A model can only beat them where the answer depends on reading a note.
- **Misleading notes are still a weakness.** On 5 extra cases with deliberately tricky notes, the fine-tuned model got 1 right, and the service released 2 wrong decisions. The rules got all 5 right. These cases are reported but don't count towards the release.

All tables and the planned comparisons are in [docs/results.md](docs/results.md).

### Release gate: blocked

The gate judges a model's own answers, so mistakes that the service catches still count.

| Model | Right action | Why it was blocked |
|---|---|---|
| `main-2` | 82.0% | The low end of its accuracy interval was 76.1% (at least 80% required), and 5 decisions were released without their deciding evidence (none allowed) |
| `main-4` | 94.5% | It declined 6 of 93 genuine customers. The high end of that interval was 13.4% (at most 11% allowed) |

`main-2` was tested on an earlier set of 200 cases, with earlier versions of the prompt, tools and service, so the two rows are not a like-for-like comparison. `main-1` and `main-3` were only run on validation cases.

For `main-4`, all 25 behavior tests passed, which cover things like instructions hidden in notes and failing tools. Of the 6 declines, 5 were wrong, and the service held all 5 back for a person. The limit was not changed after the result, and the test was not repeated.

This verdict comes from running the frozen gate code outside GitHub, with stand-ins for the adapter file and license entries, which affect no limit. The per-case results are not published, so GitHub Actions has not judged them.

### Smoke test: passed

A small run trained on 45 examples to prove that the path from Colab to the Mac works. **It says nothing about decision quality.**

| Check | Result |
|---|---|
| Training on a Colab T4 GPU | 12 minutes, 6.24 GB peak memory |
| Next-token agreement after 8-bit conversion | 99.85% |
| Tool calls in a valid format | 18 of 18 |
| Recommendations in a valid format | 5 of 5 |

## How it was trained

QLoRA fine-tuning on simulated conversations with tool calls, on one T4 GPU. There were four runs. Each later run answered a problem seen in the one before it:

| Run | Training data | Outcome |
|---|---|---|
| `main-1` | 600 cases | Not tested further: 79.3% right on validation |
| `main-2` | 2,400 cases | Final test, blocked |
| `main-3` | 2,100 cases and 437 note questions | Not tested further: it missed a release limit on validation |
| `main-4` | 3,126 examples, continuing from `main-3` | Final test, blocked |

The settings, data design and validation scores are in [docs/training.md](docs/training.md).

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

You need a T4 GPU, such as Colab's or Kaggle's, and an Apple silicon Mac with macOS 15 or later, 16 GB of memory and about 15 GB of free disk space.

1. **Train:** follow [`training/README.md`](training/README.md) for the main runs. For a short trial first, use the smoke test in [`smoke_test/README.md`](smoke_test/README.md), which also covers converting and serving the model on the Mac.
2. **Review cases:** start the model server and the service with [`agent/README.md`](agent/README.md).
3. **Compare methods:** run the rules with [`baseline/README.md`](baseline/README.md), then make the report with [`comparison/README.md`](comparison/README.md).
4. **Gate a release:** see [`gate/README.md`](gate/README.md).

The trained adapter is not published, because no model has passed the gate.

## Limits

- The data is synthetic and the policy's numbers are project assumptions, not industry limits.
- Each version was trained once with one seed, so a gain or loss applies to that run only. `main-4` also continued from `main-3`, so its gain can't be credited to one change.
- The final test's 200 cases are now used. A new claim needs a new locked test.
- A planned check of 50 explanations by a person was not done for either tested model, so nothing is known about how accurate their explanations are.
- Prompted Qwen was tested with one prompt. A better prompt could narrow the gap.
- The service cannot read note text itself. Where a staff note about the payment exists, it relies on the model's two readings of it.
- The gate shows that the metrics follow from the submitted outputs. It cannot prove which model produced them.

## Use of AI

I used Claude, Anthropic's AI model, heavily in this project.

- **Claude** wrote most of the code and documentation, the system prompt and the tool descriptions, and helped analyze the results.
- **I** set the goals and the plan, wrote the policy labeler, the note and explanation templates and the challenge cases, agreed the release limits, ran the training and the tests on my Mac, and approved the changes.
- **Training data:** a program builds the records from my templates. No language model writes case text or labels, but every example contains the system prompt that Claude wrote.

## License

[MIT](LICENSE). The base model is [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) by the Qwen team, which has its own license, Apache 2.0.
