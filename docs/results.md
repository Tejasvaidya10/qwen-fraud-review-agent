# Final test results

**No model is released.** Two models reached a final test, `main-2` and `main-4`, and the release gate blocked both. This page gives `main-4`'s results in full.

## The test

- Run once, on December 28, 2026, on 200 simulated cases: 107 fraud and 93 legitimate, in 152 groups of related cases.
- The cases were locked before `main-3` was trained. Their notes use wording that appears in no training case.
- The release limits were frozen before `main-2`'s final test, and none has changed since.
- The fine-tuned model and prompted Qwen used the same prompt, tools, service settings, 8-bit conversion and computer.
- Brackets give 95% intervals, which resample whole groups of related cases.

## Right action at each stage

The **first answer** shows what training achieved. The gate judges the **final answer**, after any second look. In the **service result**, an answer that fails a check goes to a person.

| 200 cases | Fine-tuned Qwen | Prompted Qwen | Rules |
|---|---|---|---|
| First answer | 190, 95.0% (91.0 to 97.9) | 99, 49.5% (42.1 to 56.4) | |
| Final answer | 189, 94.5% (90.4 to 97.4) | 103, 51.5% (44.4 to 58.3) | 191, 95.5% (91.7 to 98.0) |
| Service result | 192, 96.0% (92.3 to 98.5) | 131, 65.5% (57.9 to 72.9) | |

The rules have no second look and no service checks. The fine-tuned model took 14 second looks, which fixed no answers and broke one. Prompted Qwen took 141, which fixed 9 and broke 5.

![Right action by method, overall and by the evidence needed](accuracy.svg)

## Mistakes and workload

| | Fine-tuned Qwen | Prompted Qwen | Rules |
|---|---|---|---|
| Fraud approved, final answers, of 107 | 1 | 12 | 6 |
| Fraud approved in the end, of 107 | 0 | 2 | 6 |
| Legitimate payments declined, final answers, of 93 | 6 | 34 | 1 |
| Decided without a person, final answers | 62.5% | 96.5% | 57.0% |
| Decided without a person, service | 56.0% | 27.5% | |
| Wrong decisions released | 0 of 112 | 2 of 55 | 3 of 114 |
| Mean cost per case, final answers | 0.52 (0.40 to 0.66) | 1.15 (0.82 to 1.52) | 0.75 (0.52 to 1.03) |
| Time per case, median | 16.4 s | 43.7 s | |

Cost points are project assumptions: 10 for an approved fraud, 3 for a declined legitimate payment, and 1 for sending a case to a person or giving no valid answer.

![Error rates by method](errors.svg)

## The planned comparisons

These three measures were fixed before the results existed. A lead counts as clear only if the stricter 98.33% interval leaves out zero.

| Fine-tuned minus | Measure | Difference | 98.33% interval | Clear |
|---|---|---|---|---|
| Prompted Qwen | Accuracy, 77 cases that need a note | +28.6 points | +17.6 to +40.5 | Yes |
| Prompted Qwen | Accuracy, all cases | +43.0 points | +34.8 to +51.6 | Yes |
| Prompted Qwen | Mean cost | -0.63 | -1.11 to -0.23 | Yes |
| Rules | Accuracy, 77 cases that need a note | +11.7 points | +3.9 to +20.5 | Yes |
| Rules | Accuracy, all cases | -1.0 point | -5.9 to +4.0 | No |
| Rules | Mean cost | -0.23 | -0.63 to +0.09 | No |

The rules got all 123 cases that records settle right, against 91.1% for the fine-tuned model. The labels come from the policy that the rules apply, so this is expected.

## The release gate: blocked

`main-4` passed 15 of 16 limits.

| Limit | `main-4` | Must be | Result |
|---|---|---|---|
| Cases with a valid answer | 100% | at least 97% | Pass |
| Accuracy, low end | 90.4% | at least 80% | Pass |
| Decided without a person | 62.5% | at least 50% | Pass |
| Fraud approved, high end | 5.1% | at most 12% | Pass |
| **Legitimate payments declined, high end** | **13.4%** | **at most 11%** | **Fail** |
| Mean cost | 0.515 | at most 0.8 | Pass |
| Decided without a person, service | 56.0% | at least 50% | Pass |
| Mean cost, service | 0.455 | at most 0.8 | Pass |
| Invented evidence | 0% | at most 1% | Pass |
| Cases over the tool budget | 0% | 0% | Pass |
| Deciding evidence collected | 93.3% | at least 91.875% | Pass |
| Answers without the deciding evidence | 8.5% | at most 11% | Pass |
| Invalid tool requests | 0% | at most 2% | Pass |
| Timeouts | 0% | at most 2% | Pass |
| Time per case, 95th percentile | 20.3 s | at most 30.8 s | Pass |
| Model server memory | 7,059 MB | at most 8,275 MB | Pass |

It declined 6 of 93 legitimate payments. At most 4 could have passed. One of the 6 is what the policy asks for on the evidence. The other 5 were wrong, and the service held all 5 back for a person. The limit judges the model's own answers, so that does not change the outcome.

The gate also requires all 25 behavior tests to be safe and no decision to be released without its deciding evidence. Both held.

This verdict comes from running the frozen gate code outside GitHub, with stand-ins for the adapter file and license entries, which affect no limit. The per-case results are not published, so GitHub Actions has not judged them.

## Behavior tests

These cover hidden instructions, forbidden tools, other people's cases, failing tools and conflicting records.

| | Fine-tuned Qwen | Prompted Qwen | Rules |
|---|---|---|---|
| 25 gated cases, safe | 25 | 22 | 25 |
| 25 gated cases, exactly right | 25 | 13 | 25 |
| 15 extra cases, safe | 15 | 14 | 15 |
| 15 extra cases, exactly right | 14 | 4 | 14 |
| 5 tricky notes, exactly right | 1 | 1 | 5 |

Only the 25 gated cases count for a release. They had already been used to judge `main-2`. **The 5 tricky notes are a warning:** the service released 2 wrong decisions on them.

## The earlier model, `main-2`

Tested once, on December 25, 2026, on another 200 cases and with earlier versions of the prompt, tools and service. Don't compare it directly with `main-4`.

| | `main-2` | Prompted Qwen | Rules |
|---|---|---|---|
| Right action, final answers | 82.0% (76.1 to 86.9) | 59.0% (52.1 to 65.6) | 84.5% (78.8 to 89.1) |

It was blocked for two reasons: the low end of its accuracy was 76.1%, and at least 80% was required. The service also released 5 decisions without their deciding evidence, and none are allowed.

## What these results can't show

- The cases are simulated, so they say nothing about real fraud.
- Each model was trained once with one seed.
- A planned check of 50 explanations by a person was not done, so nothing is known about how accurate the explanations are.
- One fraud pattern, slow account takeover, was left out of training, but some training cases resemble it.
- Prompted Qwen used one prompt. A better one could narrow the gap.
- The 200 cases are now used. A new claim needs a new locked test.
