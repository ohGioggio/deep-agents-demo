# Example pipeline: inbox triage with the decision model

The same triage as [`inbox-triage`](../inbox-triage/README.md), with one change: the category and
the urgency come from `decide.classify@1` (the decision model) instead of `llm.classify@1` (the
chat model). It needs the decision model: set `DECIDER_ENABLED=true` and a key (see
`--check-decider`). Without it, `/pipeline create` and `/pipeline run` say the pipeline needs a
decision model, and nothing runs.

## Files

| File | What it is |
|---|---|
| `pipeline.json` | The definition (same as `tests/fixtures/pipelines/triage_decide.json`) |

The five sample messages are not copied: use `../inbox-triage/inbox/*.txt`.

## How it differs from inbox-triage

| | inbox-triage | inbox-triage-decide |
|---|---|---|
| Classify step | `llm.classify@1`, chat model | `decide.classify@1`, decision model, one request for both fields |
| Result | `category`, `urgency` (or null), one `confidence`, a `reason` | per field: `label`, `probabilities` (every label) and `confidence`. Never null |
| "Not sure" | the model may answer null, or give a low confidence | no null: the labels include `other`, and the guard reads the field's confidence |
| Guard | `category is_null` or `confidence < min_confidence` → review | `classify.category.confidence < min_confidence` → review |
| Urgency test | `classify.urgency eq high` | `classify.urgency.label eq high` |
| Folder | `{nodes.classify.category}` | `{nodes.classify.category.label}` |
| Report | one "Classification" section | a "Category" and an "Urgency" section, each with the probability of every label |

The rest (summary, keywords, the two answer drafts, the moves, the report and the delivery) is
unchanged, and still uses the chat model.

## How to run it

```
/pipeline create inbox-triage-decide --from examples/pipelines/inbox-triage-decide/pipeline.json   (approve)
/pipeline run inbox-triage-decide file=inbox/mail.txt
```

Write or attach one of the messages in `../inbox-triage/inbox/` into the chat folder first. The
optional inputs are the same: `categories` and `min_confidence`. Note the confidence is the
decision model's, so `min_confidence` may need another value than for the chat model.

## Results

Run live on 2026-12-11, as test user `tools-check`, with the chat model
`nvidia/nemotron-3.5-super-vl-120b-a12b`, the decision model `perplexity-ai/pplx-decider-v1.3` (NVIDIA) and
the OpenShell sandbox. The five messages are those of inbox-triage. In the second run all five completed.

| Message | Category (probability) | Category confidence | Urgency (probability) | Route | Filed in | classify step | inbox-triage route |
|---|---|---|---|---|---|---|---|
| 01 duplicate charge, books close tonight | billing (0.998) | 0.997 | high (0.977) | urgent | `billing/urgent/` | 2.8 s | urgent |
| 02 which plan has API access, no rush | sales (0.867) | 0.822 | low (0.933) | normal | `sales/` | 1.2 s | normal |
| 03 40 users can't log in, production down | technical (0.998) | 0.997 | high (0.998) | urgent | `technical/urgent/` | 1.2 s | urgent |
| 04 CSV export, whenever you have a minute | technical (0.530) | 0.373 | low (0.915) | review (0.373 < 0.6) | `review/` | 1.2 s | normal (`technical/`) |
| 05 "re: the thing from before..." | other (0.892) | 0.856 | low (0.561) | normal | `other/` | 1.2 s | review (confidence 0.40) |

(The classify step took 1.2 to 2.8 s; the whole run is set by the chat-model steps, `summary` and `keywords`, which took 4.5 to 9.6 s.)

- **Message 04 went to review.** The decision model put technical at 0.53, other at 0.30, billing at 0.16,
  sales at 0.00. The label is right, but the category confidence (0.37) is under `min_confidence` 0.6, so the
  pipeline filed it under `review/` with "Needs manual review.". inbox-triage filed it under `technical/`.
- **Message 05 got an answer.** The decision model never returns null: it chose `other` at 0.89 (confidence 0.86),
  so the vague message was answered and filed under `other/`. inbox-triage sent it to review at 0.40. Its urgency
  (low 0.56, normal 0.43, confidence 0.34) was uncertain, but the guard only looks at the category.
- **The threshold is on another scale.** `min_confidence` 0.6 came from the chat model's own confidence. The
  decision model's confidence is a different number, so 0.6 does not mean the same thing here. Five messages are
  far too few to tune it; treat the default as a placeholder.
- **Eval.** On the same five messages `evals/pipeline_decisions.py` scored decide.classify 5/5 on both fields and
  llm.classify 4/5 on each, in 1.5 s against 6.0 s per message ([decision models](../../../guides/decision-models.md)). That is one run.

### The first run

In the first run 3 of the 5 reports (01, 03 and 05) were blocked at delivery: the raw 16-digit probabilities
(for example `0.10726349293045524`) looked like payment card numbers to the credential check, so
`file.deliver` refused them. That was fixed in v0.10.0: the op's outputs are rounded to 4 decimals. The credential
check was left as strict as before: a file with an unrounded 16-digit fraction that passes the card check is
still refused, because nothing tells such a number from a hidden card. The table above is from the second run.
