# Decision models

This guide explains the optional decision model: a trained classifier that answers a question about a text with probabilities, not prose.

It is **off by default**. Turn it on in `.env`, then check it:

```dotenv
DECIDER_ENABLED=true
DECIDER_API_KEY=your-key
```

```bash
uv run deep-agents-demo --check-decider
```

`--check-decider` sends one yes/no question and prints the model, the probability and the time. Live on 2026-12-11 it answered 0.997 in 3.06 s (measured once).

## What it answers

A yes/no question gets a probability, a choice gets one probability per label, and a score gets one per level.

The default is `perplexity-ai/pplx-decider-v1.3` through NVIDIA (`https://integrate.api.nvidia.com/v1`). Without `DECIDER_API_KEY`, the chat key is reused only when `OPENAI_BASE_URL` (or `OPENAI_API_BASE`) is on the same `https` origin as `DECIDER_BASE_URL`. All the `DECIDER_*` settings are in [configuration](configuration.md).

## Where it is used

Three [pipeline](pipelines.md) steps use it:

| Step | Gives |
| --- | --- |
| `decide.check@1` | the probability of yes |
| `decide.classify@1` | for each field, a label, every label's probability and a confidence, all in one request |
| `decide.score@1` | the expected level on an ordered scale, and each level's probability |

With the decision model off, saving such a pipeline notes that it needs one, and running it is refused. Example: [`examples/pipelines/inbox-triage-decide/`](../examples/pipelines/inbox-triage-decide/).

## The log

`uv run deep-agents-demo --list-decisions [N]` lists your last N answers (default 20), newest first, from `data/decisions.sqlite`. The log redacts detected secrets in every text column. The user name is stored as it is, so the list can be filtered by user. The text that was asked about is stored redacted and cut to 500 characters, with a hash of the full, unredacted text; a very short text can be guessed from that hash.

## Live results (2026-12-11, one run)

Chat model `nvidia/nemotron-3.5-super-vl-120b-a12b`; decision model `perplexity-ai/pplx-decider-v1.3` through NVIDIA. `uv run python evals/pipeline_decisions.py`: the five inbox-triage messages, `llm.classify@1` against `decide.classify@1`.

| Method | Category | Urgency | Both | Seconds (mean) | Input tokens | Output tokens |
| --- | --- | --- | --- | --- | --- | --- |
| llm.classify@1 | 4/5 (80%) | 4/5 (80%) | 4/5 (80%) | 5.96 | 644 | 1593 |
| decide.classify@1 | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) | 1.54 | 232 | 2 |

The `llm.classify@1` token counts were counted twice. The corrected figures are about 322 input and 797 output; this is inferred, not measured.

Calibration (right answers by the confidence given; each field prediction counts once):

| Confidence | llm.classify@1 | decide.classify@1 |
| --- | --- | --- |
| 0.0-0.5 | 0/2 (0%) | 2/2 (100%) |
| 0.5-0.7 | - | - |
| 0.7-0.9 | - | 4/4 (100%) |
| 0.9-1.0 | 8/8 (100%) | 4/4 (100%) |

The pipeline-authoring eval (`evals/pipeline_authoring.py`) was 3/4 valid on the first try. The new decision-step case was valid. The old case 3 reply was malformed JSON in this run (it was not cut off); one run cannot say whether that is model variation or the guide being 2.5 KB longer.

Read these numbers with care:

- **Five messages, one run.** 5/5 against 4/5 is one message. It shows the decider is faster and cheaper here, not that it is more accurate.
- **The confidence scale is different.** The pipeline's `min_confidence` default (0.6) came from the chat model. The decider's confidence is on another scale: message 04 ("CSV export") got the right label, technical, at 0.53 probability, with category confidence 0.37, so it went to review, where the chat model's pipeline filed it under technical. Its urgency confidence was 0.87. Five messages are too few to tune a threshold.
- **Where the decider is worse: message 05.** The vague "re: the thing from before..." went to review with the chat model (confidence 0.40), which is where an unclear message belongs. The decider chose `other` at 0.89 (confidence 0.86), so the pipeline answered it and filed it under `other/` with no person looking at it.
- **The free endpoint.** NVIDIA's hosted endpoint has no documented rate limits or SLA. The `/v1/systemone` path is not supported.

## Known limits

- **Probabilities are rounded to 4 decimals.** A long unrounded fraction can pass the check for a payment card number (about one 16-digit fraction in ten does), and a delivered file that holds one is refused. The check has no exception for decimals. The decision log keeps the unrounded numbers.
- **A threshold needs tuning** for the decision model; see the results above.
