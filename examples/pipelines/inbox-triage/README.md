# Example pipeline: inbox triage

An n8n-style pipeline for `/pipeline` (v0.8.0). It reads a message, summarises it, extracts
keywords and classifies it in parallel. It then picks a branch by category and urgency, files
the message in a folder, drafts an answer and delivers a Markdown report.

It was run live on 2026-11-30, as test user `tools-check`, with the configured chat model and
the OpenShell sandbox. The test chat was deleted afterwards.

## Files

| File | What it is |
|---|---|
| `pipeline.json` | The definition (same as `tests/fixtures/pipelines/triage.json`) |
| `inbox/*.txt` | The five sample messages it was run on |
| `reports/*.md` | The five reports the runs delivered (as they appeared in `/files`) |
| `run-log.txt` | The terminal output of the import and the five runs, with each node's start and finish |
| `traces.txt` | `/pipeline trace` of each run, and one node's input and output |

## The graph

![inbox-triage, n8n style, with the live run e748a1ee highlighted](../../../assets/pipeline.svg)

```
read ─┬─ summary ──┐
      ├─ keywords ─┼─ (after all three) ─ route ─┬─ review                    ─┐
      └─ classify ─┘                             ├─ urgent_answer → urgent_move ├─ report → deliver
                                                 └─ normal_answer → normal_move ┘
route:
  category is null, or confidence < 0.6 → review   (file it under review/, no answer)
  urgency == "high"                     → urgent   (answer, file it under <category>/urgent/)
  otherwise                             → normal   (answer, file it under <category>/)
```

Five nodes call the model: `summary`, `keywords`, `classify`, and whichever answer node runs
(`urgent_answer` or `normal_answer`). Everything else is plain code, including the route.

## How to run it

```
/attach or write the message into the chat folder, e.g. inbox/mail.txt
/pipeline create inbox-triage --from examples/pipelines/inbox-triage/pipeline.json   (approve)
/pipeline run inbox-triage file=inbox/mail.txt
/pipeline runs                      list this chat's runs
/pipeline trace RUN                 every node's status and time, and the route
/pipeline trace RUN classify        that node's input and output
/files                              the delivered report
```

Optional inputs: `categories='["billing","technical","sales","other"]'` and `min_confidence=0.6`.

## Results

All five runs completed, and each message took the expected route.

| Message | Category | Urgency | Confidence | Route | Filed in | Time |
|---|---|---|---|---|---|---|
| 01 duplicate charge, books close tonight | billing | high | 0.97 | urgent | `billing/urgent/` | 14.3 s |
| 02 which plan has API access, no rush | sales | low | 0.95 | normal | `sales/` | 10.7 s |
| 03 40 users can't log in, production down | technical | high | 0.98 | urgent | `technical/urgent/` | 11.3 s |
| 04 CSV export, whenever you have a minute | technical | low | 0.95 | normal | `technical/` | 14.9 s |
| 05 "re: the thing from before – same as last time?" | other | low | 0.40 | review (confidence < 0.6) | `review/` | 7.5 s |

- **Routing.** The two urgent requests went to the urgent branch and the two routine ones to
  the normal branch. The vague message was classified with low confidence and sent to review,
  where it gets "Needs manual review." instead of an answer.
- **Parallelism.** In every run, `summary`, `keywords` and `classify` started together, and
  `route` waited for all three (see `run-log.txt`).
- **Skipped branches.** The trace marks the branches not taken as `skipped`. For example, run
  `e748a1ee` took `urgent_answer`, so `review`, `normal_answer` and `normal_move` were skipped.
- **Delivery.** Each run delivered one report, `triage-<message>.md`, which `/files` lists.
- **Cleanup.** After the demo, deleting the chat removed its runs, their checkpoints and the
  delivered files.

## What the test found

These are quality issues, not engine bugs. Not fixed yet, except where noted:

1. **The draft answer is hard to read.** `report.render` shows an object as a two-column
   table, so the answer's `body` becomes one table cell with its line breaks flattened. The
   body also repeats the subject. Better: render a `{subject, body}` value as a subject line
   and paragraphs (a rule in `report.render`), or have the pipeline pass the body text only.
2. **Sometimes a structured reply is cut short.** Message 05's `reason` ends at
   `"…unspecified prior matter ("`, and message 02's draft ends with a stray `"}`. That looks
   like the model writing an unescaped quote inside its JSON, which the provider's
   structured-output parsing accepted up to that point. Our schema check passes it, because
   the string is still valid. Possible fixes:
   - use the provider's strict JSON-schema mode where it supports it;
   - in `llm.*`, reject strings ending in `"}` or with unbalanced brackets, and retry.
3. **The draft answers promise things nobody has checked.** For example: "we have identified
   the duplicate charge… processing the refund today". The prompt should say drafts must not
   claim actions or facts that aren't in the message. That's a one-line change to the
   `instructions` in `pipeline.json`. v0.9.2 makes that change: both draft instructions now
   tell the model not to promise refunds, fixes, deadlines or other actions, and not to state
   facts it was not given.
4. **Keywords for a message with no content** are its stop words ("re", "thing", "from"…).
   That's expected; the review route covers this case.

## Tests

The automated tests for release 1 pass: 1596 in the full suite. The pipeline-specific files hold:

| File | Tests | What they cover |
|---|---|---|
| `test_pipeline_definition.py` | 14 | the format, input binding, `$ref`/`$template`/`one_of`, conditions, schema subset |
| `test_pipeline_validate.py` | 49 | every validation rule, exclusivity, barriers, speed on large graphs |
| `test_pipeline_ops.py` | 6 | data ops, report rendering, capabilities |
| `test_pipeline_files.py` | 37 | chat-folder confinement, shell quoting, no overwrite, idempotent moves, delivery |
| `test_pipeline_llm.py` | 20 | schema-checked model nodes, retries, the per-call document fence |
| `test_pipeline_runs_store.py` | 14 | execution records, leases, stop/cancel, fencing, crash detection |
| `test_pipeline_engine.py` | 39 | compile and run, parallelism, routes, failures, stop, resume, crash recovery, tokens |
| `test_pipeline_service.py` | 12 | create/edit/delete with revision checks, readable view, runtime wiring |
| `test_pipeline_command.py` | 26 | `/pipeline` parsing and every subcommand |
| `test_pipeline_triage.py` | 1 | end to end through the REPL: import, two runs, trace, `/files`, rename, delete |
| `test_versioned_store_expect.py` | 6 | "save only if still revision N" across connections |
