# Pipelines

This guide explains `/pipeline`: fixed workflows that run the same way every time.

A pipeline is a JSON file of steps (read a file, summarise, classify, file it, write a report). You write or import it, approve it once, and run it by name. The agent does not run or edit pipelines.

```text
/pipeline check --from examples/pipelines/inbox-triage/pipeline.json
/pipeline create inbox-triage --from examples/pipelines/inbox-triage/pipeline.json
/attach ./examples/pipelines/inbox-triage/inbox/01-double-charge.txt
/pipeline run inbox-triage file=a1
Run 3f9a1c20: completed
  summary: ...
  classification: ...
  report: triage-01-double-charge.md v1 (see /files)
```

`a1` is the id `/attach` gave the file; `/attachments` lists them.

Or describe it and let the built-in designer write it:

```text
/pipeline create mail-triage -- read a message, classify it, file it and deliver a report
Designing mail-triage...
  round 1: fixing 2 problems
  round 2: accepted
(the preview; approve it with y)
Saved mail-triage revision 1.
```

## How it works

It works like an n8n workflow:

- **Typed nodes:** each node's output has a declared shape, and model output is checked against it before the next node sees it.
- **Parallel steps and joins:** independent nodes run in parallel; a join waits for all of them.
- **Routes in code:** a `switch` picks a route by comparing fields in code, never by asking the model.
- **A record of every run:** each run is kept node by node and can be inspected.

<p align="center"><a href="../assets/pipeline.svg"><img src="../assets/pipeline.svg" width="100%" alt="An n8n-style pipeline, inbox-triage. read feeds summary, keywords and classify, which run in parallel; after all three, a route switch picks review (unclear or low confidence), urgent or else. The urgent and normal branches draft an answer with the model and move the file; all branches meet at report, then deliver. One live run is highlighted: a duplicate-charge message was classified billing, high, 0.97, took the urgent route, was filed in billing/urgent/ and delivered triage-01-double-charge.md, while review, normal_answer and normal_move were skipped. Below, the input message, the typed classification passed to the route, and the routes of all five demo messages."/></a></p>

## Commands

| Command | What it does |
| --- | --- |
| `/pipeline list` | your pipelines |
| `/pipeline show NAME [--revision N] [--json]` | inputs, nodes and routes in reading order, or the JSON |
| `/pipeline create NAME --from FILE.json` | import a file: preview, then approve to save |
| `/pipeline create NAME -- DESCRIPTION` | the designer writes it from your description and checks it; you preview and approve |
| `/pipeline edit NAME --from FILE.json` | a new revision: diff, then approve |
| `/pipeline edit NAME -- WHAT TO CHANGE` | the designer changes it: diff, then approve |
| `/pipeline check --from FILE.json` | validate without saving; unlike `create`, it also checks what this setup can do (a decision model, file delivery) |
| `/pipeline delete NAME` | retire it (`[y/N]`); history is kept and the name stays taken |
| `/pipeline run NAME [key=value ...]` | run it in this chat |
| `/pipeline runs [NAME]` | this chat's runs, newest first |
| `/pipeline trace RUN [NODE]` | every node's status and time and the route taken; with `NODE`, its input and output |
| `/pipeline resume RUN` | continue a stopped or interrupted run |
| `/pipeline stop RUN` | stop a running run (also from another window); on a stopped or interrupted run, cancel it for good |

- A value in `key=value` is read as JSON when it is valid JSON (`n=3`, `l='["a"]'`), else as text. To keep `3` as text write `s='"3"'`.
- A `file` input takes an attachment id (`a2`) or a path in the chat folder (`inbox/mail.txt`).
- `--from` reads a UTF-8 JSON file of at most 1 MB on your machine.
- With `--`, the designer gets at most three tries to pass the checks. Ctrl+C stops it and saves nothing. `/runs` records the design as a turn.
- Problems print as `path: message (hint) [code]`.

## The format

The full reference, with every node's arguments and the error codes, is [`examples/pipelines/GUIDE.md`](../examples/pipelines/GUIDE.md). To have any LLM write a pipeline, paste [`PIPELINE-LLM.md`](../examples/pipelines/PIPELINE-LLM.md) into it. In short:

- **`inputs`:** named, typed values (`string`, `number`, `list`, `file`, ...) with `required`, `default` and limits.
- **`nodes`:** steps with an `id`, an `op` (such as `file.read_text@1`, `llm.classify@1`, `file.move@1`, `report.render@1`, `file.deliver@1`; `switch` picks a route) and `args`.
- **Values in `args`:** `{"$ref": "nodes.read.text"}` takes an input or an earlier node's field; `{"$template": "triage-{nodes.read.stem}.md"}` builds text; `{"one_of": [...], "else": ...}` takes the alternative that ran (without `else`, one of them must run on every path).
- **`control`:** `start`; `next` (what runs after a node, several at once if parallel); `after_all` (run a node when all of a group is done); a `switch` node's `routes` (`when` a condition `go_to` a node, else `otherwise`).
- **`outputs` and `finish`:** what the run returns, and what a path's last node adds. When parallel paths end, all of them add, and `needs_input` outranks `completed` as the run's status.

The [`decide.*` steps](decision-models.md) ask a decision model instead of the chat model.

## Runs

The chat prints `[pipeline] 3/12 classify (llm.classify@1)` when a node starts and `... ok 2.1s` (or `failed`) when it ends, and a `[file]` line for a file the pipeline delivers. Each node is also a step in `/runs` (kind `pipeline`), with its model calls and tokens. A run ends `completed`, `needs_input`, `failed` or `stopped`. A run whose process died reads `interrupted`; a stopped or interrupted run you cancel reads `cancelled`.

- A model reply that doesn't fit the node's schema is retried; if it still doesn't fit, the node fails with `invalid_output`. A provider failure ends as `model_error`.
- The first Ctrl+C pauses after the running nodes. The second stops the run now and ends it `stopped`: a node still running is not waited for, its result is dropped and it runs again on resume.
- `/pipeline resume RUN` continues from the nodes already done.
- A chat that only ran pipelines is still listed by `/threads`, and `/switch`, `/rename` and `/delete` work on it.

## If a saved pipeline no longer starts

The check has become stricter. A pipeline saved earlier may now be refused when you run it, and need a fix. For example:

- a negative `max_chars`;
- a `llm.classify@1` field named `reason` or `confidence`;
- a `one_of` without `else` that misses a branch, even if earlier runs took only covered branches.

The run prints the problem. Fix it with `/pipeline edit`.

## Folders

A pipeline reads and writes the chat's own folder. With `SANDBOX_ISOLATION=none` (shared mode), all chats share one folder, so pipelines get no folder isolation there: a pipeline can reach every user's chats (their `uploads/<user>/<chat>/` folders), not only its own.

## Known limits

- There are no loops.
- A stopped chat-model step can hold back `/pipeline resume` until the provider client's wait before a retry ends (up to 120 s).

## Example: inbox triage

The pipeline in the diagram reads a customer message, summarises it, pulls keywords and classifies it in parallel. Then it routes it: low confidence goes to review; urgent and normal messages get a drafted reply. It files the message and delivers a Markdown report.

[`examples/pipelines/inbox-triage/`](../examples/pipelines/inbox-triage/) holds the definition, five sample messages, and the run log and traces of a live run. Its README has the results. A variant that uses the decision model is in [`inbox-triage-decide/`](../examples/pipelines/inbox-triage-decide/).
