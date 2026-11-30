# Pipeline guide, `/pipeline check`, and a file for any LLM — design

Approved by the user on 2026-11-30. It comes after pipelines release 1 (v0.8.0) and before
release 2, the designer agent.

## Why

Today the only explanation of the pipeline JSON is a short summary in the README and the
triage example. The node types, their arguments and their output fields exist only in the
code, and errors only show up at `/pipeline create`. The user wants:
- people to be able to write a pipeline;
- any LLM, including one outside this app, to be able to write a pipeline from a
  description;
- a way to check a file before importing it.

## Goals

1. **`examples/pipelines/GUIDE.md`, for people:**
   - what a pipeline is and how it runs;
   - the format step by step;
   - a node reference;
   - common errors and how to fix them;
   - a walkthrough that builds the triage example.
2. **`examples/pipelines/PIPELINE-LLM.md`, a self-contained file** to paste into any LLM
   along with a request. It holds:
   - an instruction to return only the JSON;
   - the exact rules: node types with their arguments and outputs, value forms, control,
     conditions, limits, and the validator's rules written as checks;
   - two complete valid examples;
   - a self-check list.
3. **`/pipeline check --from FILE.json`:** it validates the file without saving it.
   - It runs the same checks as `create`, plus the current capabilities (e.g. `FILE_OUTPUT`).
   - It prints each problem as `path: message (hint) [code]` (no `(hint)` when there is none). `create` and `edit` use the same line.
   - On success it prints `OK: N nodes, R routes, model in M nodes, changes files in F`.
   - It stores nothing and asks for no approval.

## Non-goals

- `/pipeline ops`, `/pipeline new` and an editor JSON Schema. The user chose not to do these
  now.
- Changing the format or the ops.

## Approach (one sensible way)

**Generated parts:** `features/pipelines/docs.py` renders, from code:
- the **node reference**: for each op in `CATALOG`, its id, kind, description, arguments
  (type, required, default) and output fields, plus an example node;
- the **error table**: every diagnostic code that `definition.py` or `validate.py` can emit,
  with its cause and its fix.

**Markers:** both files are committed. Their generated parts sit between markers:

```
<!-- generated:ops -->
...
<!-- /generated:ops -->
```

**Commands and checks:**
- `uv run python -m deep_agents_demo.features.pipelines.docs` rewrites the generated
  parts in place.
- A test fails when a committed file differs from what the generator renders (it says "run
  the command above").
- A second test fails when a diagnostic code has no entry in the error table.

**Where the files go:** in `examples/pipelines/`, next to the example. `docs/` is
git-ignored, because it holds the user's own documents for RAG.

**A second example:** `examples/pipelines/summarize-report/pipeline.json` is a small linear
pipeline (read, summarise, extract, report, deliver) for the LLM file and the guide.

## Checks

- Every fenced `json` block that is a whole definition, in `GUIDE.md` and
  `PIPELINE-LLM.md`, validates (`validate` returns `[]`).
- The generated parts are fresh, and every error code is documented.
- `/pipeline check`:
  - a valid file prints OK with the counts;
  - an invalid file prints its diagnostics;
  - a missing file, a non-UTF-8 file and a file over 1 MB give the same messages as
    `create`;
  - nothing is saved and nothing is asked.
- **Live eval** (`evals/pipeline_authoring.py`, run by the controller):
  - give the configured chat model `PIPELINE-LLM.md` plus three requests;
  - validate each reply as returned;
  - report how many are valid on the first try.

  Failures feed back into the wording of `PIPELINE-LLM.md`.

## Calls I made

- The file is named `PIPELINE-LLM.md`, a plain Markdown file of at most about 20 KB.
- Generated blocks are kept in committed files rather than written at build time, so they
  read on GitHub.
- The README's Pipelines section links to both files and mentions `check`.
- The release is v0.8.1.
