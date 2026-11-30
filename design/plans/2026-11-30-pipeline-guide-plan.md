# Pipeline guide, `/pipeline check`, LLM file — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the pipeline JSON learnable by people and by any LLM, and checkable before
import.

**Architecture:**
- **Generator:** `features/pipelines/docs.py` renders the node reference and the error
  table from `CATALOG` and a documented error map.
- **Committed docs:** the generated parts sit between markers in the committed Markdown, and
  tests keep them fresh.
- **Command:** `/pipeline check` reuses `PipelineService` validation without saving.

**Tech Stack:** Python 3.11+, unittest. There is no new dependency.

**Spec:** `design/specs/2026-11-30-pipeline-guide-design.md`

## Global Constraints

- **Tests:** `uv run python -m unittest discover -s tests` (one file:
  `-p "test_x.py"`). There is no pytest.
- **Commits:** one line, no trailer, never Co-Authored-By. Work on branch `pipeline-guide`.
- **Markers:** `<!-- generated:ops -->` … `<!-- /generated:ops -->` and
  `<!-- generated:errors -->` … `<!-- /generated:errors -->`.
- **Regenerate command:** `uv run python -m deep_agents_demo.features.pipelines.docs`.
- **Files:**
  - `examples/pipelines/GUIDE.md`;
  - `examples/pipelines/PIPELINE-LLM.md` (at most 24 KB; ruled up from 20 KB);
  - `examples/pipelines/summarize-report/pipeline.json`.
- **`check` output:**
  - on success: `OK: {n} nodes, {r} routes, model in {m} nodes, changes files in {f}`;
  - on problems: one `path: message (hint) [code]` line per diagnostic (also used by `create`/`edit`; ruling after the final review);
  - it saves nothing and asks for no approval.
- **No `.env`, no network in tests.**

## Review Focus

1. **A stale guide.** If a catalog op changes its args, the freshness test must fail, naming
   the command to run (Task 1, `test_committed_docs_are_fresh`).
2. **An undocumented error code.** A new code added to `validate.py` must fail the coverage
   test (Task 1, `test_every_error_code_is_documented`).
3. **`check` on a file `create` would refuse for capability reasons** (`FILE_OUTPUT=never`):
   it must report `capability_unavailable` (Task 2, `test_check_reports_capabilities`).
4. **JSON examples in the docs that don't validate:** every whole-definition `json` block
   must pass (Task 3, `test_doc_examples_validate`).
5. **The LLM file growing past its size budget:** a test checks 24 KB (ruled up from 20 KB) (Task 3).

---

### Task 1: The generator

**Files:**
- Create: `src/deep_agents_demo/features/pipelines/docs.py`
- Test: `tests/test_pipeline_docs.py`

**Interfaces:**
- `ERRORS: dict[str, tuple[str, str]]`: code → (cause, fix). It covers every code that
  `definition.py` and `validate.py` emit.
- `render_ops() -> str`: Markdown.
  - One `### op.id` section per op, in catalog order.
  - Each section has the kind (`model`, `changes files` or `plain code`), the description, an
    argument table (`| Argument | Type | Required | Default | Notes |`), an output-fields
    table or the line "the object described by its `schema` argument", and the example node
    as a fenced `json` block, when the op has one.
- `render_errors() -> str`: a Markdown table `| Code | What it means | How to fix it |`,
  sorted by code.
- `render_switch() -> str`: the `switch` control node, documented like an op. It isn't in
  `CATALOG`.
- `refresh(path: Path) -> bool`: replaces the text between each marker pair with the fresh
  render, and returns whether it changed.
- `main()`: refreshes `GUIDE.md` and `PIPELINE-LLM.md`, and prints which files changed.
  `python -m deep_agents_demo.features.pipelines.docs` runs it.

- [ ] **Step 1: Write the tests.**

```python
def test_every_error_code_is_documented(self):
    # regex over definition.py and validate.py sources for codes passed to add(...)/Diagnostic(...)
    # (first string argument, or code="..."); every one is a key of ERRORS
def test_render_ops_covers_every_op(self):   # each CATALOG id appears as a "### " heading; render_switch mentions "otherwise"
def test_refresh_replaces_only_between_markers(self):   # temp file with text, markers, text: outer text unchanged
def test_committed_docs_are_fresh(self):   # skipped until Task 3 creates the files (skipUnless exists);
    # refresh on a copy changes nothing; failure message names the regenerate command
```

- [ ] **Step 2: Run the tests and watch them fail.**
- [ ] **Step 3: Implement.** Argument types come from each arg's schema subset. Reuse the
  type names of `schema.py`, and show `file` for file arguments and `any` when there is no
  type.
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit** with "Pipelines: generate the node reference and error table from
  the code".

### Task 2: `/pipeline check`

**Files:**
- Modify:
  - `src/deep_agents_demo/features/pipelines/service.py`: add `check(source) -> CheckResult`;
  - `src/deep_agents_demo/ui/cli/pipeline_command.py`: parse `check --from PATH`, reuse the
    `--from` reader, and add `check` to usage and help;
  - `startup/runtime.py`, only if the service needs the capabilities.
- Test: `tests/test_pipeline_command.py`, `tests/test_pipeline_service.py`

**Interfaces:**
- `@dataclass CheckResult(diagnostics: list, nodes: int, routes: int, model: int,
  effects: int)`.
  - `routes` is the total number of routes over all switches.
  - `model` and `effects` count ops of kind `model` and `effect`.
- `PipelineService.check(source, capabilities=None) -> CheckResult`. It parses and runs
  `validate(source, capabilities=capabilities)`. It never saves.
- The service gets the runtime's capabilities. Pass them in when building the service in
  `runtime.py`, e.g. `PipelineService(store, user, capabilities=capabilities(settings))`.

- [ ] **Step 1: Write the tests.**

```python
def test_check_valid_file_prints_ok_counts(self):   # triage -> "OK: 12 nodes, 3 routes, model in 5 nodes, changes files in 4"
def test_check_invalid_file_prints_diagnostics(self):   # one "path: message (hint) [code]" line each
def test_check_reports_capabilities(self):   # capabilities without file_output -> capability_unavailable line
def test_check_saves_nothing_and_asks_nothing(self):   # store empty; interaction.decide never called
def test_check_file_errors_match_create(self):   # missing / not UTF-8 / > 1 MB / directory: same messages as create
```

- [ ] **Step 2: Run the tests and watch them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the file, `test_cli.py`, then the whole suite.**
- [ ] **Step 5: Commit** with "Pipelines: /pipeline check validates a file without saving
  it".

### Task 3: GUIDE.md, PIPELINE-LLM.md, the second example, and the README

**Files:**
- Create:
  - `examples/pipelines/GUIDE.md`
  - `examples/pipelines/PIPELINE-LLM.md`
  - `examples/pipelines/summarize-report/pipeline.json`
  - `tests/test_pipeline_doc_examples.py`
- Modify: `README.md` (Pipelines section: links to both files, and `check` in the command
  table and the example).

**Content:**
- **`GUIDE.md`**, in this order:
  1. **What a pipeline is:** how a run works (parallel steps, `after_all` joins,
     code-decided routes, typed data).
  2. **The file, top-level keys.**
  3. **`inputs`:** every type with its limits.
  4. **Values:** literal, `$ref` paths (`inputs.X`, `nodes.ID`, `nodes.ID.FIELD`),
     `$template` and `{{ }}`, and `one_of`/`else`.
  5. **Control:**
     - `start`, `next`, `after_all`;
     - joins: when several `next` edges may meet;
     - `switch` and its routes;
     - conditions: every operator, `any`/`all`/`not`, and typed comparison;
     - why you test `is_null` first.
  6. **`outputs` and `finish`.**
  7. **Node reference:** the generated `ops` block plus `render_switch()`.
  8. **Common errors:** the generated `errors` block.
  9. **Walkthrough:** build the triage example in 5 steps, each step a small valid JSON
     fragment explained, ending with the full file (the same as
     `inbox-triage/pipeline.json`).
  10. **Testing your pipeline:** `/pipeline check`, `create`, `run`, `trace`.
  11. **Writing one with an LLM:** point to `PIPELINE-LLM.md`.
- **`PIPELINE-LLM.md`**, at most 24 KB (ruled up from 20 KB), written as instructions to a model:
  - **Role and output contract:** return exactly one JSON object, no prose, no code fence.
    The pipeline name is not in the JSON.
  - **The format in compact, exact terms:** each key and allowed value.
  - **The generated `ops` block** and the switch.
  - **The rules the validator enforces,** as a checklist: references only to nodes that
    surely ran; `one_of` for branch-only nodes; no two parallel `next` edges into one node
    (use `after_all`); every switch ends with `otherwise`; no cycles; every node reachable;
    every path ends at a terminal; typed comparisons; `is_null` before ordered comparisons;
    paths are relative inside the chat folder; at most 50 nodes, 20 inputs and 64 KB; no
    `for_each`.
  - **Two examples:** summarize-report and triage, each as a complete `json` block.
  - **A self-check list** before answering.
  - **A closing line:** "the user will run `/pipeline check --from FILE.json`".
- **`summarize-report/pipeline.json`:** a linear pipeline.
  - Inputs: a `file` input and a `format` enum (markdown/json).
  - Nodes: read → summarize (`max_chars` 1000), and read → extract (title, author, date,
    `topics[]`, both after read, in parallel) → `after_all` → report → deliver.

- [ ] **Step 1: Write the tests.**

```python
def test_doc_examples_validate(self):   # every ```json block in GUIDE.md and PIPELINE-LLM.md that parses to a dict with
    # "schema_version" validates with validate(...) == []; fragments without schema_version are skipped
def test_llm_file_size(self):   # PIPELINE-LLM.md <= 20 * 1024 bytes
def test_examples_validate(self):   # both examples/pipelines/*/pipeline.json validate
def test_llm_file_triage_example_matches(self):   # the triage block in PIPELINE-LLM.md equals inbox-triage/pipeline.json (parsed)
```

- [ ] **Step 2: Write the files.** Run the regenerate command to fill the generated blocks.
- [ ] **Step 3: Run `test_pipeline_doc_examples.py`, `test_pipeline_docs.py`** (the freshness
  test now runs), **then the whole suite.**
- [ ] **Step 4: Commit** with "Pipelines: a guide for people and a file for any LLM to write
  pipelines".

### Task 4: Live authoring eval (controller)

**Files:**
- Create: `evals/pipeline_authoring.py`. It is run by hand, not in the suite; follow the
  existing `evals/*.py` style.

**Interfaces:** `uv run python -m evals.pipeline_authoring [--model NAME]`. For each of 3
requests it:
1. sends `PIPELINE-LLM.md` as the system message and the request as the user message, to
   the configured chat model;
2. strips nothing;
3. parses the reply as JSON, runs `validate`, and records the result as valid, invalid
   (with codes) or not JSON.

It prints a table and the valid-on-first-try rate. The three requests:
- "Summarise a text file in at most 500 characters and deliver a Markdown report."
- "Classify a support email as bug, question or feature request; if bug, also extract
  steps to reproduce; write a JSON report."
- "Read a meeting transcript; in parallel extract decisions and action items with owners;
  if there are no action items say so in the report; deliver Markdown."

- [ ] **Step 1:** Write the script, with a `--dry-run` that only checks it imports and loads
  the file. Add a smoke test of `--dry-run` with no network.
- [ ] **Step 2:** Commit with "Evals: can an LLM write a valid pipeline from
  PIPELINE-LLM.md".
- [ ] **Step 3 (controller):** run it live. If a reply is invalid, improve the wording of
  `PIPELINE-LLM.md` for that failure (not the validator), regenerate, re-run, and record
  the rates before and after.
