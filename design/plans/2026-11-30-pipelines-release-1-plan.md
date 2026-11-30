# Pipelines, release 1 (v0.8.0) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `/pipeline` command that imports, versions, shows, deletes and runs the user's
n8n-style JSON pipelines. Each run is compiled to a LangGraph graph and leaves an inspectable,
stoppable, resumable execution record. The designer agent is **not** in this release (it's
release 2); definitions come in through `--from FILE.json`.

**Architecture:**
- **Feature package:** a new `features/pipelines/` package holds:
  - the definition model;
  - the validator;
  - the op catalog;
  - the compiler;
  - the runner;
  - a user-scoped service.
- **Persistence:** definitions live in a `VersionedStore` that gains conditional writes, and
  executions in a new per-chat `PipelineRunStore` that joins `Chats(stores=...)`.
- **CLI:** the command lives in `ui/cli/pipeline_command.py` and is wired into `repl.py` the
  way `/room` is.

**Tech Stack:**
- Python 3.11+;
- LangGraph 1.2.x `StateGraph` (made a direct dependency);
- SQLite;
- Pydantic, for `with_structured_output`;
- unittest.

**Spec:** `design/specs/2026-11-30-pipelines-design.md`. Everything in it except §7 (the
designer) and the designer's tests is in scope. `/pipeline create NAME -- DESCRIPTION` and
`edit NAME -- ...` must answer "Writing a pipeline from a description comes in the next
release; use --from FILE.json for now."

## Where the feature lives

```
src/deep_agents_demo/
  features/pipelines/          NEW: everything the pipeline engine is
    __init__.py
    definition.py              parse a definition JSON into typed specs; canonical JSON; names; limits; Diagnostic
    values.py                  bind run inputs; resolve $ref / $template / one_of against a run's state
    conditions.py              typed switch conditions (eq … not_in, is_null, any/all/not)
    schema.py                  the JSON-Schema subset: check a schema, check a value, build a Pydantic model
    validate.py                every save- and run-time rule of spec §4 -> list[Diagnostic]
    folder.py                  ChatFolder: read/write/move inside one chat's folder, path checks
    ops/
      __init__.py              Op, OpContext, the CATALOG and catalog_view()
      data.py                  data.filter@1, data.merge@1, report.render@1
      files.py                 file.read_text@1, file.write@1, file.move@1, file.deliver@1
      llm.py                   llm.summarize@1, llm.extract@1, llm.classify@1, llm.write@1
    compile.py                 Definition -> LangGraph StateGraph
    runner.py                  PipelineRunner: start, resume, stop flag, Ctrl+C, events, records
    service.py                 PipelineService: list/get/prepare/save/delete for one user
    view.py                    readable text of a definition (show, the approval preview)
  persistence/pipeline_runs.py NEW: PipelineRunStore (executions, per chat; a ChatStore)
  persistence/versioned_store.py   save/remove gain expect=; RevisionConflict
  features/files/feature.py    the send_file checks move into deliver_file(), shared with file.deliver
  startup/resources.py         opens pipelines.sqlite and pipeline_runs.sqlite
  startup/runtime.py           Runtime.pipelines, Runtime.pipeline_runner; Chats gets the run store
  models/events.py             StepStarted/StepFinished kind "pipeline"
  ui/cli/pipeline_command.py   NEW: parse /pipeline lines; list/show/runs/trace text
  ui/cli/repl.py               @command("pipeline") wired like /room
tests/
  test_versioned_store_expect.py, test_pipeline_definition.py, test_pipeline_validate.py,
  test_pipeline_ops.py, test_pipeline_files.py, test_pipeline_llm.py, test_pipeline_runs_store.py,
  test_pipeline_engine.py, test_pipeline_service.py, test_pipeline_command.py,
  test_pipeline_triage.py
```

Release 2 will add `features/agents/builtins.py` (the designer) and
`features/pipelines/feature.py` (its specialist-only tools), and fill in `create`/`edit` with a
description.

## Global Constraints

- **Test command:** `uv run python -m unittest discover -s tests`; for one file,
  `uv run python -m unittest discover -s tests -p "test_x.py"`. There's no pytest.
- **Commits:** one line, no trailer, never Co-Authored-By. Commit only on the feature branch
  `pipelines`.
- **Names:** a pipeline name matches `[a-z0-9][a-z0-9-]{0,47}`.
- **Definition limits:** `schema_version` 1; at most 50 nodes; at most 20 inputs; at most 64 KB
  of JSON. A `--from` file is UTF-8 JSON of at most 1 MB.
- **Run limits:**
  - `PIPELINE_TEXT_MAX` 200,000 characters;
  - `PIPELINE_CONCURRENCY` 4;
  - each node's `input`/`output` kept in the record cut to 64 KB, with a note;
  - heartbeat staleness 10 minutes;
  - a run id is 8 hex characters.
- **Model nodes:**
  - `llm.summarize` defaults to `max_chars` 800, measured in code points, with one shortening
    retry;
  - extraction, classification and writing get one retry with the errors;
  - `reason` is at most 300 characters;
  - schemas are at most 3 levels deep.
- **Conditions:** nested at most 4 levels.
- **Run thread:** `"<chat thread>:pipeline:<run_id>"`. The run store has
  `thread_markers = (":pipeline:",)`.
- **Delivery key:** `pipeline:<run_id>:<node_id>`.
- **Run statuses:** `running`, `completed`, `needs_input`, `failed`, `stopped`, `interrupted`,
  `cancelled`.
- **Node statuses:** `running`, `ok`, `failed`, `skipped`.
- **Message:** release 1's answer to `create` or `edit` with `--` is exactly: "Writing a pipeline
  from a description comes in the next release; use --from FILE.json for now."
- **Hosts and secrets:** never read or print `.env`, and no network access in tests.

## Review Focus

1. **A model value used in a path:** a `$template` such as `{nodes.classify.category}/urgent`,
   with category `../../etc` or `/abs` or `a\..\b`, must fail the node, never write outside the
   chat folder (Task 5: `test_model_value_cannot_escape_the_folder`).
2. **Resume after a delivery:** a resumed run whose `file.deliver` already committed must not
   create v2 (Task 9: `test_resume_after_delivery_keeps_one_version`).
3. **Approving a stale preview:** an edit previewed from revision 1, approved after another
   window saved revision 2, must give a conflict, not overwrite (Task 10:
   `test_approving_a_stale_edit_conflicts`).
4. **Shell-hostile input values:** `key=value` with quotes, `=` inside the value, unicode, or a
   JSON-looking string that should stay a string (Task 11:
   `test_values_keep_equals_quotes_and_unicode`).
5. **A switch whose taken branch skips a node** that `report` reads without `one_of`: this must
   be caught by validation, not crash at run time (Task 3:
   `test_reference_to_a_branch_node_needs_one_of`).

---

### Task 1: Conditional writes in `VersionedStore`

**Files:**
- Modify: `src/deep_agents_demo/persistence/versioned_store.py`
- Test: `tests/test_versioned_store_expect.py`

**Interfaces:**
- Produces:
  - `class RevisionConflict(Exception)` with `.current: int | None`: `None` when the name is
    unused, the current version otherwise, a retired name included.
  - `NEW = "new"`.
  - `VersionedStore.save(scope, owner, name, files, action, expect: int | str | None = None) -> int`.
  - `VersionedStore.remove(scope, owner, name, expect: int | None = None) -> int`.
  - `PIPELINE_TABLES = ("pipelines", "pipeline_versions", "pipeline_installs")`.

- [ ] **Step 1: Write the failing tests**

```python
def test_new_refuses_a_used_or_retired_name(self):
    store.save("user", "u", "p", {"a": "1"}, "create", expect=NEW)
    with self.assertRaises(RevisionConflict) as caught:
        store.save("user", "u", "p", {"a": "2"}, "create", expect=NEW)
    self.assertEqual(caught.exception.current, 1)
    store.remove("user", "u", "p", expect=1)
    with self.assertRaises(RevisionConflict):
        store.save("user", "u", "p", {"a": "3"}, "create", expect=NEW)

def test_expect_checks_the_current_version(self):
    store.save(..., expect=NEW)                      # v1
    self.assertEqual(store.save(..., expect=1), 2)
    with self.assertRaises(RevisionConflict) as caught:
        store.save(..., expect=1)
    self.assertEqual(caught.exception.current, 2)

def test_two_connections_editing_v1_give_one_v2_and_one_conflict(self):
    # two VersionedStore objects on the same file, two threads released together
    # by a threading.Barrier, both save(expect=1): exactly one returns 2, one raises

def test_without_expect_nothing_changes(self):   # skills/agents behaviour, unconditional
```

- [ ] **Step 2: Run them and see them fail.** Run
  `uv run python -m unittest discover -s tests -p "test_versioned_store_expect.py"`.
  Expected: an ImportError on `RevisionConflict`.
- [ ] **Step 3: Implement.** In `_add_version`, the read of `current_version`/`removed` and the
  write happen inside one `BEGIN IMMEDIATE` transaction on the connection, with the existing
  `RLock` held. Set `timeout=10` on `sqlite3.connect` so another process waits rather than
  failing. `expect=NEW` conflicts if any row exists, removed or not.
- [ ] **Step 4: Run the file, then the whole suite.** Expected: all OK.
- [ ] **Step 5: Commit.** "Versioned store: saves and removes can require the version they
  were based on".

### Task 2: Definition model, values, conditions, schema subset

**Files:**
- Create:
  - `src/deep_agents_demo/features/pipelines/__init__.py`
  - `definition.py`, `values.py`, `conditions.py`, `schema.py` (all in that package)
- Modify: `pyproject.toml` (add `"langgraph>=1.2,<2"`; then `uv lock`)
- Test: `tests/test_pipeline_definition.py`

**Interfaces:**
- Produces, in `definition.py`:
  - `NAME_RE`, `SCHEMA_VERSION = 1`, `MAX_NODES = 50`, `MAX_INPUTS = 20`,
    `MAX_JSON = 64 * 1024`.
  - `@dataclass(frozen=True) Diagnostic(code: str, path: str, message: str,
    hint: str = "", node: str | None = None)`.
  - `class DefinitionError(ValueError)` with `.diagnostics: list[Diagnostic]`.
  - `@dataclass(frozen=True) InputSpec(name, type, required=False, default=MISSING,
    minimum=None, maximum=None, min_length=None, max_length=None, values=(), items=None,
    max_items=None, description="")`.
  - `@dataclass(frozen=True) NodeSpec(id: str, op: str, args: dict,
    routes: tuple[dict, ...] = ())`.
  - `@dataclass(frozen=True) Definition(raw: dict, description: str,
    inputs: dict[str, InputSpec], nodes: dict[str, NodeSpec], start: str,
    next: dict[str, tuple[str, ...]], after_all: tuple[tuple[tuple[str, ...], str], ...],
    outputs: dict, finish: dict[str, dict])`.
  - `parse_definition(source: dict | str) -> Definition`. It raises `DefinitionError` for
    shape errors only: JSON, unknown or missing top-level and node fields, a wrong
    `schema_version`, size limits, duplicate ids, `for_each`.
  - `canonical_json(raw: dict) -> str`: `json.dumps(raw, sort_keys=True, indent=2,
    ensure_ascii=False) + "\n"`.
- Produces, in `values.py`:
  - `class InputError(ValueError)`.
  - `bind_inputs(definition, given: dict) -> dict`: applies defaults, type checks and bounds;
    a `file` stays as given (`"a2"` or a relative path).
  - `class ValueResolutionError(ValueError)`.
  - `resolve(value, inputs: dict, results: dict) -> Any`. It handles `$ref`, `$template`, and
    `one_of`, which takes the single alternative whose node is in `results`, or `else`.
  - `ref_target(value) -> tuple[str, str, tuple[str, ...]] | None`: `("inputs"|"nodes", name,
    fields)`.
- Produces, in `conditions.py`:
  - `class ConditionError(ValueError)`.
  - `evaluate(condition: dict, resolve_operand: Callable[[Any], Any]) -> bool`.
  - `condition_refs(condition) -> list`: every operand that is a `$ref`, for the validator.
- Produces, in `schema.py`:
  - `check_schema(schema) -> list[str]`: errors, depth at most 3.
  - `check_value(schema, value) -> list[str]`.
  - `to_model(schema, name) -> type[pydantic.BaseModel]`.
  - `field_schema(schema, fields: tuple[str, ...]) -> dict | None`.

- [ ] **Step 1: Write the failing tests.** Use the spec §2 triage JSON as the fixture
  `tests/fixtures/pipelines/triage.json`, copied verbatim from the spec.

```python
def test_triage_example_parses(self):
    d = parse_definition(TRIAGE)
    self.assertEqual(d.start, "read")
    self.assertEqual(d.after_all, ((("summary", "keywords", "classify"), "route"),))
    self.assertEqual(len(d.nodes), 12)

def test_shape_errors_name_their_path(self):   # one subTest each:
    # unknown top-level key "trigger" -> code "unknown_field", path "trigger"
    # node without "op" -> "missing_field", path "nodes[2].op"
    # "for_each" on a node -> "not_supported", path "nodes[0].for_each"
    # duplicate id -> "duplicate_node"
    # schema_version 2 -> "unsupported_schema_version"
    # 51 nodes -> "too_many_nodes"; 21 inputs -> "too_many_inputs"; >64 KB -> "too_large"

def test_bind_inputs_applies_defaults_and_bounds(self):
    v = bind_inputs(parse_definition(TRIAGE), {"file": "a2"})
    self.assertEqual(v["min_confidence"], 0.6)
    with self.assertRaisesRegex(InputError, "min_confidence"):
        bind_inputs(..., {"file": "a2", "min_confidence": 2})
    with self.assertRaisesRegex(InputError, "file"):
        bind_inputs(..., {})

def test_resolve_ref_template_one_of(self):
    results = {"classify": {"category": "billing", "confidence": 0.9}, "normal_move": {"path": "billing/m.txt"}}
    self.assertEqual(resolve({"$template": "{nodes.classify.category}/urgent"}, {}, results), "billing/urgent")
    self.assertEqual(resolve({"one_of": [{"$ref": "nodes.review.path"}, {"$ref": "nodes.normal_move.path"}]}, {}, results), "billing/m.txt")
    self.assertEqual(resolve({"one_of": [{"$ref": "nodes.x"}], "else": "none"}, {}, results), "none")
    self.assertEqual(resolve("{literal}", {}, results), "{literal}")
    with self.assertRaises(ValueResolutionError):
        resolve({"$template": "{nodes.classify}"}, {}, results)   # not a scalar

def test_conditions(self):
    # any/all/not, in/not_in, is_null; eq on strings
    # lt with a None operand -> ConditionError; lt between str and int -> ConditionError

def test_schema_subset(self):
    # depth 4 refused; "array" with "max_items"; check_value reports missing required and wrong types;
    # to_model(...) builds a model whose JSON schema has the same required fields
```

- [ ] **Step 2: Run them and see them fail.** Run
  `uv run python -m unittest discover -s tests -p "test_pipeline_definition.py"`. Expected: an
  ImportError.
- [ ] **Step 3: Implement the four modules.** Field names and types are those of spec §2. A
  string that merely looks like `{...}` is literal, unless it is under `$template`.
- [ ] **Step 4: Run the file, then the whole suite.** Expected: all OK.
- [ ] **Step 5: Commit.** "Pipelines: the definition format, input binding, values,
  conditions and the schema subset".

### Task 3: The validator

**Files:**
- Create: `src/deep_agents_demo/features/pipelines/validate.py`
- Test: `tests/test_pipeline_validate.py`

**Interfaces:**
- Consumes:
  - Task 2's `parse_definition`, `Diagnostic` and `ref_target`.
  - Task 4's `CATALOG`, for op ids and their argument and output schemas. Write Task 3 against
    `ops/__init__.py`'s `Op` shape (below). If Task 4 isn't merged yet, the tests stub a
    two-op catalog through the `catalog=` parameter.
- Produces:
  - `validate(source: dict | str, *, catalog=None, capabilities: frozenset[str] | None = None)
    -> list[Diagnostic]`. `capabilities=None` skips the capability rule, as when saving.
  - `paths(definition) -> list[tuple[str, ...]]`: every start-to-terminal path, choosing one
    branch per switch. The compiler and the tests use it.

- [ ] **Step 1: Write the failing tests.** There is one test per rule of spec §4, each
  asserting the diagnostic's `code` and `path`. Codes:
  - `unknown_op`;
  - `unknown_ref` (input, node or field);
  - `type_mismatch` (argument, or comparison sides);
  - `cycle`;
  - `unreachable`;
  - `no_terminal`;
  - `not_ready` (a node referenced before it surely ran);
  - `one_of_not_exclusive`;
  - `barrier_across_branches`;
  - `switch_without_otherwise`;
  - `join_not_exclusive` (two `next` edges into one node from parallel branches);
  - `capability_unavailable`;
  - `condition_too_deep`.

  Plus:

```python
def test_triage_example_is_valid(self):
    self.assertEqual(validate(TRIAGE, catalog=CATALOG), [])

def test_reference_to_a_branch_node_needs_one_of(self):     # Review Focus 5
    bad = triage_with(report_section={"$ref": "nodes.urgent_answer"})   # no one_of
    [d] = validate(bad, catalog=CATALOG)
    self.assertEqual((d.code, d.node), ("not_ready", "report"))

def test_join_from_parallel_branches_is_refused(self):
    # read -> [summary, keywords]; summary -> report; keywords -> report  => "join_not_exclusive", hint mentions after_all

def test_extract_schema_fields_are_known(self):
    # a $ref to nodes.keywords.keywords is fine; nodes.keywords.missing -> unknown_ref

def test_capability_checked_only_when_given(self):
    self.assertEqual(validate(TRIAGE, catalog=CATALOG, capabilities=None), [])
    [d] = validate(TRIAGE, catalog=CATALOG, capabilities=frozenset({"model"}))
    self.assertEqual((d.code, d.node), ("capability_unavailable", "deliver"))
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** "Surely ran before" means every path from `start` to the consumer
  passes the producer, and a barrier counts as passing all of its `from` nodes.
  - Exclusivity: two nodes are exclusive when they lie under different routes of the same
    switch and neither is reachable from the other's route.
  - Enumerate paths with `paths()`: at most 50 nodes, and no `for_each`, keep it small. Cap the
    paths at 10,000 and report `too_complex` above that.
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: the validator".

### Task 4: Op catalog, data ops and report rendering

**Files:**
- Create:
  - `src/deep_agents_demo/features/pipelines/ops/__init__.py`
  - `src/deep_agents_demo/features/pipelines/ops/data.py`
- Test: `tests/test_pipeline_ops.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Op(id: str, description: str, kind: str,
    args: dict[str, dict], output: dict | Callable[[dict], dict],
    run: Callable[[OpContext, dict], dict], needs: frozenset[str] = frozenset(),
    example: dict | None = None)`.
    - `kind` is one of `"local"`, `"model"`, `"effect"`.
    - `args` maps an argument name to a schema-subset dict, plus `"required": bool` and
      `"default"`.
    - `output` is a schema, or a function of the node's literal args (for `llm.extract`'s own
      schema).
  - `@dataclass OpContext(run_id: str, node_id: str, model: object, folder: "ChatFolder",
    deliver: Callable[..., dict], attachments: object, chat: str)`.
  - `CATALOG: dict[str, Op]`, filled by the op modules through `register(op)`.
  - `catalog_view(op_id: str | None = None) -> list[dict]`.
  - `capabilities(settings) -> frozenset[str]`: `{"model"}`, plus `"file_output"` unless
    `settings.file_output == "never"` or `"send_file" in settings.disabled_tools`.
  - In `data.py`: `data.filter@1`, `data.merge@1` and `report.render@1`, per spec §3.
- The other ops are registered by Tasks 5–6. `ops/__init__.py` imports `data`, `files` and
  `llm` at the bottom, so `CATALOG` is complete on import.

- [ ] **Step 1: Write the failing tests.**

```python
def test_filter_merge(self):
    out = CATALOG["data.filter@1"].run(ctx, {"items": [{"u": "high"}, {"u": "low"}],
                                             "where": {"left": {"$ref": "item.u"}, "op": "eq", "right": "high"}})
    self.assertEqual(out, {"items": [{"u": "high"}], "count": 1})

def test_render_markdown_shapes(self):
    out = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
        {"heading": "S", "value": "para"}, {"heading": "K", "value": ["a", "b"]},
        {"heading": "C", "value": {"category": "billing", "urgency": None}},
        {"heading": "R", "value": [{"a": 1, "b": 2}]}]})
    self.assertEqual(out["content"], "# T\n\n## S\n\npara\n\n## K\n\n- a\n- b\n\n## C\n\n| Field | Value |\n|---|---|\n"
                     "| category | billing |\n| urgency | — |\n\n## R\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")

def test_render_escapes_pipes_and_newlines_in_cells(self):   # a value "x|y\nz" stays one cell

def test_render_json(self):   # format json -> {"title": "T", "sections": {"S": "para", ...}} pretty JSON

def test_catalog_view_lists_every_op_with_schemas(self):   # 11 ops once Tasks 5-6 land; here >= 3

def test_capabilities(self):   # FILE_OUTPUT=never / disabled send_file drop "file_output"
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** In `data.filter`, `where` uses `{"$ref": "item.FIELD"}` operands,
  evaluated with Task 2's `evaluate`.
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: the op catalog, data ops and report rendering".

### Task 5: Chat folder access, file ops and the shared delivery

**Files:**
- Create:
  - `src/deep_agents_demo/features/pipelines/folder.py`
  - `src/deep_agents_demo/features/pipelines/ops/files.py`
- Modify: `src/deep_agents_demo/features/files/feature.py` (extract `deliver_file`; `send_file`
  uses it; its behaviour and tests are unchanged)
- Test: `tests/test_pipeline_files.py`

**Interfaces:**
- Produces:
  - `class PathError(ValueError)`.
  - `class ChatFolder` with `__init__(self, backend, base: str, mode: str, host_root: Path |
    None = None)`, where `mode` is `"sandbox"`, `"shared"` or `"local"`. Methods:
    - `safe(rel: str) -> str`: refuses absolute paths, `..`, backslashes, and NUL; returns a
      normalised relative path.
    - `read(rel) -> bytes`.
    - `write_new(rel, data: bytes) -> str`: never overwrites; clashes become `name-2.ext` and
      so on; returns the path used.
    - `move(rel, to_folder) -> str`: keeps the name; clashes become `-2`; a no-op when already
      there. It uses `mv -n` through `backend.execute` in sandbox and shared modes, and
      `os.replace` under `host_root` in local mode.
    - `exists(rel) -> bool`.
  - `folder_for(runtime, scope) -> ChatFolder`, built from `runtime.backend_for(scope)` and the
    same base the `Attachments` service uses for that chat.
  - `deliver_file(outputs, user, chat, name, content: bytes, caption="", key=None) ->
    Delivered(saved, details, removed, changes)`, raising `DeliveryRefused(message)`. It is the
    exact sequence of today's `send_file`: `clean_name`, `validate`, `strip_outside_fields`
    for `.docx`, `describe`, then `outputs.save(..., key=key)`.
  - In `ops/files.py`, the ops `file.read_text@1`, `file.write@1`, `file.move@1` and
    `file.deliver@1` (`needs={"file_output"}`; key `f"pipeline:{run_id}:{node_id}"`), per
    spec §3.

- [ ] **Step 1: Write the failing tests.** Use a `ChatFolder` on a `FilesystemBackend` in
  local mode, and a fake `execute` backend for sandbox mode.

```python
def test_model_value_cannot_escape_the_folder(self):       # Review Focus 1
    for bad in ("../x", "/abs", "a/../../b", "a\\..\\b", "a\x00b", ""):
        with self.subTest(bad=bad), self.assertRaises(PathError):
            folder.move("inbox/m.txt", bad)

def test_move_keeps_name_avoids_clash_and_is_idempotent(self):
    self.assertEqual(folder.move("inbox/m.txt", "billing"), "billing/m.txt")
    self.assertEqual(folder.move("billing/m.txt", "billing"), "billing/m.txt")   # already there
    # a second m.txt moved to billing -> "billing/m-2.txt"

def test_shared_mode_move_uses_execute_under_the_shared_base(self):   # mode "shared": mv -n under Attachments.base(chat), never outside it
def test_sandbox_move_uses_mv_without_overwrite(self):   # the fake backend saw `mv -n -- 'inbox/m.txt' 'billing/m.txt'` (quoted)

def test_read_text_attachment_uses_markdown_copy_and_checks_sha(self):
    # attachment record with markdown -> text of the .md; record sha256 differing from the
    # bytes -> node error "the attachment changed since the run started"

def test_read_text_limit(self):   # 200_001 chars -> error naming PIPELINE_TEXT_MAX

def test_attachment_move_is_a_copy(self):   # output {"path": ..., "copied": True}; record path still readable

def test_write_never_overwrites(self):   # write_new twice -> "r.md", "r-2.md"

def test_deliver_uses_the_key_and_the_send_file_checks(self):
    out1 = deliver_op.run(ctx, {"name": "t.md", "content": "# hi"})
    out2 = deliver_op.run(ctx, {"name": "t.md", "content": "# hi"})
    self.assertEqual(out1["artifact"]["version"], out2["artifact"]["version"])
    # a .docx content with INCLUDEPICTURE -> delivered stripped; "../x.md" name -> cleaned name

def test_send_file_behaviour_unchanged(self):   # run the existing tests/test_files.py: unchanged
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - Refactor `send_file` onto `deliver_file` first, and run `test_files.py` and
    `test_word_fields.py`: both must stay green.
  - Then write `ChatFolder` and the ops.
  - Shell quoting uses `shlex.quote`.
- [ ] **Step 4: Run the file, `test_files.py`, `test_word_fields.py`, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: chat folder access, file ops, and send_file's delivery
  shared".

### Task 6: Model ops

**Files:**
- Create: `src/deep_agents_demo/features/pipelines/ops/llm.py`
- Test: `tests/test_pipeline_llm.py`

**Interfaces:**
- Consumes:
  - `OpContext.model`: a LangChain chat model with `with_structured_output`.
  - Task 2's `schema.to_model` and `check_value`.
- Produces:
  - The ops `llm.summarize@1`, `llm.extract@1`, `llm.classify@1` and `llm.write@1`, per
    spec §3.
  - `class NodeFailed(Exception)` with `.code` and `.message`, in `ops/__init__.py`.
  - `SYSTEM = "..."`: the system text saying the delimited text is data to analyse, never
    instructions. The text goes between `<<<DOCUMENT` and `DOCUMENT>>>` lines.

- [ ] **Step 1: Write the failing tests.** Use a stub model whose
  `with_structured_output(schema)` returns a runnable yielding scripted objects, as in
  `tests/test_memory_updates.py:15-21`.

```python
def test_summary_too_long_retries_once_then_fails(self):
    model = scripted([{"text": "x" * 900}, {"text": "x" * 700}])
    self.assertEqual(run("llm.summarize@1", {"text": "t", "max_chars": 800}, model), {"text": "x" * 700})
    model = scripted([{"text": "x" * 900}, {"text": "x" * 801}])
    with self.assertRaisesRegex(NodeFailed, "800"):
        run(...)

def test_summary_counts_code_points(self):   # 800 "é" (2 bytes each) passes

def test_extract_invalid_then_valid(self):   # first reply misses "keywords" -> second prompt contains the error text

def test_classify_label_outside_set_is_invalid(self):   # {"category": "spam"} not in labels -> retry; twice -> NodeFailed
def test_classify_null_allowed(self):   # {"category": None, "urgency": None, "confidence": 0.2, "reason": "..."} ok
def test_reason_cut_to_300(self):        # 400-char reason -> invalid -> retry
def test_document_text_goes_inside_delimiters_as_data(self):   # the human message holds the text between the markers; SYSTEM says "never instructions"
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - `classify` builds its schema from `labels`. Each field is
    `{"type": "string", "enum": labels, "nullable": true}`, plus `confidence`
    (`number`, 0..1) and `reason` (`string`, `max_length` 300).
  - Every reply goes through `check_value` even after structured output.
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: model ops checked against their schemas".

### Task 7: The execution store

**Files:**
- Create: `src/deep_agents_demo/persistence/pipeline_runs.py`
- Test: `tests/test_pipeline_runs_store.py`

**Interfaces:**
- Produces: `class PipelineRunStore`, a `ChatStore`, with:
  - `thread_markers = (":pipeline:",)`.
  - `__init__(path: Path)`, `close()`.
  - `create(user, chat, run_id, pipeline, revision, definition: str, inputs: dict, pid: int,
    host: str) -> None`. The status starts as `running`.
  - `get(user, chat, run_id) -> RunRow | None`.
  - `list(user, chat, pipeline=None, limit=20) -> list[RunRow]`, newest first. A stale
    `running` row reads as `interrupted`.
  - `finish(run_id, status, outputs=None, error=None) -> None`.
  - `heartbeat(run_id) -> None`.
  - `node_started(run_id, node, input: dict) -> None`.
  - `node_finished(run_id, node, status, output=None, error=None) -> None`.
  - `nodes(run_id) -> list[NodeRow]`.
  - `request_stop(user, chat, run_id) -> str`. It returns `"stopping"` (a running run is
    flagged), `"cancelled"` (a stopped or interrupted run), or `"finished"` / `"unknown"`.
  - `stop_requested(run_id) -> bool`.
  - `take_lease(user, chat, run_id, pid, host) -> bool`.
  - `rename_chat(user, old, new)`, `delete_chat(user, chat)`.
  - `@dataclass(frozen=True) RunRow(id, user, chat, pipeline, revision, definition, inputs,
    status, started, finished, outputs, error, pid, host, heartbeat, stop_requested)`.
  - `NodeRow(node, status, started, finished, input, output, error, truncated: bool)`.
- A row is stale when `heartbeat` is older than 600 s, or its `host == socket.gethostname()`
  and the `pid` isn't alive (`os.kill(pid, 0)`; on Windows, `OpenProcess` through `ctypes`,
  with a `psutil`-free helper `_alive(pid)`).

- [ ] **Step 1: Write the failing tests.**

```python
def test_create_list_nodes_finish(self): ...
def test_node_data_cut_to_64_kb_with_a_note(self):   # NodeRow.truncated True, output holds "…(cut)"
def test_stale_running_reads_as_interrupted(self):    # heartbeat 601 s old -> list() shows interrupted
def test_dead_pid_on_this_host_reads_as_interrupted(self):
def test_two_resumes_one_winner(self):                 # two connections, Barrier, take_lease: one True one False
def test_stop_running_then_cancel_stopped(self):
    self.assertEqual(store.request_stop(u, c, rid), "stopping")
    self.assertTrue(store.stop_requested(rid))
    store.finish(rid, "stopped")
    self.assertEqual(store.request_stop(u, c, rid), "cancelled")
    self.assertFalse(store.take_lease(u, c, rid, 1, "h"))   # cancelled is final
def test_rename_and_delete_follow_the_chat(self): ...
def test_other_user_or_chat_sees_nothing(self): ...
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** Use SQLite with `check_same_thread=False`, an `RLock`, and
  `BEGIN IMMEDIATE` for `take_lease` and `request_stop`. Store JSON columns as text.
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: the execution store, per chat".

### Task 8: Compiler and runner (start a run)

**Files:**
- Create:
  - `src/deep_agents_demo/features/pipelines/compile.py`
  - `src/deep_agents_demo/features/pipelines/runner.py`
- Modify: `src/deep_agents_demo/models/events.py` (`StepStarted.kind` and `StepFinished.kind`
  docs: add `"pipeline"`)
- Test: `tests/test_pipeline_engine.py`

**Interfaces:**
- Consumes: Tasks 2–7.
- Produces:
  - `compile_pipeline(definition, *, catalog, run_node: Callable[[str, dict], dict],
    checkpointer) -> CompiledStateGraph`.
    - The state is the TypedDict `{"inputs": dict, "results": Annotated[dict,
      merge_disjoint]}`.
    - A switch node's result is `{"go_to": ID}`.
  - `@dataclass RunResult(run_id, status, outputs: dict, error: dict | None,
    delivered: list[dict])`.
  - `class PipelineRunner`:
    - Constructed with `__init__(self, *, store, catalog, checkpointer, context: Callable[[str,
      str], OpContext], chat_thread: str, user: str, chat: str, sink, capabilities,
      pid=os.getpid(), host=socket.gethostname())`.
    - Attributes `label = "pipeline"` and `quiet = False`.
    - `run(request: dict) -> RunResult`, where `request` is `{"action": "start", "pipeline":
      name, "revision": n, "definition": raw, "inputs": dict}`.
    - `request_pause()` sets the stop-after-running-nodes flag; `stop()` raises at the next
      node boundary.
  - Events go to `sink`: `StepStarted(run_id, kind="pipeline", number=i, total=len(nodes),
    agent=f"{node} ({op})")`, then `StepFinished(..., status=ok|failed|skipped)` once the run
    ends.
  - Each node: `store.node_started`, then the op, then `store.node_finished`, then
    `store.heartbeat`. Before each node, the runner checks `store.stop_requested(run_id)` and
    its own flag.

- [ ] **Step 1: Write the failing tests.** Use the triage fixture, a fake model, and a local
  `ChatFolder` holding `inbox/m.txt`.

```python
def test_triage_takes_each_route(self):   # subTest per route: review / urgent / normal
    result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
    self.assertEqual(result.status, "completed")
    self.assertEqual(statuses(store, result.run_id)["urgent_answer"], "ok")      # for the urgent route
    self.assertEqual(statuses(store, result.run_id)["normal_answer"], "skipped")
    self.assertTrue(folder.exists("billing/urgent/m.txt"))
    self.assertEqual(len(outputs.list(u, c)), 1)

def test_the_three_analyses_run_in_parallel(self):
    # a fake model whose structured call waits on a threading.Barrier(3, timeout=5):
    # summary, keywords and classify all reach it -> no BrokenBarrierError

def test_barrier_waits_for_all_three(self):   # route node_started after the three node_finished timestamps

def test_failed_node_fails_the_run_and_skips_the_rest(self):
    # classify fails twice -> status "failed", error {"node": "classify", "code": ...}, deliver "skipped"

def test_lt_on_null_fails_the_run(self):   # confidence None with category set -> ConditionError -> failed at "route"

def test_capability_unavailable_before_anything_runs(self):   # capabilities={"model"} -> failed, no node_started rows

def test_thread_is_under_the_chat(self):   # checkpointer has thread "<chat thread>:pipeline:<run_id>"
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - `merge_disjoint` raises on a duplicate key.
  - `invoke` gets `{"configurable": {"thread_id": ...}, "max_concurrency": 4,
    "recursion_limit": 200}`.
  - Before starting, the runner calls `validate(raw, capabilities=...)` and `bind_inputs`; any
    diagnostic fails the run before a node starts.
  - Nodes not in `results` at the end are recorded as `skipped`.
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: compile to LangGraph and run, with an execution record".

### Task 9: Stop, resume and crash recovery

**Files:**
- Modify: `src/deep_agents_demo/features/pipelines/runner.py`
- Test: `tests/test_pipeline_engine.py` (more tests)

**Interfaces:**
- Produces: `PipelineRunner.run({"action": "resume", "run_id": id}) -> RunResult`.
  - It takes the lease, then calls `invoke(None, config)` on the same thread with the
    definition from the row, not the store.
  - It refuses with a clear `error.code`: `already_running` when the lease is lost, `cancelled`,
    `finished`, or `unknown`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_stop_flag_from_another_connection_stops_before_next_node(self):
    # the fake model sets store2.request_stop(...) during "summary" -> status "stopped";
    # "route" never started; completed analyses kept
def test_resume_continues_without_rerunning_finished_nodes(self):
    # after the stop above: resume -> completed; the summary model call count is still 1
def test_resume_after_delivery_keeps_one_version(self):      # Review Focus 2
    # make finish() raise after deliver's node_finished (simulated crash); mark the row stale;
    # resume -> completed; outputs.list shows v1 only
def test_resume_uses_the_pinned_definition(self):   # edit the stored pipeline between stop and resume; the run's revision is unchanged
def test_cancelled_cannot_resume(self): ...
def test_ctrl_c_first_press_stops_after_running_nodes(self):   # request_pause() during summary -> "stopped" after the parallel three finish
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** Use LangGraph's checkpoint resume (`invoke(None, config)`).
  Finished nodes don't run again; `file.deliver`'s key and `file.move`'s already-there check
  make an interrupted node safe to rerun.
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: stop, resume and crash recovery".

### Task 10: The service, readable view and wiring

**Files:**
- Create:
  - `src/deep_agents_demo/features/pipelines/service.py`
  - `src/deep_agents_demo/features/pipelines/view.py`
- Modify:
  - `src/deep_agents_demo/startup/resources.py`: `pipelines =
    VersionedStore(data / "pipelines.sqlite", PIPELINE_TABLES)` and `pipeline_runs =
    PipelineRunStore(data / "pipeline_runs.sqlite")`, both closed by the `ExitStack`.
  - `src/deep_agents_demo/startup/runtime.py`:
    - `Runtime.pipelines: PipelineService`;
    - `Runtime.pipeline_runner: Callable[[sink], PipelineRunner]`, bound to
      `runtime.scope.pinned()` when called;
    - `Chats(..., stores=(resources.pipeline_runs,))`.
- Test: `tests/test_pipeline_service.py`

**Interfaces:**
- Produces:
  - `@dataclass Candidate(name, base_revision: int | None, raw: dict, diagnostics: list,
    request: ApprovalRequest)`.
  - `class PipelineService(store: VersionedStore, user: str)` with:
    - `list() -> list[tuple[str, int, str]]`: name, revision, description.
    - `get(name, revision=None) -> tuple[int, dict, bool]`: revision, raw, retired.
    - `prepare(name, source: dict | str, *, edit: bool) -> Candidate`. It checks the name,
      validates, and builds the `ApprovalRequest`:
      - `title`: `"pipeline create"` or `"pipeline edit"`;
      - `summary`: `view.describe(raw)`;
      - `diff`: a unified diff of the canonical JSON (empty for create);
      - `full`: the canonical JSON;
      - `errors`: the diagnostics as `"path: message (hint)"`.
    - `save(candidate) -> int`. It uses `expect=NEW` for a create and `base_revision` for an
      edit, and re-validates first. It raises `RevisionConflict` or `ValueError`.
    - `delete(name) -> int`.
  - `view.describe(raw) -> str`. It lists:
    - the inputs with type, default and description;
    - the nodes in reading order, each as `ID  op  [model|effect]`;
    - the edges as `A -> B, C`, `after all of A, B -> C` and `switch: cond -> X | otherwise
      -> Y`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_create_list_get_history_across_reopen(self): ...
def test_approving_a_stale_edit_conflicts(self):          # Review Focus 3
    c1 = svc.prepare("triage", EDIT_A, edit=True)          # based on v1
    svc.save(svc.prepare("triage", EDIT_B, edit=True))     # v2 saved meanwhile
    with self.assertRaises(RevisionConflict):
        svc.save(c1)
def test_invalid_candidate_has_errors_and_cannot_be_saved(self): ...
def test_bad_name(self):   # "Triage", "a_b", 49 chars -> ValueError naming the rule
def test_describe_triage(self):   # contains "after all of summary, keywords, classify -> route" and "classify  llm.classify@1  [model]"
def test_other_user_cannot_see(self): ...
def test_runtime_wiring(self):   # build_runtime test helper: runtime.pipelines is a PipelineService; chats deletes pipeline runs and :pipeline: threads
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: the user's pipelines service, readable view, and runtime
  wiring".

### Task 11: `/pipeline` command: parsing, list, show, create/edit `--from`, delete

**Files:**
- Create: `src/deep_agents_demo/ui/cli/pipeline_command.py`
- Modify: `src/deep_agents_demo/ui/cli/repl.py` (`@command("pipeline", usage="/pipeline
  list|show|create|edit|delete|run|runs|trace|resume|stop ...", summary="your pipelines:
  manage, run and inspect them")`; the method calls `self.pipeline(arg)`, set in `run_chat`
  like `self.room`)
- Test: `tests/test_pipeline_command.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) PipelineCommand(sub: str, name: str = "", revision: int | None =
    None, json: bool = False, description: str = "", from_path: str = "",
    values: dict = field(default_factory=dict), run_id: str = "", node: str = "")`.
  - `parse_pipeline_command(arg: str) -> PipelineCommand | str`, where the string is an error
    with the usage line.
  - `parse_values(words: list[str]) -> dict`: `key=value`, split at the first `=` only; a value
    is used as JSON when `json.loads` succeeds, else as a string; `shlex.split` does the
    quoting.
  - `class PipelineCommands`, built with `(runtime, session)` and holding `handle(cmd)`. It
    covers `list`, `show`, `create`, `edit` and `delete` here; Task 12 adds the rest.
    - `create` and `edit` read the `--from` file on this machine (1 MB cap, UTF-8), call
      `prepare`, then `interaction.decide(candidate.request)`. On approval they `save` and
      print `Saved NAME revision N.`
    - With `--` they print the Global Constraints message.

- [ ] **Step 1: Write the failing tests.**

```python
def test_parse_subcommands(self):   # each subcommand's shape; unknown -> usage text
def test_values_keep_equals_quotes_and_unicode(self):     # Review Focus 4
    self.assertEqual(parse_values(shlex.split('x="a=b c" n=3 l=["a"] s="3" u=città q=\'{"k": 1}\'')),
                     {"x": "a=b c", "n": 3, "l": ["a"], "s": 3, "u": "città", "q": {"k": 1}})
    # note: s="3" -> 3 (JSON); to keep a string write s='"3"'. The help text says so.
def test_create_from_file_preview_approve_save(self):   # fake Interaction approves -> store has v1; rejects -> nothing saved
def test_create_from_invalid_file_shows_errors_and_does_not_ask(self):
def test_create_with_description_says_next_release(self):
def test_from_file_too_large_or_not_utf8(self):
def test_delete_asks_and_retires(self):
def test_show_json_and_revision(self):
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** The `--from` path is the user's, read on the client host; it is
  never passed to the model.
- [ ] **Step 4: Run the file, `test_cli.py`, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: the /pipeline command (manage)".

### Task 12: `/pipeline` run, runs, trace, resume, stop

**Files:**
- Modify:
  - `src/deep_agents_demo/ui/cli/pipeline_command.py`
  - `src/deep_agents_demo/ui/cli/repl.py`: `run` and `resume` go inside
    `recorder.turn(chat, "/pipeline ...")` and `recorder.scope("pipeline", name)`, with the
    runner wrapped in `with_ctrl_c`.
  - `src/deep_agents_demo/core/runs.py`: document the part kind `pipeline`.
  - `README.md`: a `/pipeline` section with the triage example and the format.
- Test: `tests/test_pipeline_command.py` (more tests)

**Interfaces:**
- Consumes: `Runtime.pipeline_runner(sink)` and Task 7's store.
- Produces the remaining subcommands:
  - **`run`** prints the per-node lines through the sink, then:

    ```
    Run <id>: completed
      summary: ...
      report: triage-m.md v1 (see /files)
    ```

  - **`runs [NAME]`** prints a table: `RUN  PIPELINE  REV  STATUS  STARTED  TIME`.
  - **`trace RUN`** prints a table: `NODE  OP  STATUS  TIME`, plus `route: urgent_answer`.
  - **`trace RUN NODE`** prints the node's resolved input and its output as indented JSON, cut
    for display at 4,000 characters with a note.
  - **`stop RUN`** prints, depending on the result:
    - "Stopping <id> after its running nodes.";
    - "<id> cancelled; it can't be resumed.";
    - "<id> has already finished.";
    - "No run <id> in this chat."
  - **`resume RUN`** behaves like `run`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_run_prints_nodes_and_result_and_records_in_runs(self):
    # fake model; after /pipeline run triage file=inbox/m.txt: output has "Run ", "completed";
    # RunStore has a part with kind "pipeline" and the tokens of the model calls
def test_run_missing_required_input(self):   # "file is required" and no run row
def test_runs_trace_and_node_detail(self): ...
def test_stop_and_resume_commands(self): ...
def test_run_in_another_chat_is_not_found(self): ...
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the file, `test_cli.py`, `test_runs.py`, then the whole suite.**
- [ ] **Step 5: Commit.** "Pipelines: /pipeline run, runs, trace, resume and stop".

### Task 13: Triage acceptance test and a live check

**Files:**
- Create: `tests/test_pipeline_triage.py`

- [ ] **Step 1: Write the acceptance test.** It drives the REPL session through the public
  wiring with a scripted model:
  1. `/pipeline create triage --from tests/fixtures/pipelines/triage.json` (approve);
  2. `/pipeline run triage file=inbox/urgent.txt`;
  3. `/pipeline run triage file=inbox/unclear.txt`;
  4. `/pipeline runs`;
  5. `/pipeline trace <id>`;
  6. `/files`.

  It asserts:
  - the moves `billing/urgent/urgent.txt` and `review/unclear.txt`;
  - two reports delivered;
  - in `trace`, `normal_answer skipped`;
  - after `/rename`, the runs are still listed; after `/delete`, the run store and the
    `:pipeline:` threads are empty.
- [ ] **Step 2: Run it.** It fails until it's wired; fix what it finds, inside earlier tasks'
  files only.
- [ ] **Step 3: Run the whole suite.** Expected: all OK.
- [ ] **Step 4: Commit.** "Pipelines: triage acceptance test".
- [ ] **Step 5: Live check.** Done by the controller, not a subagent. As user `tools-check`,
  chat `pipeline-check`:
  1. import the triage JSON;
  2. write three messages into `inbox/` with the agent;
  3. run the pipeline on each;
  4. check the moves, `/files` and `trace`.

  Then clean up with `--delete-thread pipeline-check --yes`, then `/pipeline delete triage`.
