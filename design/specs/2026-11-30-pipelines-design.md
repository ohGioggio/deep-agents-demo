# Pipelines (`/pipeline`) — design

First round of `design/backlog/langgraph-pipeline-spec.md`, as re-checked in
`design/backlog/recheck-2026-11-30.md` and reshaped with the user on 2026-11-30. The shared
prerequisites it needs shipped in v0.7.0.

## Why

The user wants professional, repeatable workflows in the style of n8n:
- a graph of typed nodes, passing structured data;
- branches decided by code, not by the model;
- a record of every execution, which can be inspected node by node.

These are not agent plans: a plan's route depends on the model, a pipeline's route depends on
the graph. The user drives them with a command, not by asking the chat agent.

The reference example is the user's own **inbox triage**:
1. Read a file.
2. Summarise it, extract keywords, and classify the message by category and urgency.
3. Depending on the classification, move the file to a folder and draft an answer.
4. Write a report.

## Goals

- **A `/pipeline` command:** create, show, edit, delete, list, run, and inspect executions of
  the user's pipelines.
- **Writing a pipeline:**
  - The **designer agent** writes the JSON from a description.
  - **Or** the user imports a JSON file.
  - Either way the app validates it, shows a readable view plus the JSON (a diff for an edit),
    and saves only on the user's approval.
- **Running:** each run compiles the pinned revision into a **LangGraph `StateGraph`**.
  Independent nodes run in parallel, and a barrier waits for all of its inputs. A `switch`
  picks exactly one branch with typed comparisons.
- **Data between nodes is structured:** every node has a declared output shape, and model
  output is checked against it before it enters the run's state.
- **Every run leaves an execution record:** each node's status, timing, input, output and
  error, plus the route taken. `/pipeline trace` shows it.
- **Files stay inside the chat:** a pipeline reads, writes and moves files only in the current
  chat's folder, and delivers through the same checks as `send_file`.

## Non-goals (this round)

- **Triggers:** schedule, webhook, folder watch. Runs start only from `/pipeline run`. The
  design leaves room for a background runner (see "Later").
- **No HTTP or web nodes:** the app has no web access today. They are added once it does.
- **No "for each" over a list:** a node runs once per run. The field name `for_each` is
  reserved and refused by validation, so that adding it later doesn't change existing
  definitions.
- **No code nodes:** no user Python, not even in the jail.
- **No loops, sub-pipelines, or pipelines calling pipelines.**
- **No `pipeline` tool for the chat agent:** the agent neither runs nor edits pipelines.
- **No visual editor, no MCP adapter.**

## Anti-goals (a failure even if it works)

- **The model picks a branch, a file path or a node to run.** Routes are code over typed
  fields. Paths come from the definition and from typed values, and are checked to stay
  inside the chat folder.
- **Text from a document is treated as an instruction.** Document text goes to model nodes as
  data only. Their output is schema-checked data, never control.
- **A run silently overwrites a file,** or a retried run delivers twice.
- **A pipeline reaches another chat's or another user's files, runs or definitions.**

## Approaches

The engine, decided with the user:

- **A. Compile to a LangGraph graph (chosen).**
  - Nodes become graph nodes, `next` becomes `add_edge`, a barrier becomes
    `add_edge([preds], dest)`, and `switch` becomes `add_conditional_edges`.
  - Gains: parallel execution, a checkpoint after every step on a `:pipeline:` thread
    (resume after a crash or Ctrl+C), and the same engine the agent runs on.
  - Cost: a translation layer, and LangGraph's state rules (parallel writes must be merged).
- **B. A small scheduler of our own.**
  - Simpler to read.
  - But it rebuilds checkpoints, resume and joins, and diverges from the spec.
- **C. An agent that "follows" the JSON.** Rejected: the route would depend on the model.

## How it works

### 1. The command

All subcommands act for the current user. `run`, `runs`, `trace` and `resume` act in the
current chat.

```
/pipeline list                               NAME  REVISION  DESCRIPTION
/pipeline show NAME [--revision N] [--json]  inputs, nodes and edges in reading order (or the JSON)
/pipeline create NAME -- DESCRIPTION         the designer writes it; preview; approve to save
/pipeline create NAME --from PATH            import a JSON file from this machine; preview; approve
/pipeline edit NAME -- WHAT TO CHANGE        new revision via the designer; diff; approve
/pipeline edit NAME --from PATH              new revision from a file; diff; approve
/pipeline delete NAME                        retire it ([y/N]); history kept; the name stays taken
/pipeline run NAME [key=value ...]           run the current revision in this chat
/pipeline runs [NAME]                        this chat's executions, newest first
/pipeline trace RUN [NODE]                   one execution: every node's status and timing, the
                                             route taken; with NODE, that node's input and output
/pipeline resume RUN                         continue an interrupted or stopped execution
/pipeline stop RUN                           stop an execution: a running one stops after its
                                             current nodes; a stopped or interrupted one becomes
                                             cancelled and can no longer be resumed
```

- **How `stop` reaches a run:**
  - A run started in this window is stopped with Ctrl+C, because the REPL waits for it.
  - `/pipeline stop RUN` is for a run in another window (and, later, for background runs). It
    sets a `stop_requested` flag on the run's row. The running process checks the flag
    before starting each node, finishes the nodes already running, and ends as `stopped`.
  - On a `stopped` or `interrupted` run, `stop` marks it `cancelled` instead. That is final:
    `resume` refuses it.
  - Its checkpoint thread is kept until the chat is deleted, so `trace` still works.

- **Parsing:** `/pipeline` gets one raw string, like every command.
  - The first word is the subcommand.
  - `--` separates a description, and `--from`/`--revision`/`--json` are flags.
  - `key=value` pairs are input values. A value that parses as JSON (`3`, `true`,
    `["a","b"]`, `{"k":1}`) is used as such; anything else is a string. Quotes keep spaces:
    `x="two words"`.
  - A `file` input takes `a2` (an attachment id in this chat, see `/attachments`), or a path
    relative to the chat folder (`inbox/mail.txt`).
- **Names:** a pipeline name is `[a-z0-9][a-z0-9-]{0,47}`.
- **Imports:** `--from PATH` is read by the app on this machine, as `/attach` is. The model
  never picks a host path. The file must be UTF-8 JSON of at most 1 MB.
- **Printing:** `/pipeline run` prints each node as it starts and finishes, with its status and
  time. At the end it prints the run id, the status, the final outputs, and the delivered file
  (it is also in `/files`).
- **Where it runs:** it is a REPL command, so it is not available in `--prompt` mode.
- **`/runs` and progress:**
  - `run`, `resume`, `create` and `edit` are wrapped like `/room`: `recorder.turn(chat,
    "/pipeline ...")` and `recorder.scope("pipeline", NAME)`. Their model calls and tokens
    then show in `/runs` under a new part kind, `pipeline`.
  - Each node is a step: the existing `StepStarted`/`StepFinished` events, labelled
    `NODE (op)`. Both the Rich and the plain renderer show them as they show plan steps.
  - A new event type is added only if those can't carry what's needed (the plan decides).

### 2. The definition (`schema_version: 1`)

The spec's format, with these changes:
- `any`/`all` conditions;
- a `$template` value;
- the `null` comparisons;
- no `for_each`.

```json
{
  "schema_version": 1,
  "description": "Triage a message: summary, keywords, category and urgency, file it, draft an answer, report.",
  "inputs": {
    "file": {"type": "file", "required": true},
    "categories": {"type": "list", "items": "string", "default": ["billing", "technical", "sales", "other"]},
    "min_confidence": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.6}
  },
  "nodes": [
    {"id": "read", "op": "file.read_text@1", "args": {"file": {"$ref": "inputs.file"}}},
    {"id": "summary", "op": "llm.summarize@1", "args": {"text": {"$ref": "nodes.read.text"}, "max_chars": 600}},
    {"id": "keywords", "op": "llm.extract@1", "args": {
      "text": {"$ref": "nodes.read.text"},
      "instructions": "The 10 most important keywords.",
      "schema": {"type": "object", "properties": {"keywords": {"type": "array", "items": {"type": "string"}, "max_items": 10}},
                 "required": ["keywords"]}}},
    {"id": "classify", "op": "llm.classify@1", "args": {
      "text": {"$ref": "nodes.read.text"},
      "labels": {"category": {"$ref": "inputs.categories"}, "urgency": ["high", "normal", "low"]},
      "instructions": "Classify the customer message."}},
    {"id": "route", "op": "switch", "routes": [
      {"when": {"any": [{"left": {"$ref": "nodes.classify.category"}, "op": "is_null"},
                        {"left": {"$ref": "nodes.classify.confidence"}, "op": "lt", "right": {"$ref": "inputs.min_confidence"}}]},
       "go_to": "review"},
      {"when": {"left": {"$ref": "nodes.classify.urgency"}, "op": "eq", "right": "high"}, "go_to": "urgent_answer"},
      {"otherwise": "normal_answer"}]},
    {"id": "review", "op": "file.move@1", "args": {"file": {"$ref": "inputs.file"}, "to_folder": "review"}},
    {"id": "urgent_answer", "op": "llm.write@1", "args": {
      "instructions": "Draft a prioritised reply to this message.", "context": {"message": {"$ref": "nodes.read.text"}},
      "schema": {"type": "object", "properties": {"subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["subject", "body"]}}},
    {"id": "urgent_move", "op": "file.move@1", "args": {
      "file": {"$ref": "inputs.file"}, "to_folder": {"$template": "{nodes.classify.category}/urgent"}}},
    {"id": "normal_answer", "op": "llm.write@1", "args": {
      "instructions": "Draft a reply to this message.", "context": {"message": {"$ref": "nodes.read.text"}},
      "schema": {"type": "object", "properties": {"subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["subject", "body"]}}},
    {"id": "normal_move", "op": "file.move@1", "args": {
      "file": {"$ref": "inputs.file"}, "to_folder": {"$ref": "nodes.classify.category"}}},
    {"id": "report", "op": "report.render@1", "args": {
      "format": "markdown", "title": {"$template": "Triage: {nodes.read.name}"},
      "sections": [
        {"heading": "Summary", "value": {"$ref": "nodes.summary.text"}},
        {"heading": "Keywords", "value": {"$ref": "nodes.keywords.keywords"}},
        {"heading": "Classification", "value": {"$ref": "nodes.classify"}},
        {"heading": "Filed in", "value": {"one_of": [{"$ref": "nodes.review.path"}, {"$ref": "nodes.urgent_move.path"},
                                                     {"$ref": "nodes.normal_move.path"}]}},
        {"heading": "Draft answer", "value": {"one_of": [{"$ref": "nodes.urgent_answer"}, {"$ref": "nodes.normal_answer"}],
                                              "else": "Needs manual review."}}]}},
    {"id": "deliver", "op": "file.deliver@1", "args": {
      "name": {"$template": "triage-{nodes.read.stem}.md"}, "content": {"$ref": "nodes.report.content"}}}
  ],
  "control": {
    "start": "read",
    "next": {"read": ["summary", "keywords", "classify"],
             "urgent_answer": ["urgent_move"], "normal_answer": ["normal_move"],
             "review": ["report"], "urgent_move": ["report"], "normal_move": ["report"],
             "report": ["deliver"]},
    "after_all": [{"from": ["summary", "keywords", "classify"], "to": "route"}]
  },
  "outputs": {"summary": {"$ref": "nodes.summary.text"}, "classification": {"$ref": "nodes.classify"}},
  "finish": {"deliver": {"status": "completed", "outputs": {"report": {"$ref": "nodes.deliver.artifact"}}}}
}
```

The pipeline's name is not in the JSON: it is the store's key.

**Inputs.** Each input has a `type`:
- `string` (`min_length`, `max_length`);
- `integer` and `number` (`minimum`, `maximum`);
- `boolean`;
- `enum` (`values`);
- `list` (`items`: a scalar type; `max_items`);
- `file`.

It also has `required: true` or a `default`, and an optional `description` (shown by `show` and
`run` help). A value that isn't given and has no default fails the run before anything runs.

**Values in `args`:**
- **A literal:** a string, number, boolean, null, list or object. It stays literal.
- **`{"$ref": "inputs.NAME"}`, or `{"$ref": "nodes.ID"}` / `"nodes.ID.FIELD[.FIELD...]"`:** the
  typed value.
- **`{"$template": "text {nodes.ID.FIELD} text"}`:** a string with references interpolated.
  Only scalars can be interpolated. `{{` and `}}` give literal braces.
- **`{"one_of": [ref, ...], "else": literal?}`:** the value of the one alternative that ran. It
  may be used only where validation proves at most one of them can run, as in exclusive switch
  branches. With none run, it takes `else`, or it fails if there is none.

**Control:**
- `start`: the first node.
- `next`: ordinary edges; several targets can run in parallel.
- `after_all`: a barrier.
- A node with `op: "switch"` has `routes`. They are tried in order, the first match wins, and
  the last must be `{"otherwise": ID}`.
- **Conditions:** `{left, op, right}` with `eq`, `ne`, `lt`, `lte`, `gt`, `gte`, `in` and
  `not_in` (right is a list), and `is_null` / `not_null` (no right). They combine with
  `{"any": [...]}`, `{"all": [...]}` and `{"not": cond}`, up to 4 levels.
- **Typing:** comparisons are typed, so number against number and string against string.
  Comparing a null with `lt` is a run error, not `false`; that's why `is_null` is tested first
  in the example.

**`outputs` and `finish`:**
- `outputs` are produced on every successful end.
- `finish` maps each terminal node to a `status` (`completed` or `needs_input`) and extra
  outputs.
- A terminal not listed is `completed` with no extra outputs.

### 3. The operations

Each op is registered in code with:
- an id (`name@version`);
- a description;
- an argument schema;
- an output schema;
- its kind: `local`, `model`, or `effect` (it changes files);
- what it needs, e.g. `file.deliver` needs file output enabled.

The catalog is what the designer reads. This round's set:

| Op | Arguments | Output |
|---|---|---|
| **`file.read_text@1`** | `file` | `{name, stem, path, kind, text, chars}` |
| **`llm.summarize@1`** | `text`, `max_chars` (default 800), `instructions?` | `{text}` |
| **`llm.extract@1`** | `text`, `schema`, `instructions` | the object the schema describes |
| **`llm.classify@1`** | `text`, `labels: {field: [values]}`, `instructions?` | `{<field>: value or null, ..., confidence, reason}` |
| **`llm.write@1`** | `instructions`, `context: {name: value}`, `schema?`, `max_chars?` | `{text}`, or the schema's object |
| **`data.filter@1`** | `items: list`, `where`: a condition | `{items, count}` |
| **`data.merge@1`** | `values: {name: value}` | the object `{name: value}` |
| **`file.write@1`** | `path`, `content` | `{path, bytes}` |
| **`file.move@1`** | `file`, `to_folder` | `{path}` |
| **`report.render@1`** | `format`, `title`, `sections: [{heading, value}]` | `{content, format}` |
| **`file.deliver@1`** | `name`, `content`, `caption?` | `{artifact: {name, version, bytes, kind}}` |

How each op behaves:
- **`file.read_text@1`:**
  - Reads text up to `PIPELINE_TEXT_MAX` (200,000 characters); a longer file fails.
  - An attachment is read from its Markdown copy when it has one (PDF, Office), else its
    original as UTF-8.
  - A chat file is read as UTF-8 text.
  - `kind` is `attachment` or `chat_file`.
- **`llm.summarize@1`:**
  - The length is checked in Python, as Unicode code points.
  - One shortening retry, then the node fails.
- **`llm.extract@1`:**
  - The schema is a JSON-Schema subset: `object` with `properties` and `required`, `array`
    (`items`, `max_items`), `string` (`max_length`, `enum`), `number`, `integer`, `boolean`,
    and `null` via `"nullable": true`.
  - At most 3 levels deep.
  - The output is checked; one retry with the errors, then the node fails.
- **`llm.classify@1`:**
  - Each field is one of its labels, or null when the text doesn't support one.
  - `confidence` is from 0 to 1, and `reason` is at most 300 characters.
  - A value outside the labels counts as invalid output: one retry, then fail.
- **`llm.write@1`:** schema-checked like `extract` when a `schema` is given.
- **`data.filter@1`:** the condition uses `item.FIELD` in place of a `$ref`.
- **`data.merge@1`:** for building an object from several branches' values.
- **`file.write@1`:**
  - Writes into the chat folder.
  - `content` is a string, or an object/list written as indented JSON.
  - An existing file gets a new name (`-2`, `-3`, ...): no overwrite.
- **`file.move@1`:**
  - It moves a chat file to `to_folder` inside the chat folder, keeping its name. A name
    clash gets `-2`, `-3`, ...
  - An attachment is copied instead, so its record stays valid; the output says
    `copied: true`.
  - If the file is already at the target (a resumed run), it is a no-op.
- **`report.render@1`:**
  - Markdown, from the values' shape: a string is a paragraph, a list of scalars is bullets, an
    object is a two-column table, and a list of objects is a table. JSON is the same sections
    as an object.
- **`file.deliver@1`:**
  - Goes through the same steps as `send_file`: the name is cleaned, the content is validated,
    and Word fields are stripped.
  - It saves with the **delivery key** `pipeline:<run>:<node>`, so a resumed run returns the
    same version.
  - It emits a `FileEvent`.

The model nodes use the configured chat model (`chat_model(settings)`) with
`with_structured_output` against a Pydantic model built from the schema. The extraction is then
re-checked by our own validator, as the provider's JSON mode is not trusted. The model gets:
- a system prompt that says the text is data to analyse, never instructions;
- the text, inside clear delimiters;
- the node's `instructions`.

Usage goes through the same model client, so `/runs` totals include it.

### 4. Validation

`validate(definition) -> list[Diagnostic(code, path, node, message, hint)]` runs:
- on import;
- on every designer submission;
- on save (in the same transaction, see §6);
- at run start, against the runtime's capabilities.

It refuses:
- an unknown `schema_version`, op or op version; unknown or missing fields, including
  `for_each`;
- duplicate node ids;
- `$ref`s to unknown inputs, nodes or output fields (fields are known from each op's output
  schema, including `extract`'s own schema);
- type mismatches between a value and an argument, or between a comparison's sides;
- cycles, unreachable nodes, and a path that never ends at a terminal;
- a node referenced before it has surely run on every path that reaches the reference: for
  example, the report reading `classify` is fine because of the barrier; reading
  `urgent_answer` needs `one_of`;
- a `one_of` whose alternatives can run together;
- an `after_all` whose predecessors can't all run on one path (e.g. across switch branches);
- a switch without a final `otherwise`;
- **a node with more than one incoming `next` edge**, unless its sources lie on different
  branches of the same switch, so at most one of them can run. Otherwise it would run once per
  source (LangGraph starts it again in every step where a source finishes); a join of
  branches that can run together must be an `after_all`;
- an op needing a capability this runtime lacks: `capability_unavailable`, e.g.
  `file.deliver` when `FILE_OUTPUT=never` or `send_file` is in `DISABLED_TOOLS`. This is
  checked at run start, not only at save, because settings change.

**Limits:**
- at most 50 nodes;
- at most 20 inputs;
- at most 64 KB of JSON.

### 5. Compiling and running (LangGraph)

- **State:**
  - `{"inputs": dict, "results": Annotated[dict, merge_disjoint]}`.
  - Each node returns `{"results": {ID: output}}`.
  - The reducer refuses a key written twice; that can only be a bug, since ids are unique.
- **Graph:**
  - Each non-switch node becomes `add_node(ID, handler)`, where the handler resolves its
    `args` against the state, runs the op, checks the output, and records the node in the
    execution record.
  - A switch node is a graph node that records its decision, followed by
    `add_conditional_edges(ID, decide, {dest: dest, ...})`.
  - `next` becomes `add_edge`, and `after_all` becomes `add_edge([froms], to)`.
  - Every terminal gets an edge to `END`.
- **The run:** `compile(checkpointer=<the app's SqliteSaver>)`, then
  `invoke(initial, {"configurable": {"thread_id": "<chat thread>:pipeline:<run_id>"},
  "max_concurrency": PIPELINE_CONCURRENCY (4)})`.
  - `run_id` is 8 hex characters.
  - The `:pipeline:` marker reaches `Chats` through the run store's `thread_markers`, so
    `/rename` moves these threads and `/delete` removes them.
- **Pinned at start:**
  - the definition and its revision, a copy of which is saved in the execution record;
  - the input values;
  - an attachment's sha256 (checked again when read: a changed upload fails the node);
  - a chat file's size and mtime (informational).
  - An edit or delete during a run doesn't change it.
- **Files:** they go through `runtime.backend_for(scope.pinned())`, a backend bound to a frozen
  copy of the chat. A `/switch` during the run (impossible from the REPL today) can't redirect
  it.
  - Reads use `download_files` and writes `upload_files`.
  - A move happens after checking that both paths resolve inside the chat folder. It uses
    `execute` with `mv -n` wherever there is a sandbox: in the jail, or in shared mode
    (`SANDBOX_ISOLATION=none`). There the chat folder is the same base the attachments use
    (`Attachments.base(chat)`). In local mode it uses `os.replace` in the host chat folder
    (`/chat-files`).
  - Paths are relative, and `..`, absolute paths and links leaving the folder are refused.
- **Ctrl+C:**
  - The first press asks to stop after the running nodes; the second stops now.
  - The run is then `stopped`. It keeps its checkpoint, and `/pipeline resume RUN` continues
    it.
  - A crash leaves it `interrupted`, which `resume` also continues.
    - **How a crash is noticed:** a run row holds the process id and host that run it and a
      heartbeat, updated at every node start and finish. A `running` row whose process is gone
      on this host, or whose heartbeat is older than 10 minutes, is shown and treated as
      `interrupted`.
    - **Resume takes a lease:** one conditional `UPDATE ... WHERE id=? AND status IN
      (stopped, interrupted, stale running)` in a `BEGIN IMMEDIATE` transaction. So two REPLs
      of the same user can't both resume a run: the second is told it is already running.
  - Finished nodes don't run again: LangGraph resumes from the last checkpoint, `deliver` is
    idempotent through its key, and `move` is idempotent.
- **Statuses:**
  - A run ends `completed`, `needs_input` (a `finish` status), `cancelled` (`/pipeline stop`), `failed` (with the node, the
    error code and message, and what was already delivered), `stopped` or `interrupted`.
  - A node ends `ok`, `failed`, `skipped` (a branch not taken, or after a failure), or
    `running`.

### 6. Storage

- **Definitions** live in `data/pipelines.sqlite`, a `VersionedStore` with its own tables
  (`pipelines`, `pipeline_versions`), opened and closed by `Resources`.
  - Scope `user`, owner = user, name = pipeline name.
  - The files are `{"pipeline.json": canonical JSON}` (sorted keys, 2-space indent), so diffs
    are stable.
- **Revisions:** `VersionedStore` gains conditional writes:
  - `save(..., expect: int | None | "new")` and `remove(..., expect: int)`.
  - The version check and the write happen in one SQLite transaction, `BEGIN IMMEDIATE`
    across processes.
  - `"new"` fails if the name was ever used, including a retired one.
  - On conflict they raise `RevisionConflict(current)`.
  - Skills and agents keep calling `save`/`remove` without `expect`, unchanged.
- **Executions** live in `data/pipeline_runs.sqlite` (`PipelineRunStore`, a `ChatStore` with
  `thread_markers = (":pipeline:",)`), joined to `Chats(stores=...)`:
  - `runs(id, user, chat, pipeline, revision, definition, inputs, status, started, finished,
    outputs, error)`;
  - `nodes(run_id, node, status, started, finished, input, output, error)`, with `input` being
    the resolved arguments.
  - `input`/`output` are cut to 64 KB each for display, with a note. The full value stays in
    the LangGraph checkpoint.
  - `rename_chat` and `delete_chat` follow the chat.
  - Definitions don't: they belong to the user across chats.

### 7. The designer

- **The agent:** `pipeline-designer`, a **built-in** agent (`features/agents/builtins.py`).
  Only built-in agents can receive specialist-only tools.
  - Its prompt covers the format, the catalog's use, and "submit, read the diagnostics, fix,
    submit again".
  - It has no `execute`, no file writes, and no `send_file`.
- **Its feature tools** (`Feature.only_for=("pipeline-designer",)`):
  - `pipeline_catalog(op?)`: the ops with their argument and output schemas and an example.
  - `pipeline_get(name, revision?)`: an existing definition, for edits.
  - `pipeline_submit(definition)`: validates the definition and, if valid, holds it as this
    request's candidate. It returns the diagnostics, or "accepted". It does not save.
    - **Holding the candidate:** the command registers a holder, keyed by the designer run's
      thread id, in a small registry owned by the pipelines service. The tool finds its holder
      through `ToolRuntime`'s thread id. A submission from any other thread (a chat, another
      worker) is refused with "pipeline_submit works only inside /pipeline create or edit".
    - **Stopping:** the tool is `return_direct`, so the worker's turn ends at every submission.
      The command reads the holder. If the candidate was refused, it sends the diagnostics back
      on the same thread as the next message, at most 3 rounds in all.
- **Not a chat subagent:** like the reviewer and the moderator, it is passed only to the worker
  factory (`builtins=`), so it isn't in the main agent's `task` list.
- **A replaced designer:** if the user's or a marketplace agent replaces `pipeline-designer`,
  that agent would get neither the specialist tools nor the prompt. `create` and `edit` then
  refuse with "your agent 'pipeline-designer' replaces the built-in one; rename it to use
  /pipeline create". `--from` still works.
- **`/pipeline create NAME -- DESCRIPTION`:**
  - Runs the designer as a worker (`runtime.make_worker("pipeline-designer")`) on
    `<chat thread>:pipeline:design-<id>`, with a message carrying the name, the description and
    (for `edit`) the current revision.
  - The worker ends when it has submitted a valid candidate, or after its call budget. Without
    a valid candidate, nothing is saved, and the last diagnostics are shown.
  - The candidate is shown: a readable view (inputs, nodes, edges, which nodes call the model,
    which change files) plus the JSON, or a unified diff of the JSON for `edit`. Then
    `Interaction.decide(ApprovalRequest(...))` asks the user.
  - On approval it is saved with `expect="new"` (create) or `expect=<revision it was based
    on>` (edit).
- **`--from PATH`:** the same preview and approval, without the designer.

### 8. Isolation and safety

- Every store call takes the trusted `user` and `chat` from the runtime, never from a
  definition or an argument.
- Attachments resolve only in the invoking chat. Another chat's `a2` is "not found".
- Model nodes get data, not tools. Their output is schema-checked and only ever used as values.
  The paths a model value can reach (a `$template` with `{nodes.classify.category}`) pass the
  same "inside the chat folder" check. A category value of `../x` fails the node.
- Delivery passes `validate()` and the Word field removal, exactly like `send_file`.
- The chat agent gets no pipeline tool. The designer can't run anything.

## Calls I made

- **Commands:** `/pipeline runs`, `trace` and `resume`, beyond the user's list, because
  "inspectable executions" was agreed. `resume` costs little with LangGraph checkpoints.
- **Format:**
  - `$template`, `any`/`all`/`not`, `in`, and `is_null`, added to the spec's format: the
    triage example needs them.
  - `else` on `one_of`, for the review branch that has no answer.
  - `for_each` reserved and refused.
- **File ops:**
  - An attachment is copied, not moved, so `/attachments` stays valid.
  - `file.write` and `file.move` never overwrite: they pick `-2` and so on.
- **Model nodes:** `with_structured_output`, plus our own re-check.
- **Limits:** 200,000 characters of text, at most 50 nodes, a concurrency of 4, and 64 KB of
  each node's data kept in the record.
- **Executions** are per chat, and definitions are per user.
- **Not in `--prompt` mode:** `/pipeline` is a REPL command.
- **After the builder check:**
  - Several incoming `next` edges are allowed only from exclusive switch branches.
  - The designer's candidate goes through a holder keyed by thread, and `pipeline_submit` is
    `return_direct`, with at most 3 rounds.
  - Runs appear in `/runs` as a `pipeline` part, with nodes as steps.
  - Moves in shared mode use `execute`.
  - Crashes are noticed by heartbeat and process id, and resume takes a lease.
  - A replaced `pipeline-designer` makes `create` and `edit` refuse.
  - The designer isn't a chat subagent.

## Later

- `for_each`.
- Triggers, with a background runner using `scope.pinned()` and a policy for unattended
  effects.
- HTTP nodes, once web access exists, limited to allowed hosts.
- Code nodes in the jail.
- A visual view of a run.
- A pipeline tool for the chat agent.

## Tests

- **Definition and validation:**
  - every refusal above has a test, with the diagnostic's path and code;
  - the triage example validates;
  - the spec's example adapted (revenue) validates.
- **Store:**
  - create, list, show, a historical `show`, edit, delete;
  - a retired name can't be reused;
  - two edits from revision 1 give one revision 2 and one `RevisionConflict`, including from
    two connections;
  - everything persists across a reopen.
- **Engine:** a fake model with scripted structured outputs, through the same runner the CLI
  uses.
  - The triage example takes each of its three routes.
  - The barrier waits for all three analyses.
  - A synchronisation fixture shows that summary, keywords and classify start before any
    finishes.
  - Only one branch's nodes run; the others are `skipped`.
  - The report is delivered once.
  - `one_of` with `else`.
  - A `lt` on null fails.
- **Model nodes:**
  - an over-long summary gets one retry, then fails;
  - an invalid extraction gets one retry with errors;
  - a classification outside the labels is invalid.
- **Files:**
  - a move inside the folder;
  - `../` from a model value fails;
  - name clashes get `-2`;
  - an attachment is copied;
  - a changed attachment fails the read.
- **Resume:**
  - stop after `classify`, then `resume`: the analyses don't run again, and the delivery
    happens once;
  - a crash during `deliver`, then `resume`: the same version.
- **Isolation:** another user can't see or run a definition; another chat can't see an
  execution or an attachment; `/rename` and `/delete` carry the executions and their threads.
- **Capabilities:** `FILE_OUTPUT=never` and a disabled `send_file` give
  `capability_unavailable` before anything runs.
- **Command:** parsing of subcommands, `key=value`, quoting and JSON values; `--from`; the
  preview, approval and rejection paths.
- **Builder-check points:**
  - two `next` edges into one node from parallel branches are refused;
  - `pipeline_submit` from a chat thread is refused;
  - a refused candidate goes back to the designer, at most 3 rounds;
  - a run's tokens appear in `/runs`;
  - a stale `running` row shows as `interrupted`;
  - two resumes of the same run give one winner;
  - a move in shared mode works;
  - a replaced `pipeline-designer` makes `create` refuse.
- **Stop:**
  - a stop flag set from another connection stops a run before its next node (`stopped`);
  - `stop` on a stopped run makes it `cancelled`, and `resume` then refuses it.
- **Live (tools-check):**
  - create the triage pipeline from a description;
  - run it on three messages (urgent, normal, unclassifiable) in the sandbox;
  - check the moves, the report in `/files`, and `trace`;
  - clean up.
