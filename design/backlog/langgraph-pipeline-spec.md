# Reusable JSON pipelines for deep-agents-demo

**Design specification · proposed v1**  
**Repository baseline** `ohGioggio/deep-agents-demo`, `main` at `79621002aff7cb3a68978a68cc7abdba4d43e3eb`, project version `0.4.1`. The project pins `deepagents==0.7.34`. Its lockfile resolves `langgraph==1.2.20`.

## 1. What the user can do

A user describes a repeatable task in chat. A dedicated Deep Agents subagent turns that request into a versioned JSON definition. The user can inspect it, change it, run it with another file, or retire it. On each run, the application compiles the selected revision into a LangGraph workflow. Only operations that need language understanding call a model.

> “Create a document analyst. Read my file and write a summary of at most 800 characters. In parallel, check whether it contains X, extract entities and keywords, and find the revenue. If revenue is below €10,000, write a shorter report. Save the result as Markdown or JSON.”

The first request creates a reusable pipeline called `document-analyst`. A later request such as “Run the analyst on this file, look for `PQ_AIR`, and give me JSON” binds new inputs to it. “Add a follow-up after saving” creates another revision. A user can call the workflow an *analyst* or a *subagent* in chat. Internally, one designer can author any number of saved pipelines. Creating a pipeline does not require rebuilding the chat agent or registering another agent definition.

### Example execution

```mermaid
flowchart TD
    R[Read document] --> S[Summarize]
    R --> X[Check for X]
    R --> M[Extract entities and keywords]
    R --> V[Extract revenue]
    S --> B{Choose report}
    X --> B
    M --> B
    V --> B
    B -->|Below threshold| H[Render brief report]
    B -->|At or above threshold| F[Render standard report]
    B -->|Unresolved revenue| Q[Return findings and ask for clarification]
    H --> W[Deliver selected report]
    F --> W
```

All four analyses read the original text. A term omitted from the summary can still be found. The character limit applies to the summary in both branches. The report profile controls the detail shown in the file. Both profiles preserve all requested entity and keyword entries. An unresolved financial figure produces a partial result and an actionable question.

## 2. Where this fits in the repository

| Existing implementation | Proposed integration |
|---|---|
| `core/feature.py` and `startup/runtime.py` assemble tools and prompts from `Feature` objects. | Add `features/pipelines/feature.py`. Wire a user-scoped service in `build_runtime()` and yield its feature from `features()`. The feature prompt explains when to delegate design and when to run an existing pipeline. |
| `seed/agents/`, `startup/workspace.py` and `features/agents/registry.py` supply Markdown agent definitions and resolve overrides. | Seed `seed/agents/pipeline-designer.md` with a description, system prompt and an explicit authoring-tool allowlist. Use the existing seeding, lookup and precedence rules. |
| `core/assembly.py` applies `ToolAccess`, filters `MAIN_ONLY` tools from workers and builds standalone workers as well as chat subagents. | Expose the run-capable `pipeline` tool only to the main agent. Expose a restricted `pipeline_design` adapter to the designer. Both dispatch to one service and use the same `action` vocabulary. Enforce the designer-only tool boundary in assembly for inherited tools and standalone workers as well as in model-visible tool lists. |
| `persistence/versioned_store.py`, `core/items.py`, `startup/resources.py` support per-user versioned items and change previews. | Open a dedicated `pipelines.sqlite` through `Resources.open()` and close it through its `ExitStack`. Store canonical JSON as the `pipeline.json` file of a versioned item. Reuse item diffs and previews, with a JSON-aware description and an action dispatcher. |
| `features/orchestration/` provides reviewed plans, rooms and swarms. `core/turns.py` dispatches typed interrupts to runners registered by `ui/cli/repl.py`. | Add a `run_pipeline` interrupt and a `PipelineRunner` registered alongside the existing runners. The saved graph owns ordering, parallelism and routing. Its model-backed nodes use the configured provider. |
| `features/images/uploads.py` and CLI `/image` accept images. `features/documents/index.py` exposes indexed passages through `search_docs`. | Add an explicit text-document input path. A whole-file analysis needs the exact user-selected bytes. Passage search remains available for retrieval tasks. |
| `features/files/feature.py` validates and delivers through `send_file`. `persistence/outputs.py` versions files by user and chat. `core/turns.py:file_event()` recognizes successful `send_file` artifacts. | Share the verified delivery implementation with the trusted pipeline runner. Return the saved file metadata and emit a `FileEvent` once. The existing `/files` and file history then show pipeline outputs. |

Paths in this table are relative to `src/deep_agents_demo/`. The first implementation is a Python feature inside the existing application. A future visual editor or MCP adapter can call the same service and exchange the same JSON.

## 3. Agent and tool contract

The main agent handles user intent. For creation or modification it delegates to `pipeline-designer` through the existing `task` interface. The designer calls `catalog`, reads the existing definition for edits, builds a candidate, calls `validate`, and submits the mutation. The main agent can list, inspect and start pipelines directly. A newly saved revision is immediately available to `run` through the store.

Use an action-discriminated request schema. Fields outside the selected action are rejected. `pipeline` is the public facade for all actions. `pipeline_design` allows every action below except `run`. Limit this adapter to the designer and omit it from the main model's tool bindings if desired. Both adapters enforce their action set in code. A tool-name allowlist alone cannot restrict individual actions of a multi-action tool.

| Action | Request fields | Success result |
|---|---|---|
| `list` | Optional `query` | Active pipelines for the current user, with ID, description and current revision |
| `get` | `pipeline_id`, optional `revision` | Definition and revision, including a retained historical definition if explicitly requested |
| `catalog` | Optional `op` | Versioned node descriptors, typed inputs and outputs, effects, availability and examples |
| `validate` | `definition` | `valid` and diagnostics with code, JSON path, node ID where applicable, and a repair hint |
| `create` | `pipeline_id`, `definition` | New ID and revision `1`. A previously used ID conflicts, including a retired ID. |
| `update` | `pipeline_id`, `expected_revision`, complete `definition` | New revision. A stale edit returns `revision_conflict` and the current revision. |
| `delete` | `pipeline_id`, `expected_revision` | Tombstone revision. Active listing and new runs exclude the retired pipeline. |
| `run` | `pipeline_id`, optional `revision`, `inputs` | Run ID, actual revision, status, structured findings and any delivered artifact |

`create`, `update` and `delete` follow the project's existing approval convention for persistent agent-authored items. Register an action predicate in `Feature.approvals` for both adapter names and extend `Runtime.preview` to show the actual JSON diff. In noninteractive `--prompt` mode the existing approval policy rejects gated writes. An existing pipeline can still run there with pre-resolved inputs and operations permitted in that mode. Validate again on commit. Check `expected_revision` inside the same SQLite write transaction that creates the revision. The existing unconditional `VersionedStore.save/remove` and a manager-local lock alone do not implement that guarantee.

## 4. Definition format and execution rules

The application owns `schema_version`. It identifies the JSON language. The store independently assigns a `revision` to each saved definition. Each operation has a stable versioned ID such as `text.summarize@1`. The catalog supplies a human-readable description, argument and result schemas, execution category (local, model or side effect), required capabilities and relevant limits. The existing `ToolRegistry` tracks agent-callable tools. The pipeline catalog describes executable graph nodes behind the service.

| JSON construct | Meaning |
|---|---|
| `inputs` | Named parameters with types, bounds, enum values, defaults or `required`. Runtime context supplies the user, chat, provider and storage handles. |
| `nodes` | Unique node IDs, registered `op` values and typed `args`. The built-in control node `switch` owns an ordered list of routes. |
| `$ref` | An entire argument value referring to `inputs.<name>` or `nodes.<id>.<field>`. Resolve it as a typed value. Literal strings remain literal. |
| `control.start`, `control.next` | Entry node and ordinary edges. Multiple destinations from one node are eligible to run in parallel. The scheduler may cap concurrency. |
| `control.after_all` | Barrier. Start the destination after every listed predecessor has completed successfully. |
| `routes` | Evaluate cases in order, activate the first matching destination, and require a final `otherwise`. `eq`, `ne`, `lt`, `lte`, `gt` and `gte` operate on compatible typed operands. |
| `one_of` | Bind the value produced by the sole active alternative in an exclusive branch. Validation must establish exclusivity. Zero or multiple values at execution are errors. |
| `finish` | Maps each successful terminal node to a status and named outputs. A run produces exactly one terminal result. |

The example uses **explicit control edges**. References describe data access. The compiler verifies that a producer finishes before its consumer on every path where that value is read. It must not generate extra unconditional edges from references across a switch. A side-effect-only follow-up can be ordered with `next` even when it consumes no value. V1 accepts acyclic graphs with static fan-out and exclusive switches. These constraints make reachability, barrier safety and output availability checkable before saving.

## 5. Complete example definition

The following JSON is the `definition` payload for `create`. The revenue threshold is in euro cents. A supplied `period` disambiguates reports covering multiple years. The verification mode can search for an exact string or assess a concept and return evidence. The example defaults to literal matching.

```json
{
  "schema_version": 1,
  "name": "Document analyst",
  "description": "Summarize a document, check a term, extract metadata and report according to revenue.",
  "inputs": {
    "file": {"type": "document_ref", "required": true},
    "max_chars": {"type": "integer", "minimum": 1, "default": 800},
    "x": {"type": "string", "min_length": 1, "required": true},
    "check_mode": {"type": "enum", "values": ["literal", "semantic"], "default": "literal"},
    "period": {"type": "nullable_string", "default": null},
    "threshold_eur_cents": {"type": "integer", "minimum": 0, "default": 1000000},
    "format": {"type": "enum", "values": ["markdown", "json"], "default": "markdown"}
  },
  "nodes": [
    {"id": "read", "op": "document.read_text@1", "args": {"file": {"$ref": "inputs.file"}}},
    {"id": "summary", "op": "text.summarize@1", "args": {
      "text": {"$ref": "nodes.read.text"}, "max_chars": {"$ref": "inputs.max_chars"}}},
    {"id": "check", "op": "text.check@1", "args": {
      "text": {"$ref": "nodes.read.text"}, "query": {"$ref": "inputs.x"}, "mode": {"$ref": "inputs.check_mode"}}},
    {"id": "metadata", "op": "text.extract_metadata@1", "args": {"text": {"$ref": "nodes.read.text"}}},
    {"id": "revenue", "op": "finance.extract_revenue@1", "args": {
      "text": {"$ref": "nodes.read.text"}, "period": {"$ref": "inputs.period"}, "currency": "EUR"}},
    {"id": "choose", "op": "switch", "routes": [
      {"when": {"left": {"$ref": "nodes.revenue.status"}, "op": "ne", "right": "ok"}, "go_to": "clarify"},
      {"when": {"left": {"$ref": "nodes.revenue.amount_cents"}, "op": "lt", "right": {"$ref": "inputs.threshold_eur_cents"}}, "go_to": "brief"},
      {"otherwise": "standard"}]},
    {"id": "brief", "op": "report.render@1", "args": {
      "profile": "brief", "format": {"$ref": "inputs.format"}, "summary": {"$ref": "nodes.summary.text"},
      "check": {"$ref": "nodes.check.result"}, "metadata": {"$ref": "nodes.metadata.result"}, "revenue": {"$ref": "nodes.revenue.result"}}},
    {"id": "standard", "op": "report.render@1", "args": {
      "profile": "standard", "format": {"$ref": "inputs.format"}, "summary": {"$ref": "nodes.summary.text"},
      "check": {"$ref": "nodes.check.result"}, "metadata": {"$ref": "nodes.metadata.result"}, "revenue": {"$ref": "nodes.revenue.result"}}},
    {"id": "save", "op": "artifact.deliver@1", "args": {
      "report": {"one_of": [{"$ref": "nodes.brief.report"}, {"$ref": "nodes.standard.report"}]}}},
    {"id": "clarify", "op": "finance.describe_issue@1", "args": {"revenue": {"$ref": "nodes.revenue.result"}}}
  ],
  "control": {
    "start": "read",
    "next": {"read": ["summary", "check", "metadata", "revenue"], "brief": ["save"], "standard": ["save"]},
    "after_all": [{"from": ["summary", "check", "metadata", "revenue"], "to": "choose"}]
  },
  "outputs": {
    "summary": {"$ref": "nodes.summary.text"}, "check": {"$ref": "nodes.check.result"},
    "entities": {"$ref": "nodes.metadata.result.entities"}, "keywords": {"$ref": "nodes.metadata.result.keywords"},
    "revenue": {"$ref": "nodes.revenue.result"}
  },
  "finish": {
    "save": {"status": "completed", "outputs": {"artifact": {"$ref": "nodes.save.artifact"}}},
    "clarify": {"status": "needs_input", "outputs": {"question": {"$ref": "nodes.clarify.question"}}}
  }
}
```

`outputs` are common to both successful terminal paths. Each `finish.outputs` adds fields for its path. `needs_input` ends this invocation with its partial results. The user can start a new run with a specific `period` or a corrected file. A follow-up operation such as indexing a delivered report becomes an ordinary node after `save` when a suitable indexing operation is registered. It can bind `nodes.save.artifact`, emit a receipt and become the new completed terminal. The `clarify` path stays independent.

### Operation contracts behind the example

| Operation | Result and behavior |
|---|---|
| `document.read_text@1` | Returns full UTF-8 `text` from the selected immutable input. Supports `.txt` and `.md` initially. Reject unsupported or oversized inputs explicitly. |
| `text.summarize@1` | Returns `text`. Validate `len(text) <= max_chars` in Python, counting Unicode code points including whitespace. Allow a bounded shortening attempt. Fail the node if it cannot satisfy the contract. |
| `text.check@1` | Returns `result` containing `status` (`present`, `absent` or `uncertain`) and evidence spans. Literal mode performs a case-sensitive full-text search. Semantic mode assesses the concept and validates quoted evidence against the source. Incomplete coverage or inconclusive evidence yields `uncertain`. |
| `text.extract_metadata@1` | Returns `result.entities` as `{name, type}` records and `result.keywords` as strings. Return empty lists when appropriate. Validate model output before publishing it to state. |
| `finance.extract_revenue@1` | Returns a record in `result` and exposes `status` and `amount_cents` as routing fields derived from that record. Include period, currency and source evidence. `ok` requires a supported EUR amount for the relevant period. Parse decimal notation and stated units before converting to integer cents. Missing, ambiguous and unsupported-currency results have a null amount. A technical extraction failure fails the run. |
| `report.render@1` | Both profiles contain summary, check verdict, entities, keywords and revenue. `brief` uses compact fields and lists. `standard` adds sections, source excerpts, period and verification details. Markdown and JSON render the same underlying findings. Return `report` with format, suggested filename and validated content. |
| `artifact.deliver@1` | Returns the current chat's saved `artifact` with name, version, kind and byte count. Use an idempotency key derived from run ID and node ID. |
| `finance.describe_issue@1` | Returns a `question` tied to the missing field or ambiguity, such as “The document lists 2024 and 2025 revenue. Which financial year should I use?” |

### Running the saved definition

```json
{
  "action": "run",
  "pipeline_id": "document-analyst",
  "inputs": {
    "file": {"kind": "document_upload", "id": "doc_42"},
    "x": "PQ_AIR",
    "period": "2025",
    "max_chars": 800,
    "format": "json"
  }
}
```

For a source containing “2025 revenue was EUR 9,800. Product PQ_AIR entered production”, the expected route is `brief`. The response includes the run ID, revision, summary, check with matching excerpt, entity list, keyword list, extracted revenue of 980,000 euro cents and the delivered `.json` file reference. EUR 10,000 takes `standard`. An unknown amount selects `clarify` before the numeric comparison is evaluated.

## 6. Runtime, files and failure handling

**Compile and execute.** Resolve the requested live pipeline and pin its revision at run creation. Validate input types, required operations and their availability in this runtime. Create a `StateGraph` with immutable inputs and node results keyed by node ID. Parallel nodes return only their own update. A reducer merges disjoint updates and treats conflicting writes as errors. Map ordinary edges to `add_edge`, a barrier to `add_edge([predecessors], destination)`, and a switch to `add_conditional_edges` with an explicit destination map. The two report nodes each have an ordinary edge to `save`. A barrier across the two alternatives would wait for an inactive node. Connect each terminal to `END`. Compile and invoke with the configured concurrency limit and provider rate limiter. Conditional expressions use a small typed comparator table and never execute model-generated Python.

**Inputs.** Introduce a user-initiated CLI `/document PATH` command to import a UTF-8 file from the client host into an application-managed, owner-scoped collection. Attach its opaque ID and display name to the next turn, following the existing pending-attachment interaction. A model never chooses a host path to import. Also accept `{ "kind": "chat_output", "name": "report.md", "version": 2 }` for an existing file, resolved by `OutputStore.read()` in the invoking user's chat. Pin the upload digest or output version once at run start. The runner supplies the bytes to `document.read_text@1` in local and sandbox modes. Configure a supported input/context limit and reject documents exceeding it before model calls unless the operation implements complete chunk coverage. This matters especially when reporting that X is absent.

**Invocation and recovery.** Mirror `run_plan`'s interrupt/resume boundary. `pipeline(action="run")` yields an interrupt carrying the definition ID, requested revision and inputs. Resolve owner and parent chat from the trusted runtime, including on resume. The caller-thread runner allocates or recovers a stable run ID from the parent invocation identity, pins the definition and input versions, and executes the compiled graph on a separate checkpoint thread. Replaying the parent interrupt must recover that run. Persist node outcomes, the selected route and the terminal result. A repeated user request starts a new run. Return a structured `runner_unavailable` error in entry points without a runner. Distinguish `failed` and `cancelled` from the domain outcome `needs_input`. A failure includes the run ID, node ID, error code and any committed artifacts. Propagate Ctrl+C and stop scheduling downstream work.

**File delivery.** Refactor the trusted part of `make_send_file` into a common helper for name cleaning, content checks and versioned delivery. Keep tool-level `send_file` main-only. Verify the origin chat before invoking the helper. The origin differs from the pipeline checkpoint thread. Enforce `FILE_OUTPUT=never` and disabled `send_file` for pipelines that require delivery, and report `capability_unavailable` before starting work. Add a delivery-key lookup to `OutputStore`: persist the key alongside the version under the store's write lock and recover the same committed version after a crash. Emitting the resulting `FileEvent` through the runner sink preserves CLI delivery behavior even though the current `file_event()` recognizes only tool messages named `send_file`. A later user-initiated run may legitimately create a new file version.

**Observability.** Record the pipeline ID, revision and run ID under the parent chat turn. Include per-node status, timing, route and error in a pipeline trace. A branch excluded by the switch is `skipped`; a failed prerequisite leaves its consumers unexecuted. Forward usage accounting through the configured model client. Extend `core/runs.py` and CLI event handling if node-level detail is displayed in `/runs`. Explicitly associate node events with run and node IDs so overlapping branches remain distinguishable. Follow the chat's existing rename and deletion behavior for chat-scoped traces, output references and attachment access. Pipeline definitions belong to the user across chats.

**Validation.** On `validate`, `create` and `update`, reject unsupported schema or operation versions, duplicate node IDs, missing fields, unknown ports, type errors, cycles, unreachable nodes, unterminated paths and unsupported control combinations. Check common outputs on every terminal path, branch outputs on their own path and `one_of` alternatives for exclusivity. Reject an `after_all` barrier whose predecessors cannot all execute together. At `run`, recheck current permissions and enabled capabilities, including any operations disabled since authoring. Only registered handlers execute. An operation may use a new document format once its reader or renderer, validation and delivery capability are all registered.

## 7. Implementation order and acceptance criteria

1. **Author and persist.** Add the feature, designer seed, catalog, definition validator and user-scoped store. Verify create, list, historical get, update and delete across restarts. Two clients updating revision 1 must produce one revision 2 and one conflict. An approved definition is immediately runnable in the same chat.
2. **Compile and route.** Use fixture operations and a fake chat model to run the example with the same public tool and runner wiring used by the CLI. A synchronization fixture must show two independent analysis nodes can both start before either is released. Assert the switch waits for all four outputs, only one render node runs, and delivery happens once. Test EUR 9,999.99, EUR 10,000.00, missing revenue, multiple periods and a non-EUR amount.
3. **Deliver a real file.** Import a text document through the CLI, run the saved pipeline twice with different parameters, and inspect the Markdown and JSON files via `/files`. Include an example where X occurs only in the source, an exact 800-character boundary, a failed over-limit shortening attempt and empty metadata lists. Verify independently that a semantic match contains source evidence.
4. **Verify isolation and recovery.** A second user cannot resolve the first user's definition or upload. A worker cannot invoke `run` or deliver via the design adapter. Test `FILE_OUTPUT=never`, disabled tools, an invalid graph in approval preview, cancellation, replay after a file commit and modification or deletion while a pinned run is in progress. Confirm an approved edit changes future runs and leaves the earlier run trace attributable to its original revision.

Suggested test locations are `tests/test_pipelines.py` for definition and execution semantics, with integration cases alongside `tests/test_startup.py`, `tests/test_cli.py`, `tests/test_outputs.py` and `tests/test_turn_events.py`. Add a direct LangGraph dependency compatible with the existing lockfile when implementing the pipeline compiler.

## Source references

Repository links are pinned to the reviewed revision.

- [Feature assembly and worker permissions](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/core/assembly.py) · [Per-user composition root](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/startup/runtime.py) · [Shared resources](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/startup/resources.py)
- [Versioned item store](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/persistence/versioned_store.py) · [Item change previews](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/core/items.py)
- [Plan execution](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/features/orchestration/plans.py) · [Turn dispatch and file events](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/core/turns.py) · [CLI runner registration and attachments](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/ui/cli/repl.py)
- [File delivery and chat ownership](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/features/files/feature.py) · [Document search](https://github.com/ohGioggio/deep-agents-demo/blob/79621002aff7cb3a68978a68cc7abdba4d43e3eb/src/deep_agents_demo/features/documents/feature.py)
- [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) · [Waiting for multiple predecessors](https://reference.langchain.com/python/langgraph/graph/state/StateGraph/add_edge) · [Conditional edges](https://reference.langchain.com/python/langgraph/graph/state/StateGraph/add_conditional_edges)
