# Shared prerequisites Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The plumbing both backlog specs need: tools for named specialists only, a `send_file`
that takes an explicit chat and accepts Office/PDF files, an idempotent delivery key, per-chat
stores registered in one list, and workers bound to a pinned chat scope.

**Architecture:** There are five independent changes in `core/`, `features/files/`,
`persistence/` and `startup/`. Existing behaviour stays the same except where the spec changes it:
`send_file`'s chat source, and the new file kinds.

**Tech Stack:** Python 3.12, LangChain/deepagents 0.7, stdlib `zipfile`, `unittest`.

**Spec:** `design/specs/2026-11-30-shared-prerequisites-design.md`

## Global Constraints

- **Tests:** `uv run python -m unittest discover -s tests` (the full suite is 1265 tests before
  this plan, all OK). There is no pytest.
- **Commits:** a one-line message, with no trailer and never `Co-Authored-By`.
- **Office/PDF types:** `ALLOWED` gains exactly `.docx .xlsx .pptx .pdf`. `BINARY_LIMIT = 50 * 1024 * 1024`.
- **Office check:** a ZIP containing `[Content_Types].xml` plus `word/document.xml` (`.docx`),
  `xl/workbook.xml` (`.xlsx`) or `ppt/presentation.xml` (`.pptx`).
- **PDF check:** the content starts with `%PDF-`.
- **Delivery key:** it matches `[A-Za-z0-9._:-]{1,128}`. Its sidecar is
  `.versions/<name>.v<N>.key`, written before the index.
- **Binary change line:** `binary: <old> → <new> bytes`.
- **No tests touching real network, sandbox or `.env`.**

## Review Focus

1. **Macro-enabled Office file renamed `.docx`/`.xlsx`/`.pptx`** (it contains `vbaProject.bin`).
   It must be refused: "macro-enabled files can't be delivered". (Task 2)
2. **A ZIP bomb disguised as `.xlsx`.** Validation and `describe` must never inflate more than
   1 MiB of any entry. The check reads the name list, and only `xl/workbook.xml` /
   `ppt/presentation.xml` are capped reads. (Task 2)
3. **Concurrent sends with the same delivery key** (parallel tool calls). There must be exactly
   one version, because the check and the save happen under `OutputStore.lock`. (Task 3)
4. **A store failing in the middle of `/delete`.** The checkpoints stay, the chat is still listed,
   and running the delete again finishes it, as today. (Task 4)
5. **An `only_for` tool that is also in `approvals` or `skill_only`.** Its approval and skill gate
   still apply for the named agent. (Task 1)

---

### Task 1: Specialist-only tools

**Files:**
- Modify: `src/deep_agents_demo/core/feature.py` (`Feature`)
- Modify: `src/deep_agents_demo/core/assembly.py` (`_assemble`, `_spec`, `system_prompt` input)
- Test: `tests/test_specialist_tools.py` (new)

**Interfaces:**
- Produces: `Feature.only_for: tuple[str, ...] = ()`; `_Assembly.specialist: dict[str, list]`
  (agent name → its extra tools). A specialist-only feature's `prompt` is appended to each named
  agent's `system_prompt` and left out of the main prompt.

- [ ] **Step 1: Write the failing tests** in `tests/test_specialist_tools.py`, using the fake
  model and `AgentDefinition` helpers that `tests/test_agents.py` already uses:
  - `test_main_agent_does_not_get_only_for_tool`: `_assemble(...)` with
    `Feature("docs", prompt="DOCS", tools=(t,), only_for=("editor",))` → `tool_name(t)` not in
    `[tool_name(x) for x in a.tools]`, and `"DOCS"` not in `system_prompt(a.features)`.
  - `test_named_agent_gets_tool_even_with_tool_list`: agent `editor` with `tools=["read_file"]` →
    its spec's `tools` names == `{"read_file", tool_name(t)}`, and `"DOCS"` in its
    `system_prompt`.
  - `test_named_agent_without_list_gets_tool`: `editor` with `tools=None` → its spec has a
    `tools` list containing every main tool plus `t`.
  - `test_other_subagents_denied`: the `ToolAccess` in the `general-purpose` spec and in agent
    `other` has `tool_name(t)` in its denied set.
  - `test_read_only_wins`: `editor` with `read_only=True` → `t` not in its tools.
  - `test_disabled_only_for_tool_reaches_nobody`: `disabled_tools=(tool_name(t),)` → no spec
    has it.
  - `test_unknown_agent_name_warns_once`: `only_for=("nobody",)` → `assertLogs` gets one warning
    naming `nobody`.
  - `test_approval_still_applies` (Review Focus 5):
    `Feature(..., approvals=(tool_name(t),), only_for=("editor",))` → `tool_name(t)` in
    `a.interrupt_on`.
- [ ] **Step 2: Run** `uv run python -m unittest tests.test_specialist_tools -v`. Expected: FAIL
  (`only_for` is an unexpected keyword).
- [ ] **Step 3: Implement.**
  - Add `only_for: tuple = ()  # agent names that alone get these tools`.
  - In `_assemble`:
    - main `tools` skips features with `only_for`;
    - collect `specialist = {name: [tools...]}` (disabled tools removed);
    - warn (`logging.getLogger(__name__).warning`) for names not in `agents`;
    - add every specialist tool name to the `denied` set of `general_purpose`, `researcher` and
      each `_spec` not named.
  - `_spec` gets `extra_tools=()` and `extra_prompt=""`:
    - an explicit list → `tools` is the list plus extras, unless `read_only`;
    - no list → `tools` is all main tools plus extras;
    - `system_prompt` is `agent.prompt + extra_prompt`.
  - The prompt sections of `only_for` features are blanked for the main prompt (same pattern as
    `_without_prompts_for_off_tools`).
  - `worker_factory` gets the same result, because it uses `_assemble`.
- [ ] **Step 4: Run** the test file, then the full suite. Expected: all OK.
- [ ] **Step 5: Commit** `git commit -m "Specialist-only tools: a feature's tools and prompt can go to named agents only"`

### Task 2: `send_file` with an explicit chat, and Office/PDF deliveries

**Files:**
- Modify: `src/deep_agents_demo/features/files/feature.py`
- Modify: `src/deep_agents_demo/features/files/validate.py`
- Modify: `src/deep_agents_demo/persistence/outputs.py` (`diff` only)
- Modify: `src/deep_agents_demo/startup/runtime.py` (`features()` passes `chat_of`)
- Test: `tests/test_files.py`, `tests/test_outputs.py`

**Interfaces:**
- Produces:
  - `make_send_file(backend, outputs, user, chat_of: Callable[[], str | None])`;
  - `DeliveredFilesNote(outputs, user, chat_of)`;
  - `files_feature(backend, outputs, user, mode="auto", chat_of=None)`;
  - `validate.BINARY_KINDS = ("docx", "xlsx", "pptx", "pdf")`;
  - `validate.BINARY_LIMIT`.
- In `runtime.features()`: `chat_of=lambda: scope.chat if scope is not None else None`.

- [ ] **Step 1: Write the failing tests.**
  - `tests/test_files.py`, chat:
    - `test_send_file_uses_chat_of_not_thread`: config `thread_id = json.dumps(["u","c"]) + ":plan:1"`
      and `chat_of=lambda: "c"` → saved in chat `c`;
    - `test_send_file_without_chat` (`chat_of` returns None) → today's "works only in a chat"
      message.
  - `tests/test_files.py`, files built in the test with `zipfile` / a minimal PDF:
    - a valid DOCX, XLSX, PPTX and PDF each pass `validate`;
    - `describe` gives `"2 sheets: A, B"` for XLSX, `"3 slides"` for PPTX and `"1 page"` for the
      minimal PDF;
    - refused, each with a message containing the stated words:
      - a renamed plain ZIP (`.docx` without `word/document.xml`): "not a Word document";
      - `.xlsx` holding `word/document.xml`: "not an Excel workbook";
      - truncated ZIP bytes: "can't be read";
      - `.pdf` not starting `%PDF-`: "not a PDF";
      - a file over `BINARY_LIMIT` (patch it small): "larger than";
      - a ZIP with `word/vbaProject.bin`: "macro-enabled" (Review Focus 1).
    - `test_xlsx_describe_caps_read` (Review Focus 2): a `xl/workbook.xml` of 5 MiB compressible
      junk → `describe` returns without reading more than 1 MiB (assert via a patched
      `ZipFile.open(...).read` size, or check that the result is the fallback "workbook").
  - `tests/test_outputs.py`:
    - `test_binary_diff`: two versions of `a.pdf` → `diff` returns `binary: 10 → 12 bytes`;
    - the send_file result for a second `.docx` version has
      `changes == "changed from v1: binary: 10 → 12 bytes"`.
- [ ] **Step 2: Run** `uv run python -m unittest tests.test_files tests.test_outputs -v`.
  Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
  - Replace `_chat(config, user)` with `chat_of()`. Keep the message text for None.
  - `validate`:
    - binary kinds skip the UTF-8/secret checks;
    - check with `zipfile.ZipFile(io.BytesIO(data)).namelist()` only;
    - refuse any name ending in `vbaProject.bin`;
    - `describe` reads at most 1 MiB of `xl/workbook.xml` (sheet `name="..."` attributes by
      regex) or counts `ppt/slides/slide\d+.xml` names;
    - PDF pages: `len(re.findall(rb"/Type\s*/Page[^s]", data))`, with "PDF" when 0.
  - `_changes` and `OutputStore.diff` return the binary line for `BINARY_KINDS`.
- [ ] **Step 4: Run** the two files, then the full suite. Expected: all OK.
- [ ] **Step 5: Commit** `git commit -m "send_file: the chat comes from the runtime, and Word, Excel, PowerPoint and PDF files can be delivered"`

### Task 3: Delivery key

**Files:**
- Modify: `src/deep_agents_demo/persistence/outputs.py` (`save`, `_rebuild`, record)
- Test: `tests/test_outputs.py`

**Interfaces:**
- Produces: `OutputStore.save(user, chat, name, data, caption="", key: str | None = None) -> OutputFile`.
  The index record gets `"key"` only when one is given.

- [ ] **Step 1: Write the failing tests:**
  - `test_same_key_same_bytes_returns_existing`: two saves with `key="r1"` → both are `version == 1`,
    and only one `.versions/a.md.v*` file exists;
  - `test_same_key_other_bytes_raises`: `ValueError`, with `"already used for a.md v1"` in the
    message;
  - `test_same_key_other_name_raises`: the same message;
  - `test_bad_key_raises`: `key="a b"` and `key="x"*129` → `ValueError`;
  - `test_key_survives_rebuild`: save with a key, write garbage to `.index.json`, save again with
    the same key and the same bytes → still v1, and the rebuilt record has `"key": "r1"`;
  - `test_concurrent_same_key` (Review Focus 3): 8 threads save the same key and bytes → exactly
    one version.
- [ ] **Step 2: Run** `uv run python -m unittest tests.test_outputs -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
  - Under `self.lock`:
    - validate the key (`re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", key)`);
    - look it up in the index: if found with the same name and the sha of `.versions/<name>.v<N>`
      equals the sha of `data`, return `_file` for it; otherwise raise.
  - On a new save, write `.versions/<name>.v<N>.key` (the key's text) after the version file and
    before the index.
  - `_rebuild` ignores `*.key` files when listing versions (`_VERSION` must not match them;
    check), and sets `"key"` from the sidecar when present.
- [ ] **Step 4: Run** the file, then the full suite. Expected: all OK.
- [ ] **Step 5: Commit** `git commit -m "Output store: an optional delivery key makes a repeated delivery return the saved version"`

### Task 4: Per-chat stores in one list

**Files:**
- Modify: `src/deep_agents_demo/persistence/chats.py`
- Modify: `src/deep_agents_demo/persistence/outputs.py` (`rename_chat`, `delete_chat` aliases)
- Test: `tests/test_threads.py`

**Interfaces:**
- Produces:
  - `chats.ChatStore` (`typing.Protocol`, `runtime_checkable` not required):
    `rename_chat(user, old, new)`, `delete_chat(user, chat)`;
  - optional attribute `thread_markers: tuple[str, ...]`;
  - `Chats(saver, agent, user, outputs=None, runs=None, attachments=None, stores=())`;
  - `Chats.markers() -> tuple[str, ...]`.
- The internal order of `self._stores`: outputs, attachments, each `stores` entry, then runs last.

- [ ] **Step 1: Write the failing tests** with a fake store that records calls and can raise:
  - `test_extra_store_joins_delete`: `delete("c")` calls `fake.delete_chat(user, "c")` before the
    checkpoints go;
  - `test_extra_store_joins_rename`: `rename("a","b")` calls `fake.rename_chat(user,"a","b")`;
  - `test_failing_store_undoes_rename`: the fake raises on rename → the checkpoints and outputs
    are back under `a`, and the `ValueError` says "nothing was changed";
  - `test_failing_store_keeps_chat_on_delete` (Review Focus 4): the fake raises once → the chat is
    still in `names()`, and the second `delete` succeeds;
  - `test_store_thread_markers_moved_and_deleted`: `fake.thread_markers = (":pipeline:",)`, plus a
    checkpoint on `thread_id(u,"a") + ":pipeline:1"`:
    - after `rename("a","b")` it is under `b`'s prefix;
    - after `delete("b")` it is gone;
  - the existing rename/delete tests stay green unchanged.
- [ ] **Step 2: Run** `uv run python -m unittest tests.test_threads -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
  - Build `self._stores` in the order above (runs last; its rename needs no undo, as today).
  - `delete` loops the stores, then `_orchestration_threads`, then the checkpoints.
  - `rename`: checkpoints, then each store, appending `lambda s=s: s.rename_chat(user, new, old)`
    to `undo` for all but the last.
  - `_move_checkpoints` and `_orchestration_threads` use `self.markers()`, which is
    `ORCHESTRATION_THREADS` plus each store's `getattr(s, "thread_markers", ())`, deduplicated.
  - `OutputStore.rename_chat = rename_thread` and `delete_chat = delete_thread` (keep the old names).
- [ ] **Step 4: Run** the file, then the full suite. Expected: all OK.
- [ ] **Step 5: Commit** `git commit -m "Chats: per-chat stores and their thread markers join rename and delete through one list"`

### Task 5: Workers bound to a pinned chat scope

**Files:**
- Modify: `src/deep_agents_demo/features/sandbox/scope.py` (`ChatScope.pinned`)
- Modify: `src/deep_agents_demo/core/assembly.py` (`worker_factory.make`)
- Modify: `src/deep_agents_demo/startup/runtime.py` (`Runtime.backend_for`; the attachments
  service uses it)
- Test: `tests/test_chat_folders.py`, `tests/test_orchestration.py`

**Interfaces:**
- Produces:
  - `ChatScope.pinned() -> ChatScope`: an instance of a frozen subclass `PinnedScope`, where
    assigning `user` or `chat` raises `AttributeError`; `pinned()` on a pinned scope returns
    itself.
  - `Runtime.backend_for: Callable[[ChatScope], backend] | None = None`.
  - `make(name, extra_middleware=(), backend=None)`.

- [ ] **Step 1: Write the failing tests:**
  - `test_pinned_refuses_changes`: `ChatScope("u","a").pinned()` → `p.chat = "b"` raises
    `AttributeError`, and `p.folder("/sandbox")` equals the live scope's folder.
  - `test_worker_with_pinned_backend_keeps_chat`: build `worker_factory` with a fake
    `backend_for(scope)` that records `scope.chat` on each `write`. Do this:
    1. call `make("general-purpose", backend=backend_for(live.pinned()))`;
    2. set `live.chat = "other"`;
    3. invoke one `write_file` through the worker's filesystem middleware (the same fake-model
       pattern as `tests/test_orchestration.py`).

    → the recorded chat is `"a"`.
  - `test_make_without_backend_uses_shared`: `make(name)` passes the factory's own backend to
    `FilesystemMiddleware`.
  - `test_runtime_backend_for`: `build_runtime` on the test resources → `runtime.backend_for` is
    callable, and returns a backend for a given scope.
- [ ] **Step 2: Run**
  `uv run python -m unittest tests.test_chat_folders tests.test_orchestration -v`.
  Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
  - `PinnedScope` overrides `__setattr__` after init.
  - `make` uses `backend or <factory backend>` for `FilesystemMiddleware`,
    `create_summarization_middleware` and `SkillsMiddleware`.
  - `build_runtime` sets `backend_for=lambda s: user_backend(setup, user, s)`.
  - `attachments_service` keeps its own factory, or reuses this one. It must stay behaviourally
    the same.
- [ ] **Step 4: Run** both files, then the full suite. Expected: all OK.
- [ ] **Step 5: Commit** `git commit -m "Pinned chat scope: workers can be bound to a frozen copy of the chat"`
