# Shared prerequisites for the backlog specs — design

Items 2–4 of `design/backlog/recheck-2026-11-30.md`. Item 1 (attach files) shipped as v0.6.0.
These are three small, independent changes on one branch. Each is plumbing the document-editor
and pipeline specs need. Nothing here adds a user-visible feature, apart from Office and PDF files
being deliverable with `send_file`.

## Why

Both backlog specs add a specialist agent with its own tools. They deliver Office and PDF files,
and keep per-chat data that must follow `/rename` and `/delete`. Today:

- **Tools.** Every feature tool reaches the main agent and every subagent without a tool list.
  `MAIN_ONLY` (core/assembly.py) is the only exception, and it hides tools from all subagents.
- **`send_file`:**
  - It finds the chat by parsing the run's thread id, which fails on `:plan:`/`:room:`/`:swarm:`
    threads.
  - It accepts only text and images.
  - Every call makes a new version, so a retried delivery is duplicated.
- **Per-chat data.** `Chats.rename`/`delete` call three stores by name (outputs, attachments,
  runs). The marker list `ORCHESTRATION_THREADS` is a constant.
- **Chat scope.** `ChatScope` is mutable: the REPL changes it on `/switch`. Runners read it live.
  That is harmless today, because runners run inside the turn. It is not harmless for anything
  that runs in the background.

## Goals

1. **Specialist-only tools:** a feature tool can be given to named agents only.
2. **`send_file`:**
   - an explicit user and chat;
   - DOCX, XLSX, PPTX and PDF deliveries;
   - an idempotent delivery key that survives an index rebuild.
3. **Chat hooks:**
   - per-chat stores and thread markers registered in one list;
   - a way to build workers bound to a pinned copy of the chat scope.

## Non-goals

- The specialists themselves, a document engine, or a pipeline runner.
- Moving the sandbox/local chat folders (`ChatFolders`) into `Chats`. They report problems as
  warnings, not errors, and stay in the CLI as today.
- Diffs or previews of Office/PDF content.

## Approaches

- **Specialist-only tools:**
  - *A field on the feature, `only_for: tuple[str, ...]` (chosen).* It sits next to the tools,
    and assembly applies it in one place.
  - *A second constant beside `MAIN_ONLY`.* It needs editing core for every specialist.
- **Chat hooks:**
  - *A list of stores with a small protocol (chosen).* It is one loop, with undo in reverse.
  - *Keep adding named arguments to `Chats`.* Every new store then edits `Chats` and its rename
    undo code.
- **Delivery key:**
  - *A sidecar file per version (chosen).* `_rebuild` reads it back.
  - *A separate SQLite table.* That is a second store to keep in step with the files on disk.

## Design

### 1. Specialist-only tools

- **The field.** `Feature` gets `only_for: tuple[str, ...] = ()`.
- **Who sees the tools.** When it is non-empty:
  - the feature's tools are left out of the main agent's tools;
  - they are added to the denylist of every subagent not named in it;
  - a named agent gets them on top of its own `tools:` list, or on top of what it inherits when
    it has no list.
- **Prompts.** A specialist-only feature's prompt section goes to the named agents' prompts, not
  the main agent's.
- **Unknown names.** A name that no loaded agent has is logged once at assembly. The tools then
  reach nobody.
- **Read-only agents.** A `read_only` agent named in `only_for` still gets only `READ_ONLY` tools.
  Read-only wins.
- **Disabled tools.** `DISABLED_TOOLS` still applies to these tools.

### 2. `send_file`

- **Explicit chat.**
  - `make_send_file(backend, outputs, user, chat_of)` takes `chat_of: Callable[[], str]`. The
    runtime passes `lambda: scope.chat`.
  - The thread id is no longer parsed. `DeliveredFilesNote` uses the same `chat_of`.
  - A run outside a chat (no scope) keeps today's message.
- **Office and PDF.**
  - `ALLOWED` gains `.docx .xlsx .pptx .pdf`.
  - Each is checked by content:
    - a PDF starts with `%PDF-`;
    - an Office file is a ZIP whose `[Content_Types].xml` exists, with `word/document.xml`,
      `xl/workbook.xml` or `ppt/presentation.xml` matching its extension;
    - a corrupt ZIP is refused, with the reason.
  - The limit is 50 MB (`BINARY_LIMIT`).
  - `describe` gives the page count for PDF (count of `/Type /Page` objects, best effort), sheet
    names for XLSX, slide count for PPTX, and nothing for DOCX.
  - Binary kinds get no secret scan (as for images).
  - `_changes` and `OutputStore.diff` say `binary: <old> → <new> bytes` instead of a line diff.
- **Delivery key.**
  - Signature: `OutputStore.save(user, chat, name, data, caption="", key: str | None = None)`.
  - A key is 1–128 characters from `[A-Za-z0-9._:-]`.
  - The same key and the same name with the same bytes returns the version already saved.
    Nothing new is written.
  - The same key with another name, or with other bytes, raises `ValueError("delivery key ...
    already used for <name> v<N>")`.
  - The key goes in the index record, and in a sidecar `.versions/<name>.v<N>.key`. The sidecar
    is written before the index, and `_rebuild` reads it.
  - `send_file` doesn't expose the key to the model. It is an API for the specialists' own
    delivery code.
  - Lookup is per chat, under the store's lock.

### 3. Chat hooks

- **Protocol.** A `ChatStore` (typing.Protocol) has:
  - `rename_chat(user, old, new)`;
  - `delete_chat(user, chat)`;
  - an optional `thread_markers: tuple[str, ...]`.
- **`Chats`.** It takes `stores: Sequence[ChatStore] = ()`.
  - The existing `outputs`, `runs` and `attachments` arguments stay, and are turned into entries
    of that list. `OutputStore` gets `rename_chat`/`delete_chat` aliases.
  - Delete runs every store, then the orchestration threads, then the checkpoints. That is
    today's order, with the runs store last among the stores.
  - Rename runs checkpoints, then each store in order, with the runs store last (it needs no
    undo). A failure undoes in reverse, with today's two messages.
- **Thread markers.** They are the base `ORCHESTRATION_THREADS` plus every store's
  `thread_markers`. Both delete and the checkpoint move in rename use them.
- **Pinned scope.** Workers share the runtime's backend, and that backend reads the live
  `ChatScope`, so a runner can't simply keep a copy. Today that's safe: runners run inside the turn,
  and the REPL can't `/switch` until the turn ends. The pieces for background runners:
  - `ChatScope.pinned() -> ChatScope`, a frozen copy that refuses to be changed;
  - `Runtime.backend_for(scope)`: this user's backend bound to a given scope. It is the factory
    the attachments service already uses, lifted to the runtime.
  - `worker_factory(..., backend=...)` per call: `make(name, extra_middleware=(), backend=None)`.
    `None` keeps the shared backend, so current runners are unchanged. A background runner
    passes `runtime.backend_for(scope.pinned())`.
  - A test proves a worker made with a pinned backend keeps writing to its chat's folder after the
    live scope changes.

## Calls I made

- Binary limit 50 MB, the same as `ATTACH_MAX_MB`.
- `send_file` keeps no key parameter for the model. Retries by the model are rare, and the key's
  users are code paths.
- `ChatFolders` stays outside `Chats` (see Non-goals).
- The base markers stay in the constant, so existing imports keep working.

## Tests

- **Assembly.**
  - Main agent and other subagents don't get an `only_for` tool, and the named agent does.
  - Read-only still wins.
  - `DISABLED_TOOLS` still applies.
  - The prompt section moves.
- **`send_file`:**
  - delivers to `chat_of()` from a `:plan:` thread config;
  - accepts a real DOCX/XLSX/PPTX/PDF made in the test;
  - refuses a renamed ZIP, a mismatched Office kind and a corrupt ZIP;
  - gives a binary change line.
- **Delivery key:**
  - repeating it with the same bytes keeps the version;
  - another name or other bytes raises;
  - the key survives a corrupted index (`_rebuild`).
- **Chats:**
  - a fake store joins rename and delete;
  - its failure undoes the earlier steps;
  - its thread markers are moved and deleted.
- **Pinned scope:**
  - `pinned()` refuses changes;
  - a worker made with `backend_for(pinned)` keeps its folder after `scope.chat = "other"`.
