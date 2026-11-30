# Attach any file to a chat — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:**
- `/attach PATH` (or a supported path written in a message) copies any file into the chat's own folder, and makes a Markdown version of Office, PDF and HTML files with MarkItDown (inside the chat's jail in the sandbox).
- It records the upload in an app-side store the agent can't reach.
- It adds a short note to the message.

**Architecture:**
- Task 1: the app-side record store and settings, hooked into chat rename/delete.
- Task 2: the `Attachments` service (check → upload through the scoped backend → convert → record → note), plus the `list_attachments` tool.
- Task 3: the CLI wiring (`/attach`, auto-detected paths, `/attachments`, images also stored).

The tasks run in order. The controller then updates the README and runs the live checks.

**Tech Stack:** Python 3.13, deepagents 0.7 backends (`upload_files`, `execute`), MarkItDown (`markitdown[pdf,docx,xlsx,pptx]`), unittest.

**Spec:** `design/specs/2026-11-30-attach-files-design.md`

## Global Constraints

- Commit messages: ONE line, no trailer (never `Co-Authored-By`). Never read, print or edit `.env`. Tests are offline: never run MarkItDown for real in unit tests, and never touch the real sandbox. Full suite: `uv run --no-sync python -m unittest discover -s tests` must be OK.
- Settings, read like the other settings in `config.py`, with env names exactly:
  - `ATTACH_MAX_MB` (int, default 50);
  - `ATTACH_MARKDOWN_MAX_MB` (int, default 5);
  - `ATTACH_CONVERT_TIMEOUT` (int seconds, default 300).
  - Invalid values are config errors.
- Converted kinds: `pdf`, `docx`, `xlsx`, `pptx`, `html`.
- Auto-detected extensions in a message: `.pdf .docx .xlsx .pptx .csv .tsv .txt .md .json .html .png .jpg .jpeg`.
- Sandbox conversion command, run with the scoped backend's `execute` inside the chat folder, with timeout `ATTACH_CONVERT_TIMEOUT`, every path `shlex.quote`d, and stored names relative to the chat folder (`uploads/<stored>`):
  `uv run --with "markitdown[pdf,docx,xlsx,pptx]" markitdown <uploads/stored> -o <uploads/stored>.md`
- Upload path inside the chat folder: `uploads/<stored_name>`.
  - `stored_name` is the attached file name, made safe: letters, digits, `.`, `_`, `-`; other characters become `_`; at most 100 characters.
  - Clashes become `name-2.ext`, `name-3.ext`, ...
- The note line, exactly:
  - `[Attached file {id}: {name} ({KIND}, {size}) at {path}; readable text: {md_path} ({md_size})]`
  - or `[Attached file {id}: {name} ({KIND}, {size}) at {path}; no readable text: {reason}]` when conversion failed or was empty;
  - or `[Attached file {id}: {name} ({KIND}, {size}) at {path}]` for kinds that aren't converted.
  - `{KIND}` is upper-case; sizes use the existing `_size` style (e.g. "2.1 MB", "48.0 KB").
- Record store root: `data/attachments/<user part>/<chat part>/index.json`, using `persistence/outputs.py`'s `_part` and `.owner` conventions.
- Record fields:
  - `id` (`a1`, `a2`, ... per chat);
  - `name`, `stored_name`, `kind`, `bytes`, `sha256`, `path` (relative to the chat folder);
  - `markdown`: `{path, bytes, sha256, status, warnings, truncated}` or null, where `status` is one of `ok`, `failed`, `empty`;
  - `attached_at` (ISO UTC).

## Review Focus

1. A host file whose name contains `../`, quotes, `$()`, newlines or a leading `-` must never escape the chat's `uploads/` folder or inject shell: it must be stored under a safe name. Test in Task 2.
2. A file whose extension lies about its type (an `.exe` renamed `.pdf`, a text file named `.docx`): the kind comes from the content sniff. It is refused or stored as unconverted `binary`, and never handed to a converter as the wrong type. Test in Task 2.
3. Conversion hangs or produces a huge file: the timeout and the Markdown size cap hold. The record says `failed` or `truncated`, and the chat keeps working. Test in Task 2.
4. `/rename` and `/delete` of a chat with attachments: the records follow or go, as with OutputStore (folder moves are already handled by ChatFolders). Test in Task 1.
5. Another chat or another user calling `list_attachments`, or reading a record by id, gets nothing. Test in Task 2.

---

### Task 1: Attachment record store, settings, chat hooks

**Files:**
- Create: `src/deep_agents_demo/persistence/attachments.py`
- Modify: `src/deep_agents_demo/config.py` (`AttachSettings`, env parsing)
- Modify: `src/deep_agents_demo/persistence/chats.py` (`Chats(..., attachments=None)`: delete and rename like outputs, inside the rename undo chain)
- Modify: `startup/resources.py` / `startup/runtime.py` (build one `AttachmentStore(settings.paths.data / "attachments")`, pass it to `Chats`, expose it as `runtime.attachments_store`)
- Test: `tests/test_attachments_store.py`, plus additions to `tests/test_chats*.py` (find the existing Chats rename/delete tests)

**Interfaces:**
- Produces:
  - `AttachmentStore(root: Path)` with:
    - `add(user, chat, record: dict) -> dict`: assigns the next `id` and `attached_at`, then saves;
    - `list(user, chat) -> list[dict]` and `get(user, chat, id) -> dict | None`;
    - `rename_chat(user, old, new)` and `delete_chat(user, chat)`.
  - `config.AttachSettings(max_mb=50, markdown_max_mb=5, convert_timeout=300)` on `Settings.attach`.

- [ ] **Step 1: Failing tests.**
  - Ids go `a1`, `a2` per chat, and restart at `a1` in another chat.
  - `list`/`get` return only that user's and chat's records, so another user with the same chat name gets nothing.
  - Records survive a new store instance (persisted).
  - `rename_chat` moves the records and `delete_chat` removes them.
  - Look-alike user names don't share a folder (`.owner`).
  - `Chats.delete` and `Chats.rename` call the store; a failing later step in rename undoes the attachments step.
  - Settings: defaults, env overrides, and an invalid value is a config error.
- [ ] **Step 2: Run them, confirm they fail.**
- [ ] **Step 3: Implement.** Write `index.json` atomically (temp file plus replace), under a lock like `OutputStore`.
- [ ] **Step 4: Focused tests, then the full suite: OK.**
- [ ] **Step 5: Commit** `"Attachments: app-side record store per user and chat, settings, kept in step with chat rename and delete"`.

---

### Task 2: Attachments service, conversion, note, `list_attachments` tool

**Files:**
- Create: `src/deep_agents_demo/features/attachments/__init__.py`, `features/attachments/service.py`, `features/attachments/feature.py`
- Modify: `startup/runtime.py` (build `Attachments` with the scoped backend, the store, the settings, the user, the runtime's `ChatScope` and the mode; add the feature in `features()`)
- Modify: `pyproject.toml` / `uv.lock`: add `markitdown[pdf,docx,xlsx,pptx,html]` (check which extras exist; html may need none) as a normal dependency for local-mode conversion
- Test: `tests/test_attachments.py`

**Interfaces:**
- Consumes: Task 1's `AttachmentStore` and `AttachSettings`; the scoped backend (`upload_files`, `execute`); `ChatScope`; `chat_files.local_chat_folder` for local mode; `scope.chat_folder` for the sandbox.
- Produces:
  - `Attachments.attach(path: Path) -> dict`: a record, with `note` added (not stored).
  - `Attachments.list() -> list[dict]` for the current chat.
  - `Attachments.read_bytes(record) -> bytes` through the backend.
  - `AttachError(ValueError)` with a user-facing reason.
  - The tool `list_attachments()` returns the current chat's records as JSON: id, name, kind, bytes, path, markdown path and status. It never includes other chats.

- [ ] **Step 1: Failing tests,** with a fake backend recording uploads and executes, and a fake local converter.
  - **Size and file checks:**
    - over `ATTACH_MAX_MB` → `AttachError` "larger than 50 MB";
    - a missing file or a folder → `AttachError`.
  - **Sniffing:**
    - `%PDF-` → pdf;
    - a ZIP with `word/document.xml` → docx, `xl/` → xlsx, `ppt/` → pptx;
    - PNG/JPG signatures → png/jpg;
    - valid UTF-8 with `.csv`/`.tsv`/`.txt`/`.md`/`.json`/`.html` → that kind;
    - anything else → `binary`, stored but not converted;
    - an `.exe` renamed `.pdf` → `binary`, never converted.
  - **Safe names:**
    - `../../x.pdf`, `a b$(rm).pdf`, `-rf.pdf` and a newline in the name all upload to `uploads/<safe>` inside the chat folder;
    - the upload path never contains `..`, and every executed command has the paths quoted;
    - a clash becomes `-2`, `-3`.
  - **Conversion (sandbox):** the exact command with the timeout. A zero exit with a non-empty `.md` → `status ok` with the md bytes and sha256 (read back via `download_files`).
    - non-zero exit → `failed` with the first output line as the reason;
    - an empty `.md` → `empty`, with "no text layer (scanned PDF?)" for PDFs;
    - an `.md` over `ATTACH_MARKDOWN_MAX_MB` → truncated to the cap with an appended line `\n\n[Truncated: the full text is longer than {N} MB.]`, re-uploaded, `truncated: true`.
  - **Local mode:** the converter is called in a subprocess with the timeout (inject a fake). A timeout → `failed` "timed out after 300 s".
  - **Notes:** the exact note texts for the ok, failed and not-converted cases.
  - **Scope:**
    - `list_attachments` returns only the current chat's records;
    - after the scope changes to another chat, the earlier records are not listed;
    - another user's store is never read.
  - **Pinned chat:** `attach` pins the chat at its start; a scope change mid-call doesn't move the record.
- [ ] **Step 2: Run them, confirm they fail.**
- [ ] **Step 3: Implement.**
  - **Sandbox mode:** upload via the scoped backend to `<chat folder>/uploads/<stored>`, then `execute` the conversion with `cd` implied (the jailed execute already runs in the chat folder; use relative `uploads/...` paths).
  - **Local mode:** write through the scoped backend to `/chat-files/uploads/<stored>`, and convert in a subprocess (`python -m markitdown` or the `markitdown` console script) on the real file path under `demo_workspace/chats/...`.
  - **`SANDBOX_ISOLATION=none`:** upload to `/sandbox/uploads/<chat>/<stored>` and convert with an unjailed `execute` there (it is shared by design).
  - **Feature prompt:** for attachments, read the `.md` with `read_file` (in pages for big files), use the original path in scripts, never paste whole files back, and call `list_attachments` to find earlier files.
- [ ] **Step 4: Focused tests, then the full suite: OK.**
- [ ] **Step 5: Commit** `"Attachments: upload any file into the chat folder, convert Office and PDF to Markdown in the chat's jail, list_attachments"`.

---

### Task 3: CLI wiring

**Files:**
- Modify: `src/deep_agents_demo/ui/cli/repl.py` (`ChatSession`: `attach`, `pending`, the message builder, the commands)
- Modify: `src/deep_agents_demo/features/images/uploads.py` only if needed to share path detection
- Test: the existing repl/CLI tests, plus `tests/test_attachments_cli.py`

**Interfaces:**
- Consumes: Task 2's `Attachments` (on the runtime as `runtime.attachments`), `AttachError`, the record `note`.
- Produces:
  - `/attach PATH` attaches for the next message and says `Attached {name} ({KIND}, {size}){conversion}.`, where `{conversion}` is `"; readable text ready"`, `"; no readable text: {reason}"` or `""`.
  - `/attachments` lists this chat's records (`id  name  kind  size  text`).
  - Paths written in a message with the auto-detected extensions are attached, as for images today: quoted paths for spaces, and only existing files.
  - Images still go to the model inline as today, and are also stored as attachments.

- [ ] **Step 1: Failing tests.**
  - `/attach` with a fake service shows the confirmation, and the next message content contains the record's note line.
  - Two attachments → two notes in order.
  - An `AttachError` → `Not attached: {reason}.` and nothing is pending.
  - A message naming `"C:\data\sales report.csv"` (an existing temp file) attaches it.
  - A non-existing path is left as text.
  - An image path both attaches the image as today (image block) and stores it (note present).
  - `/attachments` lists the records; with no records it says `No files attached in this chat.`
  - With no sandbox and no attachments service (e.g. a feature disabled), `/attach` says `Files can't be attached here.`
- [ ] **Step 2: Run them, confirm they fail.**
- [ ] **Step 3: Implement,** reusing the image flow's `pending` and path parsing.
- [ ] **Step 4: Focused tests, then the full suite: OK.**
- [ ] **Step 5: Commit** `"CLI: /attach and attached file paths in messages, /attachments"`.

---

After the tasks, the controller:
- updates the README (attaching files, limits, local-mode conversion runs on the host, settings table, `.env.example`);
- runs the live checks: a CSV plotted with `uv run --with pandas --with matplotlib`; a DOCX and a PDF read from their `.md`; a second chat unable to read the first chat's upload.
