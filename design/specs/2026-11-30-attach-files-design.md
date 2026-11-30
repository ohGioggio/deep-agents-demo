# Attach any file to a chat — design

Step 2 after per-chat folders (v0.5.0). It is the shared foundation for the two backlog specs
(`design/backlog/`), as their re-check says (`design/backlog/recheck-2026-11-30.md`).

## Why

The agent can only be handed PNG and JPG images today. A CSV to plot, a PDF to summarize, or a
Word, Excel or PowerPoint file to read can't reach it without the model copying bytes through its
context, which is slow, costs tokens and breaks on binaries. The user wants to give the agent any
file. It should land in the chat's own folder, be private to that chat, cost no tokens, and,
for Office files and PDFs, come with a readable Markdown version. The document-editor and
pipeline specs will build their imports on the same upload records.

## Goals

- `/attach PATH` (and a supported file path written in the message) attaches a file for the next
  message.
- The original is copied byte for byte into the chat's folder:
  - sandbox: `/sandbox/<user>/<chat>/uploads/` (in the jail);
  - local mode: `/chat-files/uploads/`;
  - `SANDBOX_ISOLATION=none`: `/sandbox/uploads/<user>/<chat>/` (the user and chat folder names follow the
    same safe-name and hash rule as the chat folders, so two users with the same chat name don't collide).
- PDF, DOCX, XLSX, PPTX (and HTML) also get `<name>.md`, made with MarkItDown.
- The message carries a short note per file, not the content. The agent reads the original or the
  Markdown with its usual tools, and scripts (e.g. `uv run --with pandas`) can use the original
  directly.
- One app-side record per upload, the reusable API for the backlog specs.

## Non-goals

- Editing Office files (the document-editor spec).
- OCR of scanned PDFs: MarkItDown without its Azure extras gives no text for them, so we say so.
- Indexing into `search_docs`: that index is global, shared by every user.
- Attaching from another chat.

## Decided (user)

- **Conversion runs inside the chat's jail** when there is a sandbox (2026-11-30). A hostile file
  can only reach that chat's folder.
  - It runs as `uv run --no-project --with "markitdown[pdf,docx,xlsx,pptx]==0.1.9" markitdown <file> -x <ext> -o <file>.md`
    in the chat folder, where `<ext>` is the sniffed kind (`pdf`, `docx`, `xlsx`, `pptx`, `html`). The version is
    pinned exactly, here and in `pyproject.toml`.
  - The first conversion in a chat downloads MarkItDown, because the uv cache is per chat.
- MarkItDown, not "anydocs" (there is no such package on PyPI) and not Docling (it needs ML models
  and is much heavier).

## How it works

1. **Attach on the CLI.**
   - `/attach PATH`, or a path written in the message. A path is picked up automatically only for
     the supported extensions; quote it if it has spaces, as for images today.
   - The app reads the file from the user's machine. The model never picks a host path.
   - Checks before upload:
     - it exists and is a regular file;
     - size ≤ `ATTACH_MAX_MB` (default 50);
     - the type is sniffed from its content where possible (PDF, ZIP-based Office, PNG/JPG),
       otherwise it must be UTF-8 text for text kinds.
   - Images keep today's behaviour: scaled and sent to the model. Their original is also stored
     as an attachment.
2. **Upload.**
   - The whole attach works through one backend bound to a copy of the chat scope made at its start
     (upload, conversion, read-back, re-upload), so a `/switch` meanwhile changes nothing.
   - In the sandbox the bytes are sent in 2 MiB chunks to a temporary file, moved into place, and checked
     with `sha256sum` against the local digest; a mismatch is an upload error.
   - The bytes go through the scoped backend's `upload_files` to `<chat folder>/uploads/<safe
     name>`, inside the jail in the sandbox.
   - If the name is already taken (a record, or a file the agent made there) it becomes `name-2.ext`, `name-3.ext`, ...; nothing is
     overwritten.
3. **Convert** (Office, PDF, HTML only).
   - In the sandbox: a jailed `execute` of the MarkItDown command, with a timeout of
     `ATTACH_CONVERT_TIMEOUT` s (default 300).
   - In local mode: MarkItDown in the app, in an isolated subprocess (`python -I -m markitdown`, only
     PATH/temp/locale/home variables, the chat's folder as cwd, no stdin) with the same timeout and the output
     capped to 64 KB. `markitdown[...]` stays a normal, pinned dependency (local mode needs it; one install). This is the one place untrusted parsing
     runs unconfined, and only when there is no sandbox. The README says so.
   - Output larger than `ATTACH_MARKDOWN_MAX_MB` (default 5) is truncated, with a note at the end
     and `truncated: true` in the record. The converted file is never read whole: its size is checked
     first and at most the cap plus one byte is read, then cut at a UTF-8 boundary.
   - A failed or empty conversion keeps the original, records `status: failed` or `empty` with
     the reason ("scanned PDF: no text layer" when the PDF has no text), and the note says so.
4. **Record** in an app-side store, out of the agent's reach:
   `data/attachments/<user_folder>/<chat>/index.json`, using the same `_part` / `.owner` naming as
   `data/outputs`. Each record holds:
   - `id`: short, stable within the chat (`a1`, `a2`, ...);
   - `name` (as attached), `stored_name`, `kind`, `bytes`, `sha256`;
   - `path` (relative to the chat folder);
   - `markdown`: `{path, bytes, sha256, status, warnings, truncated}` or null;
   - `attached_at`.

   Paths are relative to the chat folder, so `/rename` (which moves the folder) keeps them valid.
   The store joins `Chats.rename`/`Chats.delete`, like `OutputStore`.
5. **The note in the message**, one line per file:
   `[Attached file a2: report.pdf (PDF, 2.1 MB) at /sandbox/u/c/uploads/report.pdf; readable
   text: /sandbox/u/c/uploads/report.pdf.md (48 KB)]`, or `...; no readable text: <reason>]`.
   The paths are absolute (the chat folder, `/chat-files`, or the shared folder); the records keep them
   relative. The original name is shown with control characters and brackets replaced by `_`, cut to 80
   characters, so it can't forge a note.
   The feature prompt tells the agent: read the `.md` with `read_file` (in pages for big files);
   use the original path in scripts; never paste whole files back.
6. **Agent tool `list_attachments()`**: this chat's records (id, name, kind, size, paths, status),
   so the agent can find files from earlier turns. It is read-only. There's no tool for the model
   to attach host files.
7. **API for later features** (`features/attachments/store.py`):
   - `AttachmentStore(data, user)` with `add(chat, ...)`, `list(chat)`, `get(chat, id)`,
     `rename_chat`, `delete_chat`;
   - `Attachments` service with `attach(path) -> Record` (check, upload, convert, record), bound to
     the runtime's backend and a pinned `ChatScope` copy;
   - `read_bytes(record)` through the scoped backend.

   The document-editor's `artifact_import` and the pipeline's `{kind: "attachment", id}` input
   use these.
8. **`/files`**: unchanged (it lists deliveries). A new `/attachments` lists this chat's uploads.

## Approaches considered

- **Where conversion runs:**
  - in the chat's jail (chosen by the user);
  - in the app on the host (faster, but unconfined parsing of untrusted files).
- **How the agent gets the content:**
  - a note plus reading on demand (my call): costs no tokens until needed and works for big
    files;
  - inlining the Markdown in the message: simple, but floods the context and breaks on large
    files.
- **Library:** MarkItDown (chosen); Docling (better PDF layout and OCR, but heavy ML
  dependencies); per-format libraries (more code, same result).

## Calls I made

- Limits:
  - `ATTACH_MAX_MB` 50;
  - `ATTACH_MARKDOWN_MAX_MB` 5;
  - `ATTACH_CONVERT_TIMEOUT` 300 s.
- Supported for auto-detection in messages: `.pdf .docx .xlsx .pptx .csv .tsv .txt .md .json .html
  .png .jpg .jpeg`. Any other file can still be attached with `/attach`; it is stored with no
  conversion.
- Local-mode conversion runs on the host (there's no jail there), in a subprocess with timeout and
  size caps.
- The record store is per user and chat, in `data/attachments/`, outside the agent's reach.
- A `list_attachments` tool and an `/attachments` command.
- Images: keep inline sending and also store the original.
- Auto-detected paths: only existing files with a supported extension, as for images today.
- Daytona with `SANDBOX_ISOLATION=none`: uploads under `/sandbox/uploads/<user>/<chat>/`, with no
  isolation (as documented for none).

## Tests

- **Unit:**
  - checks and sniffing;
  - name clashes;
  - the record store (add/list/get, rename/delete with the chat);
  - the note text;
  - conversion command building and its failure, empty and truncated paths (fake backend);
  - local-mode conversion with a fake subprocess;
  - `list_attachments` scoped to the chat;
  - another chat or user can't see the records.
- **Live:**
  - attach a CSV and have the agent plot it with `uv run --with pandas --with matplotlib`;
  - attach a DOCX and a PDF and have the agent answer from the `.md`;
  - a second chat can't read the first chat's upload.
