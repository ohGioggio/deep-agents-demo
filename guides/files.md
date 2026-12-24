# Files: delivered, images, attached

This guide explains how files go in and out of a chat: what the agent delivers, how to show it a picture, and how to attach a document.

## Files the agent delivers

Ask for something you will keep (a document, a report, a dataset, a page) and the agent writes it to a file and delivers it in the chat, with a sentence or two about it. Questions and explanations are still answered in the chat.

```text
[parks] You: Write a short document about the sandbox policy.
...
[file] sandbox-policy.md  v1  4.2 KB  ->  data/outputs/demo-user/parks/sandbox-policy.md
I wrote sandbox-policy.md: what the sandbox allows, what it blocks, and how to change it.

[parks] You: Make the intro shorter.
...
[file] sandbox-policy.md  v2  3.9 KB  ->  data/outputs/demo-user/parks/sandbox-policy.md
```

**How it works.** The agent writes the file with its usual tools (`write_file`, `edit_file`, or code in the sandbox), then calls `send_file`, which reads it through the same backend (local files, OpenShell or Daytona alike), checks it and keeps a copy.

**Types and checks.** Each file is checked before it is kept:

| Types | Checked | Largest |
| --- | --- | --- |
| `.md`, `.txt`, `.tex` | UTF-8 text, not empty, no credentials | 5 MB |
| `.csv`, `.json`, `.svg`, `.html` | the same, plus: rows with equal columns, valid JSON, valid SVG, HTML tags | 5 MB |
| `.png`, `.jpg`, `.jpeg` (made by code) | a real PNG or JPEG, by its content | 20 MB |
| `.docx`, `.xlsx`, `.pptx` | a real Office file, by its content; no macros; no outside links that load on opening | 50 MB |
| `.pdf` | a real PDF; no scripts, launch actions or actions that reach another machine | 50 MB |

In a Word file, fields that load content from outside the file are taken out before it is kept; what they last showed stays.

**Refused PDFs.** A PDF is also refused when it can't be checked: it is damaged, it packs its objects in a way the check doesn't read, or it is too large or complex.

**Versions.** Sending the same name again in a chat keeps the old version and delivers the next one. Files live in `data/outputs/<user>/<chat>/` (every version in `.versions/`), outside the agent's workspace, so a delivered version can't be changed afterwards. Deleting or renaming a chat deletes or moves its files.

**Listing.** `/files` in the chat, or `uv run deep-agents-demo --user <name> --list-files <chat>`. `/files diff NAME [V1 V2]` compares two versions of a text file.

**Setting.** `FILE_OUTPUT=auto` (the agent decides), `always` (every answer longer than a few lines) or `never` (no files).

Only the main agent delivers files; subagents and plan workers hand their work back to it. Files never need approval: `send_file` only copies a file the agent already wrote to a place it can't write.

### Limits of the checks

- The PDF check is best effort. It can't be complete: a PDF reader may decode things the check doesn't.
- A PDF with image streams in ASCII85 (reportlab's default) can be refused by mistake.
- Only text files are scanned for credentials; images, Office files and PDFs are not.
- The scan refuses known key formats and card numbers, not a password that is only named as one.
- Word fields are looked for in the usual parts of a Word file only.
- A file with a long number that passes the check for a payment card is refused as holding a credential.

## Images: show the agent a picture, let it check its own

The chat model must accept images (the NVIDIA `...-vl-...` models do).

Write a PNG or JPG path in your message (quote it if it has spaces), or use `/image PATH` before the message:

```text
You: What's wrong with this chart? C:/Users/me/Desktop/sales.png
Attached sales.png (PNG, 64.0 KB) from C:\Users\me\Desktop\sales.png.
```

- **Checked and kept small.** Images are recognised by their contents, not their name. A file is refused if it is not a PNG or JPEG, is over 20 MB, has too many pixels to open safely, or can't be read. Images larger than 1568 px are scaled down.
- **Saved.** A copy goes to `demo_workspace/uploads/<user>/`, so the agent can open it again later (`/history` shows `[Attached image: ...]`). It is also stored with the chat's [attached files](#attaching-files).
- **The agent checks what it draws.** `read_file` returns images to the model, and the agent is told to open every image or chart it creates and fix it if labels overlap, parts are cut off or it's empty.
- **Only recent images are resent.** Each image costs many tokens on every model call, so only the last three messages with images are sent to the model; older ones become a note, and the agent can open the file again.

## Attaching files

Give the agent a PDF, a Word, Excel or PowerPoint file, a web page, a CSV or a text file. It gets a copy in the chat's own folder, plus readable text for the formats it can't open as they are.

```text
/attach ./notes.pdf
```

- **Attach** with `/attach PATH` before your message, or write the path in the message. A path is found when it has a folder part (`./notes.md`, `C:\data\sales.csv`, `/home/me/plan.pdf`) or is in quotes (`"sales report.csv"`). A bare name such as `README.md` is *not* attached, so "update README.md" stays plain text; only a bare image name (`chart.png`) is. A URL never is. The confirmation shows the file it found: `Attached plan.pdf (PDF, 1.2 MB) from C:\data\plan.pdf; readable text ready.`
- **Checked by content, not name.** A renamed program is stored as `binary` and never converted. Anything over `ATTACH_MAX_MB` (50) is refused. Names are made safe (letters, digits, `.`, `_`, `-`); a clash becomes `name-2.ext`, and nothing the agent made is overwritten.

### Where it lands

| Setup | Folder the agent sees |
| --- | --- |
| OpenShell, one folder per chat | `uploads/` in the chat's folder |
| OpenShell or Daytona, shared folder (`SANDBOX_ISOLATION=none`) | `uploads/<user>/<chat>/` |
| No sandbox | `/chat-files/uploads/` |

Your message carries a note per file, such as `[Attached file a1: plan.pdf (PDF, 1.2 MB) at /sandbox/me/parks/uploads/plan.pdf; readable text: /sandbox/me/parks/uploads/plan.pdf.md (84.0 KB)]`. The agent reads the Markdown with `read_file`, in pages for a big one, and uses the original in code.

### Conversion to Markdown

[MarkItDown](https://github.com/microsoft/markitdown) converts `pdf`, `docx`, `xlsx`, `pptx` and `html`. `csv`, `tsv`, `txt`, `md` and `json` are stored as they are; images also go to the model inline.

- **With a sandbox** it runs there (with OpenShell per-chat folders, inside the chat's jail). The first conversion in a chat downloads MarkItDown, so it takes longer.
- **Without a sandbox** it runs on your machine, in a separate isolated process with a small environment (no API keys). That is the one place a file you attach is parsed outside a sandbox, so attach files you trust.
- **The `attach` extra.** Local conversion needs MarkItDown on your machine: `uv sync --locked --extra attach`. Without it, a local PDF or Office file is still stored, with a note that it has no readable text. It is an extra because MarkItDown pulls in onnxruntime (about 120 MB) and has no wheels for Intel macOS or Alpine.
- **Limits.** The readable text is kept up to `ATTACH_MARKDOWN_MAX_MB` (5) and then cut, with a note at the end. A conversion stops after `ATTACH_CONVERT_TIMEOUT` seconds (300). A scanned PDF has no text layer, so it gives no text; the note says so.

### Lists, renames and shared folders

- `/attachments` lists this chat's files (id, name, kind, size, text status), and the agent has a `list_attachments` tool for the same list.
- `/rename` moves the records with the chat and `/delete` removes them. Attached files stay in their own chat: you can't attach one from another chat, and switching chat drops files you attached but haven't sent yet (the files stay in the first chat).
- With `SANDBOX_ISOLATION=none`, `/delete` removes a chat's records but the files stay in the shared folder.
- Daytona only runs shared: its files land in `/home/daytona/uploads/<user>/<chat>/`, and a PDF or Office file is converted there only if the image has `uv`.

The records are kept in `data/attachments/`; the code is in [`features/attachments/`](../src/deep_agents_demo/features/attachments/) and [`features/images/`](../src/deep_agents_demo/features/images/). More on folders: [sandbox](sandbox.md).
