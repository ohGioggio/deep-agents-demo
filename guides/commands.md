# Commands

This page lists every command-line option, every `/` command of the chat and the
exit codes. The shortest example:

```bash
uv run deep-agents-demo --prompt "What can you do?"     # prints the answer and exits
```

`uv run python -m deep_agents_demo` is the same program, as a module.

## Command-line options

### Chat

| Option | Default | What it does |
| --- | --- | --- |
| `--thread NAME` | `city-demo` | The chat to open; the same name resumes its history |
| `--user NAME` | `demo-user` | The namespace for chats, memories and files. It is not authentication |
| `--prompt TEXT` | | Run one message (or one `/` command) instead of the interactive chat; prints only the answer |
| `--verbose` | | With `--prompt`, print every step (tool calls, subagents, plans, rooms). In the Rich UI, also each tool call's full arguments and result |
| `--plain` | | Plain text: no colours, boxes or `/` menu |
| `-h`, `--help` | | Show the help and exit |

```bash
uv run deep-agents-demo                                   # interactive chat in "city-demo"
uv run deep-agents-demo --thread second                   # another chat, same memories
uv run deep-agents-demo --user alice --thread first       # another namespace
uv run deep-agents-demo --prompt "Plan a small park"      # one answer
uv run deep-agents-demo --prompt "/threads"               # one chat command
uv run deep-agents-demo --prompt "Plan a small park" --verbose
```

A chat name uses letters, digits, `.`, `_` and `-`, starts with a letter or digit and
has at most 64 characters. A new chat also can't end in a dot or be a Windows device
name such as `nul` (a chat that already has such a name still opens).

In plain output each step is labelled with the agent that produced it, such as
`[main / tools]`, and the to-do list is printed as `[todos]`.

With `--prompt` nobody can approve anything, so calls that need your approval are
refused. Ctrl+C ends the program.

### One-shot actions

Each does one thing and exits. Only one of them, or `--prompt`, per run; two
together are an error.

| Option | What it does |
| --- | --- |
| `--list-threads` | List your chats with turns, last use and last message |
| `--show-thread NAME` | Print a chat's transcript |
| `--rename-thread OLD NEW` | Rename a chat (its files and runs move with it) |
| `--delete-thread NAME` | Delete a chat, after asking; `--yes` skips the question |
| `--list-files THREAD` | List the files the agent delivered in a chat |
| `--runs [N]` | Your last N chat turns (default 20), newest first, with today's totals |
| `--show-run ID` | One run and its parts as a tree |
| `--list-decisions [N]` | The decision model's last N answers (default 20), from `data/decisions.sqlite` |
| `--check-decider` | Send one test question to the decision model and print the result |
| `--rebuild-memory` | After changing the embedding model: index the saved memories again (asks first; `--yes` skips the question) |
| `--setup-voice` | Download the files [dictation](terminal.md#speaking-instead-of-typing) needs (asks first; `--yes` skips the question) |
| `--index-docs FOLDER` | Rebuild the document index from the `.md` and `.txt` files in FOLDER |
| `--clear-sandbox` | Delete everything the agent created in the OpenShell sandbox, for every user and chat; asks first, `--yes` skips |
| `--tidy-sandbox` | With `--user`: move the old shared `/sandbox` files into that user's `old-files` chat and delete the old `.venv` and `.cache` |
| `--dry-run` | Only with `--tidy-sandbox`: print the plan and change nothing |
| `--yes` | Don't ask before deleting or clearing |

```bash
uv run deep-agents-demo --list-threads
uv run deep-agents-demo --show-thread city-demo
uv run deep-agents-demo --rename-thread city-demo parks
uv run deep-agents-demo --delete-thread parks --yes
uv run deep-agents-demo --list-files city-demo
uv run deep-agents-demo --runs 5
uv run deep-agents-demo --show-run 3a7b19c0d2e84f5a9b6c7d8e9f001122   # an ID from --runs
uv run deep-agents-demo --list-decisions
uv run deep-agents-demo --check-decider
uv run deep-agents-demo --index-docs docs
uv run deep-agents-demo --clear-sandbox
uv run deep-agents-demo --user alice --tidy-sandbox --dry-run
```

Listing and managing chats and runs starts no chat and calls no model. The sandbox
actions need `SANDBOX_PROVIDER=openshell`, and `--tidy-sandbox` also needs
`SANDBOX_ISOLATION=chat` (see [Sandbox](sandbox.md)). `--runs` and `--show-run`
print tables and trees in a terminal and plain text in a pipe.

A value option given with an empty value is an error.

### Exit codes

| Code | When |
| --- | --- |
| `0` | It worked. Also when you answer no to `--delete-thread` or `--clear-sandbox` |
| `1` | It was tried and failed: a `--prompt` that fails or whose `/` command is refused, `--check-decider` off or failing, an unknown `--show-run` ID, a document that can't be indexed, a file list that can't be read, a missing `EMBEDDING_API_KEY` or `MEMORY_API_KEY` for a one-shot command |
| `2` | It was refused as given: an unknown option, a wrong setting, a missing chat key or model, an unknown chat, two actions together, a `--tidy-sandbox` step that failed |

Errors go to stderr. Any other error, such as a model request that keeps failing under
`--prompt`, prints a traceback and exits with `1`.

## Chat commands

Type these in the chat. `/` opens a menu of them in the Rich UI (see
[Terminal](terminal.md)). `/help` prints the list.

| Command | What it does |
| --- | --- |
| `/threads` (also `/chats`, `/list`) | List your chats, most recent first; `*` marks the current one |
| `/new [name]` | Start a new chat; without a name it gets a dated one such as `chat-20261110-091500` |
| `/switch NAME` | Continue another chat with its history |
| `/history` | Show this chat's messages and replies |
| `/context` | Show how full this chat's [context](chats.md#long-chats-and-context) is, and when it is summarized |
| `/rename NAME` | Rename this chat |
| `/delete NAME` | Delete a chat and its history, after asking |
| `/image PATH` | Attach a PNG or JPG to your next message |
| `/attach PATH` | Attach a file (PDF, Word, Excel, PowerPoint, OpenDocument, RTF, HTML, CSV, TSV, text, Markdown, JSON, image) to your next message |
| `/attachments` | List this chat's attached files, with size and whether readable text was made |
| `/files` | List the files the agent delivered in this chat |
| `/files diff NAME [V1 V2]` | Compare two versions of a delivered file |
| `/agents` | List the subagents, with their tools, model and source |
| `/room A B [...] [--format NAME] -- QUESTION` | Let at least two agents discuss a question. Formats: `moderated`, `roundrobin`, `debate`, `redteam` |
| `/pipeline ...` | Manage and run pipelines, [below](#pipeline) |
| `/help` | Show the commands |
| `exit` (also `quit`, `/exit`, `/quit`) | Leave |

```text
/new parks
/attach ./quotes.pdf
Which quote is cheapest?
/files
/files diff park-plan.md 1 2
/room critic general-purpose --format roundrobin -- Should we cache the catalog?
/switch city-demo
```

- A command that fails or is refused says why, and the chat goes on. Ctrl+C during a
  command stops only that command.
- A file path written in a message is attached too, if it has a folder part
  (`./notes.md`) or is in quotes. A bare name counts only for an image. See
  [Files](files.md).
- Switching chats drops files you attached but haven't sent.

### /pipeline

| Command | What it does |
| --- | --- |
| `/pipeline list` | Your pipelines |
| `/pipeline show NAME [--revision N] [--json]` | Inputs, nodes and routes, or the JSON |
| `/pipeline create NAME --from FILE.json` | Import a file: preview, then approve to save |
| `/pipeline create NAME -- DESCRIPTION` | The designer writes it from your description; you preview and approve |
| `/pipeline edit NAME --from FILE.json` | A new revision: diff, then approve |
| `/pipeline edit NAME -- WHAT TO CHANGE` | The designer changes it: diff, then approve |
| `/pipeline check --from FILE.json` | Validate a file without saving it |
| `/pipeline delete NAME` | Retire it after asking; history is kept and the name stays taken |
| `/pipeline run NAME [key=value ...]` | Run it in this chat |
| `/pipeline runs [NAME]` | This chat's pipeline runs, newest first |
| `/pipeline trace RUN [NODE]` | Each node's status and time and the route; with a node, its input and output |
| `/pipeline resume RUN` | Continue a stopped or interrupted run |
| `/pipeline stop RUN` | Stop a run from another window |

The run line needs a message saved as `inbox/mail.txt` in the chat's folder (ask the agent
to write one, or see the [example](../examples/pipelines/inbox-triage/README.md)).

```text
/pipeline create inbox-triage --from examples/pipelines/inbox-triage/pipeline.json
/pipeline run inbox-triage file=inbox/mail.txt
/pipeline runs
```

The format and the limits are in [Pipelines](pipelines.md).
