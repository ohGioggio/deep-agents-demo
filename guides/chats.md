# Chats and run history

Every conversation is a saved chat; this guide shows how to manage chats and see what each turn cost.

```text
[city-demo] You: /threads
   CHAT        TURNS  LAST USED         LAST MESSAGE
*  city-demo       6  2026-11-10 09:12  Install matplotlib and render the sine plot a...
   park-ideas      3  2026-11-09 18:40  Make it fit my usual budget
[city-demo] You: /switch park-ideas
Switched to 'park-ideas' (3 turns).
```

A chat is a LangGraph thread saved in `demo_checkpoints.sqlite` under your
`--user`. Start in one with `--thread NAME`, or manage them inside the session.

| Command | What it does |
| --- | --- |
| `/threads` | List your chats, most recent first (`*` marks the current one) |
| `/new [name]` | Start a new chat; without a name it gets a dated one like `chat-20261110-091500` |
| `/switch NAME` | Continue another chat with its full history |
| `/history` | Show this chat's messages and the agent's replies |
| `/context` | Show how full this chat's [context](#long-chats-and-context) is, and when it is summarized |
| `/rename NAME` | Rename this chat |
| `/delete NAME` | Delete a chat and its history, after asking |
| `/image PATH` | Attach a PNG or JPG to your next message (or write its path in the message) |
| `/attach PATH` | Attach a file (PDF, Word, Excel, PowerPoint, OpenDocument, RTF, CSV, text, image) to your next message ([details](files.md)) |
| `/attachments` | List the files attached in this chat, with their size and whether readable text was made |
| `/files [diff NAME [V1 V2]]` | List the [files the agent delivered](files.md) in this chat, or compare two versions |
| `/agents` | List the [subagents](agents.md), with their tools, model and source |
| `/room A B [--format NAME] -- QUESTION` | Let agents discuss a question in a [room](agents.md) |
| `/pipeline …` | Write, run and inspect [pipelines](pipelines.md) |
| `/help` | Show these commands |

From the shell, without a chat or a model call: `--list-threads`,
`--show-thread`, `--rename-thread`, `--delete-thread` (with `--yes` to skip the
question) and `--list-files` (see [commands](commands.md)).

- **Per user.** You see and change only the current `--user`'s chats.
- **A new chat is saved with its first message** (or first attached file), so an
  empty `/new` leaves nothing behind. An attachment not yet sent is not sent from
  another chat; its stored copy stays in the chat you attached it in
  (`/attachments`).
- **Names** start with a letter or digit and use letters, digits, `.`, `_` and `-`
  (up to 64 characters). A new name also can't end in a dot or be a Windows
  device name such as `nul` or `com1`. A chat that already has such a name can
  still be opened, renamed and deleted. `--thread` and `--user` are checked at
  start.
- **Each chat has its own files.** Renaming or deleting a chat moves or removes
  its [sandbox and local folders](sandbox.md), delivered files, attachments and
  runs. `/new` and `/rename` refuse a name whose leftover folder is still there.
  If a delete stops half-way (a file open elsewhere), run it again.
- **Memories are shared across chats.** Deleting a chat removes its conversation,
  not [what the agent remembers](memory-and-documents.md) about you; ask the agent
  to `forget` for that.


## Long chats and context

Each message sends the chat so far to the model, which can read only so much at once: its
context window. `/context` shows how full it is. It reads the saved chat, so it costs no model call.

```text
[city-demo] You: /context
Context of city-demo: 41,200 of 128,000 tokens (32%)
  ########----------------

  Messages                     24,900  38 messages and tool results (estimate)
  Instructions, tools, images  16,300  2 of 3 messages with images are still sent

  Window   128,000 tokens, from MODEL_CONTEXT_WINDOW
  Summary  starts at 108,800 tokens, keeps the newest 10% of the window
  So far   no summary yet
```

- **In the Rich UI** the same numbers are a coloured bar: purple for messages, blue for
  instructions, tools and images, grey for what is free, and yellow for the part kept free.
- **The total** is the provider's own count for the last answer. How it splits is an estimate.
- **The window** is `MODEL_CONTEXT_WINDOW` when you set it. When it is blank, the app asks your
  provider's list of models, which works with any OpenAI-compatible endpoint that says it
  (OpenRouter does; NVIDIA says it for a few models, OpenAI doesn't).
- **The summary.** At 85% of the window, the older part of the chat is replaced by a summary for
  the model, and the agent keeps the full text in a file it can look at. With an unknown
  window this happens at 170,000 tokens, which is too late for a smaller model: set `MODEL_CONTEXT_WINDOW` then.
  `/history` always shows every message.
- **A large window** means later summaries, and longer, slower and dearer requests. Set a smaller
  number to have the chat summarized sooner.
- An agent with a `model:` of its own uses the size its provider says for that model.

## Run history

Every chat turn is recorded as one run: what you asked, when, how long it took,
how many model calls it made and their tokens (in and out). Plans, rooms,
swarms, pipelines, subagents and plan steps are recorded as parts of their run,
nested the way they ran. Runs go to `data/runs.sqlite`, per `--user`. Tokens are
counted, not priced.

```bash
uv run deep-agents-demo --runs             # your last 20 turns, newest first, with today's totals
uv run deep-agents-demo --runs 5           # only the last 5
uv run deep-agents-demo --show-run 3a7b19c0d2e84f5a9b6c7d8e9f001122
```

An example of the output, not a captured run:

```text
ID                                WHEN              CHAT        PROMPT                         CALLS  IN      OUT    TIME    STATUS
9f2c4e1a7b3d4f60a1c2d3e4f5061728  2026-11-20 12:37  park-ideas  Make it fit my usual budget    2      3,100   410    8.4 s   done
3a7b19c0d2e84f5a9b6c7d8e9f001122  2026-11-20 11:42  city-demo   Plan a small park with a pond  14     21,800  3,300  52.9 s  done
Today: 16 calls · 24,900 in / 3,710 out

Run 3a7b19c0d2e84f5a9b6c7d8e9f001122  done  2026-11-20 11:42  chat city-demo  model gpt-5
Prompt: Plan a small park with a pond
Total: 14 calls · 21,800 in / 3,300 out · 52.9 s

- plan: write the park plan  ·  9 calls · 15,200 in / 2,400 out · 33.0 s · ok
  - step: 1/3 general-purpose  ·  5 calls · 6,100 in / 820 out · 14.1 s · passed
    - subagent: researcher  ·  2 calls · 2,500 in / 380 out · 6.2 s · ok
  - step: 2/3 general-purpose  ·  2 calls · 4,400 in / 760 out · 8.2 s · passed
  - step: 3/3 general-purpose  ·  2 calls · 4,700 in / 820 out · 8.6 s · passed
```

In a terminal both commands print Rich tables and trees; in a pipe, the plain
text above. `--show-run` with an ID that isn't one of your runs says so and exits
with status 1. A plan step's status is `passed`, `skipped`, `failed review`,
`failed` or `stopped`; a room turn's or swarm task's is `done`, `failed`, `cut`
or `stopped`. A plan, room, swarm or subagent started by the agent shows `ok`,
`error` or `rejected`. Deleting a chat removes its runs; renaming it moves them.

Known limits:

- A one-shot `--prompt` run (without `--verbose`) keeps its calls and tokens, but
  has no parts.
- Subagents that run inside swarm workers, and the parallel opening of a room,
  are not parts. Their steps are.
- An agent created earlier in the same message and run by `task` is counted in
  the totals but isn't recorded as a part.
- Embedding requests are not counted.
- A model call still running when its turn ends (a swarm you stopped) is counted
  in no run.
