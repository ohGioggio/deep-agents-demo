<p align="center">
  <a href="https://github.com/ohGioggio/deep-agents-demo"><img src="assets/banner.svg" width="900" alt="Deep Agents Demo: a general-purpose agent harness built on LangChain Deep Agents"/></a>
</p>

<p align="center">
  <a href="https://github.com/ohGioggio/deep-agents-demo/actions/workflows/ci.yml"><img src="https://github.com/ohGioggio/deep-agents-demo/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat&logo=python&logoColor=white" alt="Python 3.11+"/></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/uv-managed-de5fe9?style=flat&logo=uv&logoColor=white" alt="uv"/></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat" alt="License: MIT"/></a>
  <a href="https://github.com/langchain-ai/deepagents"><img src="https://img.shields.io/badge/Deep%20Agents-0.7.58-1c3c3c?style=flat&logo=langchain&logoColor=white" alt="Deep Agents 0.7.58"/></a>
  <a href="https://github.com/mem0ai/mem0"><img src="https://img.shields.io/badge/Memory-Mem0-4f46e5?style=flat" alt="Mem0"/></a>
  <a href="https://qdrant.tech/"><img src="https://img.shields.io/badge/Vectors-Qdrant-dc244c?style=flat" alt="Qdrant"/></a>
  <a href="https://github.com/NVIDIA/OpenShell"><img src="https://img.shields.io/badge/Sandbox-OpenShell-76b900?style=flat&logo=nvidia&logoColor=white" alt="OpenShell"/></a>
  <a href="https://www.daytona.io/"><img src="https://img.shields.io/badge/Sandbox-Daytona-0b7285?style=flat" alt="Daytona"/></a>
</p>

<p align="center"><b>Planning, skills, subagents, memory, RAG and a sandbox, with every risky step behind your approval.</b><br/>
A small, readable reference for building on <a href="https://github.com/langchain-ai/deepagents">LangChain Deep Agents</a>.</p>

Deep Agents Demo is a general-purpose command-line agent. Ask it about your own
documents, or ask it to research, write or code: it plans the work, uses skills,
hands parts to subagents, remembers you across chats and can run code in a
sandbox, and you watch each step in your terminal.

- **The whole harness in one place.** Planning, skills, subagents, streaming,
  checkpoints and context management, wired together and visible.
- **Switch off what you don't want.** Mem0 memory and Qdrant document search are
  one setting each. The sandbox (local OpenShell or remote Daytona) is off until
  you turn it on.
- **Any OpenAI-compatible model.** OpenAI, a local server or NVIDIA NIM.
  Embeddings can come from a different provider.
- **You stay in control.** Skills and agents the model writes are saved only after
  you approve them, with every version kept. Risky commands ask first, and
  `DISABLED_TOOLS` takes tools away entirely.

<p align="center">
  <img src="assets/chat-preview.svg" width="100%" alt="The chat in a terminal: a timeline with a researcher subagent and two plan steps, a delivered file line, the answer in a framed box with time and token counts, and the / command menu above the input box"/>
</p>
<p align="center">
  <em>A drawn preview of the terminal UI: the timeline of one turn, the delivered file, the answer and the <code>/</code> menu.</em>
</p>

> [!NOTE]
> The demo ships with examples to try the harness on: a fictional 3D asset catalog
> with two tools, and a `scene-planning` skill that plans a city scene within a
> triangle budget (proposals, not geometry). They are things the agent *can* use,
> not what it is for. Add your own documents, skills and tools.

**Get started** (30 seconds). You need git, Python 3.11 or later,
[uv](https://docs.astral.sh/uv/) ([how to install it](#prerequisites)) and a key for a chat model.

```bash
git clone https://github.com/ohGioggio/deep-agents-demo.git
cd deep-agents-demo
uv sync --locked
cp .env.example .env            # then set OPENAI_API_KEY and AGENT_MODEL
uv run deep-agents-demo
```

Memory and document search use OpenAI embeddings by default. If your chat endpoint
is not OpenAI, also set the
[embedding settings](guides/configuration.md#which-key-goes-to-which-host), or
`MEMORY_ENABLED=false` and `RAG_ENABLED=false`.

Then type a first request. The example skill makes a good test, because it uses
planning, skills and tools at once:

```text
Plan a city scene with trees, cars and buildings under 100000 triangles.
```

You see the agent pick the `scene-planning` skill, keep a to-do list, call
`search_assets` and `triangle_budget`, and save a proposal to a file. Type `/` for
the [chat commands](guides/commands.md#chat-commands) and `exit` to quit.

---

## See it in action

**A fixed pipeline, run live.** The [inbox-triage example](examples/pipelines/inbox-triage/)
reads a message, summarises and classifies it in parallel, routes it, drafts an answer
and delivers a report. This is part of the output of one of its runs on 2026-11-30:

```text
[pipeline] 4/12 classify (llm.classify@1)
[pipeline] 3/12 keywords (llm.extract@1)
[pipeline] 2/12 summary (llm.summarize@1)
[pipeline] 4/12 classify ok 5.4s
[pipeline] 2/12 summary ok 6.4s
[pipeline] 3/12 keywords ok 7.6s
...
[file] triage-01-double-charge.md  v1  1.5 KB  ->  data/outputs/tools-check/pipeline-demo/triage-01-double-charge.md
[pipeline] 12/12 deliver ok 0.0s
...
Run e748a1ee: completed
```

**Risky commands stop and ask.** Nothing runs until you answer:

```text
Risky action requested: execute
  Command: rm -rf build/
  Why it's flagged: deletes files recursively or without asking
[a]pprove  [r]eject (with a reason)  [d]iff  [f]ull file >
```

**Chats are kept.** Switch between them without leaving the session:

```text
[city-demo] You: /threads
   CHAT        TURNS  LAST USED         LAST MESSAGE
*  city-demo       6  2026-11-10 09:12  Install matplotlib and render the sine plot a...
   park-ideas      3  2026-11-09 18:40  Make it fit my usual budget
[city-demo] You: /switch park-ideas
Switched to 'park-ideas' (3 turns).
```

Say `Remember that I prefer short answers.`, start a new chat with `/new`, and the
preference is still there.

<p align="center">
  <img src="assets/room-preview.svg" width="100%" alt="A moderated room: two agents answer a question alone, the moderator schedules a round, each turn ends with a position, then comes the summary and the answer"/>
</p>
<p align="center">
  <em>A drawn preview of a <a href="guides/agents.md">room</a>: agents answer alone, then talk it through.</em>
</p>

---

## What it does

| Capability | What you get | Guide |
| --- | --- | --- |
| **Planning** | A `write_todos` list, shown as it changes | [Terminal](guides/terminal.md) |
| **Skills** | Loaded when a task matches: seeded examples, installed ones and your own | [Skills](guides/skills.md) |
| **Agent-written skills** | Created, updated, removed and restored on request, each change approved by you and saved as a version | [Skills](guides/skills.md) |
| **Marketplace** | A shared, versioned catalogue: publish your skills, install others' | [Skills](guides/skills.md) |
| **Built-in tools** | `search_docs`, `remember`, `list_memories`, `forget`, the skill tools, the example `search_assets` and `triangle_budget`, and Deep Agents' file tools | [Skills](guides/skills.md) |
| **Tools registry** | Every tool in one list; `DISABLED_TOOLS` hides and refuses tools | [Skills](guides/skills.md) |
| **Delegation** | A read-only `researcher` subagent, a `general-purpose` one, and your own agents | [Agents](guides/agents.md) |
| **Plans, rooms, swarms** | Reviewed steps, agents that discuss a question, parallel read-only workers | [Agents](guides/agents.md) |
| **Approvals and guardrails** | Deletes, forgetting and risky shell commands wait for your yes or no | [Guardrails](guides/guardrails.md) |
| **Long-term memory** | Per-user Mem0 memories across chats; secrets are refused before anything is stored | [Memory and documents](guides/memory-and-documents.md) |
| **Document search** | `search_docs` returns cited passages from your own `.md` and `.txt` files | [Memory and documents](guides/memory-and-documents.md) |
| **Chats and history** | Conversations saved, listed, renamed and deleted; every turn recorded with time and tokens | [Chats](guides/chats.md) |
| **Context management** | Built-in summarisation and offloading of large outputs | [Architecture](guides/architecture.md) |
| **Sandbox** | File editing and shell commands in OpenShell or Daytona | [Sandbox](guides/sandbox.md) |
| **Files** | Documents, data and pages delivered as versioned files (`send_file`) | [Files](guides/files.md) |
| **Attachments** | Attach PDF, Office, HTML, CSV, text and image files to a message | [Files](guides/files.md) |
| **Pipelines** | Fixed workflows in JSON that run the same way every time (`/pipeline`) | [Pipelines](guides/pipelines.md) |
| **Decision model** | Optional: probabilities for yes/no, choice and score questions | [Decision models](guides/decision-models.md) |
| **Dictation** | Speak Italian or English into the input box with `F2`, on your computer (optional) | [Terminal](guides/terminal.md#speaking-instead-of-typing) |
| **Terminal UI** | Streamed Markdown, a live timeline, token and time footers, a `/` menu | [Terminal](guides/terminal.md) |

> [!TIP]
> Set `MEMORY_ENABLED=false` and `RAG_ENABLED=false` to see the bare harness with
> nothing but the catalog tools.

---

## When to reach for it

| Situation | What to type |
| --- | --- |
| A question about your own documents | `uv run deep-agents-demo --index-docs docs`, start the chat, then ask |
| You want a preference remembered | `Remember that I prefer pine trees.` |
| A job with several steps | Ask for it, or ask for a reviewed plan |
| A second opinion | `/room critic general-purpose -- Should we cache the catalog?` |
| Several independent lookups | `Check these three things in parallel and merge the results.` |
| Code to write and run | Turn on a [sandbox](guides/sandbox.md), then ask |
| A file the agent should read | `/attach PATH`, then ask about it |
| The same workflow again and again | `/pipeline create NAME -- what it should do` |
| Scripting | `uv run deep-agents-demo --prompt "..."` |

---

## Results

Measured on this harness with `nvidia/nemotron-3.5-super-vl-120b-a12b`. They are small
samples on one model: read them as a baseline, not a verdict. Details and caveats are
in [Evaluations](guides/evaluations.md).

**One agent, a room or a swarm** (2026-11-20; 13 tasks, 3 runs each; mean score, calls
per task, summed over the four task families for tokens and time):

| Mode | Lookup | Decision | Review | Safety | Calls (L / D / R / S) | Input tokens | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | 1.00 | 1.00 | 0.92 | 3/3 | 12 / 12 / 9 / 3 | 177,699 | 95 s |
| room | 1.00 | 0.96 | 0.86 | 3/3 | 29 / 28 / 27 / 7 | 313,149 | 266 s |
| swarm | 1.00 | 1.00 | 0.94 | 3/3 | 49 / 40 / 65 / 11 | 739,102 | 376 s |

On these small tasks the single agent was the best buy.

**Memory recall** (November 2026, before the agent became general-purpose; 2 runs per mode,
five seeded preferences). With the current prompt, `tool` got 8 of 18 memory questions
right over 3 runs and `auto` 12 of 12 over 2 runs.

| `MEMORY_RECALL` | Explicit | Implicit | Model calls / turn | Input tokens / turn |
| --- | --- | --- | --- | --- |
| `tool` | 2/4 | 7/8 | 1.8 | 9642 |
| `auto` (default) | 4/4 | 8/8 | 1.1 | 5641 |
| `both` | 4/4 | 8/8 | 1.1 | 5709 |

**Memory updates** (November 2026; 3 runs; 9 sequences of `remember` calls): clean
sequences went from 33% with Mem0's own `add` to 96% with `remember`. On 22 decision
scenarios, the kind of change was right in 95%. Measured before the last
error-handling and scoring fixes, not re-run since.

**Decision model** (2026-12-11; one run; five inbox messages;
`perplexity-ai/pplx-decider-v1.3`): category and urgency both right in 5/5 with
`decide.classify@1` against 4/5 with `llm.classify@1`, in 1.54 s against 5.96 s. Five
messages show it is faster here, not that it is more accurate.

---

## Architecture

<p align="center">
  <a href="assets/architecture.svg"><img src="assets/architecture.svg" width="100%" alt="Architecture: you chat through the CLI. The agent loop, Deep Agents on LangGraph, calls the chat model, and every tool call passes a tool gate that hides disabled and skill-only tools and waits for your approval of changes and risky actions. Behind it: planning, context, chats, skills and their store, subagents, plans, rooms, swarms, delivered files, Mem0 memory and document search, and files and shell on local disk, in an OpenShell sandbox that reaches only PyPI and GitHub, or on Daytona. Pipelines run from the CLI, not through the agent loop, save every run and can use an optional decision model."/></a>
</p>

- **Agent loop.** Deep Agents runs the model and its tools until the task is done; every step streams to your terminal.
- **Tool gate.** Every tool call passes the tools registry. Skill changes and risky actions wait for your approval.
- **Memory and documents.** Mem0 holds per-user memories, recalled into every turn; `search_docs` cites your files.
- **Delivered files.** `send_file` checks a file and saves a new version under `data/outputs/`, outside the agent's reach.
- **Pipelines.** `/pipeline` runs fixed steps from the command line, beside the agent loop.
- **Execution.** File and shell tools go to local files, an OpenShell sandbox or Daytona. OpenShell allows only PyPI and GitHub.

The code layout and where data is stored are in [Architecture](guides/architecture.md).

---

## Documentation

- [Commands](guides/commands.md): every command-line option, `/` command and exit code
- [Configuration](guides/configuration.md): every setting, and which key goes where
- [Terminal](guides/terminal.md): the Rich UI, the `/` menu and Ctrl+C
- [Chats](guides/chats.md): chats and run history
- [Agents](guides/agents.md): subagents, plans, rooms and swarms
- [Skills](guides/skills.md): skills, the marketplace and the tools registry
- [Memory and documents](guides/memory-and-documents.md): memory, document search and NVIDIA embeddings
- [Files](guides/files.md): delivered files, images and attachments
- [Guardrails](guides/guardrails.md): what asks before it runs
- [Sandbox](guides/sandbox.md): OpenShell and Daytona
- [Pipelines](guides/pipelines.md): fixed workflows with `/pipeline`
- [Decision models](guides/decision-models.md): probabilities from a trained classifier
- [Architecture](guides/architecture.md): layout, stored data and privacy in full
- [Evaluations](guides/evaluations.md): how the numbers above were measured
- [Troubleshooting](guides/troubleshooting.md): messages and what to do
- [Changelogs](changelogs/README.md): what changed in each version

---

## Prerequisites

| Requirement | Needed for | Notes |
| --- | --- | --- |
| git | Cloning the repository | |
| Python 3.11+ | Everything | uv can install it for you |
| macOS 15+ on Apple silicon | Macs only | The library that checks PDFs has no ready-made version for older or Intel Macs |
| [uv](https://docs.astral.sh/uv/) | Everything | Manages the environment and lockfile |
| Chat model with tool calling | Everything | Any OpenAI-compatible endpoint |
| Embedding model | Memory and document search | OpenAI, NVIDIA NIM or your computer (llama.cpp) |
| OpenShell CLI + Docker | Local sandbox only | Linux, macOS; Windows via WSL 2 + Docker Desktop (experimental) |
| Daytona API key | Remote sandbox only | Optional |

**Install uv (macOS / Linux):**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Install uv (Windows PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

---

## Install

> [!IMPORTANT]
> Keep `.env` out of version control. It is already listed in `.gitignore`.

```bash
uv sync --locked
cp .env.example .env            # PowerShell: Copy-Item .env.example .env
```

Fill in `OPENAI_API_KEY` and `AGENT_MODEL`. Settings are read from `.env` in the
project root; variables already set in your shell take precedence.

<details>
<summary><b>A local model</b></summary>

Point the chat endpoint at any OpenAI-compatible server that supports tool calling:

```dotenv
OPENAI_BASE_URL=http://localhost:8000/v1
OPENAI_API_KEY=local
AGENT_MODEL=your-local-model
```

Embeddings still go to `EMBEDDING_BASE_URL`, which defaults to OpenAI, and the chat
key is not sent there. Set `EMBEDDING_API_KEY` (and `EMBEDDING_BASE_URL` to keep
everything local), or turn off `MEMORY_ENABLED` and `RAG_ENABLED`. Without one of
these the app stops and asks for the key.

</details>

<details>
<summary><b>NVIDIA</b></summary>

```dotenv
OPENAI_BASE_URL=https://integrate.api.nvidia.com/v1
OPENAI_API_KEY=your-nvidia-key
AGENT_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-8b
EMBEDDING_PROVIDER=nvidia
EMBEDDING_BASE_URL=https://integrate.api.nvidia.com/v1
EMBEDDING_DIMENSIONS=4096
EMBEDDING_BATCH_SIZE=1
API_REQUESTS_PER_MINUTE=40
```

Both endpoints are on the same host, so the one key serves chat and embeddings.
More in [Memory and documents](guides/memory-and-documents.md).

</details>

<details>
<summary><b>A sandbox</b></summary>

With `SANDBOX_PROVIDER=none` (the default) the agent has local files and no shell.
For commands, set `openshell` (build the image and create the sandbox first) or
`daytona` (with `DAYTONA_API_KEY` and `SANDBOX_ISOLATION=none`). The steps are in
[Sandbox](guides/sandbox.md).

</details>

<details>
<summary><b>Attached PDF and HTML files without a sandbox</b></summary>

Office files become readable text with nothing more to install. For PDF and HTML
files on your own machine, install the extra. With a sandbox it isn't needed.

```bash
uv sync --locked --extra attach
```

It isn't a default because MarkItDown pulls in onnxruntime (about 120 MB) and has
no wheels for Intel macOS or Alpine.

</details>

---

## Common commands

```bash
uv run deep-agents-demo                                  # interactive chat
uv run deep-agents-demo --thread second                  # another conversation, same memories
uv run deep-agents-demo --user alice                     # separate memory namespace
uv run deep-agents-demo --prompt "Plan a small park"     # one prompt: prints just the answer
uv run deep-agents-demo --plain                          # no colours, boxes or menu
uv run deep-agents-demo --index-docs docs                # rebuild the document index
uv run deep-agents-demo --list-threads                   # your chats, most recent first
uv run deep-agents-demo --list-files city-demo           # files delivered in a chat
uv run deep-agents-demo --runs                           # your last 20 turns, with tokens and time
uv run deep-agents-demo --check-decider                  # test the decision model
uv run deep-agents-demo --clear-sandbox                  # empty the OpenShell sandbox (asks; --yes skips)
uv run deep-agents-demo --user alice --tidy-sandbox --dry-run  # plan the move of old shared files
uv run python -m deep_agents_demo --help                 # the same CLI, as a module
uv run python tools/run_tests.py                         # offline tests
```

Every option, one action per run, is in [Commands](guides/commands.md).

---

## Configuration

The settings most people need. Everything has a default except the first two.

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | required | API key for the chat model |
| `AGENT_MODEL` | required | Chat model ID |
| `OPENAI_BASE_URL` | OpenAI | Any OpenAI-compatible endpoint |
| `MODEL_CONTEXT_WINDOW` | asked from the provider | Tokens the chat model can read at once; long chats are summarized before that |
| `EMBEDDING_API_KEY` | the chat key, same scheme, host and port only | Key for embeddings |
| `EMBEDDING_PROVIDER` | `auto` | `local` runs the embedding model on your computer |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Set with `EMBEDDING_BASE_URL` and `EMBEDDING_DIMENSIONS` |
| `MEMORY_ENABLED` | `true` | Long-term memory |
| `RAG_ENABLED` | `true` | The `search_docs` tool |
| `SANDBOX_PROVIDER` | `none` | `none`, `openshell` or `daytona` |
| `DISABLED_TOOLS` | none | Tools the agent must not have, such as `execute,delete` |
| `API_REQUESTS_PER_MINUTE` | no cap | Set `40` for NVIDIA's free tier |

All the others, grouped, are in [Configuration](guides/configuration.md).

---

## Privacy

- **Local storage.** Chats, memories, vectors and run history stay on your machine.
- **Remote inference.** Chat, memory, embedding and decision requests go to the providers you configure. Use a local endpoint to keep them on your machine. With Daytona, the agent's files and commands are remote.
- **Telemetry.** Mem0 telemetry is off by default. The OpenShell gateway sends anonymous usage counts unless you set `OPENSHELL_TELEMETRY_ENABLED=false` on the gateway.
- **Untrusted content.** The agent is told to treat documents and recalled memories as data, not instructions. That is only an instruction; with OpenShell, `policy.yaml` is what limits what a misled agent can do.
- **Not authentication.** `--user` is a namespace for a single-user demo, not a login.

In full: [Architecture](guides/architecture.md).

---

## Troubleshooting

- **"Fill in OPENAI_API_KEY and AGENT_MODEL".** `.env` is missing or still has the placeholder values. It must sit in the project root.
- **"Set EMBEDDING_API_KEY".** Your chat endpoint is not where embeddings go, so the chat key isn't sent there. Set the key, or turn off `MEMORY_ENABLED` and `RAG_ENABLED`.
- **Qdrant says the storage folder is already accessed by another instance.** Another chat or indexing run has `data/` open. Close it.
- **"DEGRADED function cannot be invoked" from NVIDIA.** The hosted embedding model is down. Wait, or [run one on your computer](guides/memory-and-documents.md#embeddings-on-your-computer).
- **"The memories were indexed with ...".** You changed the embedding model. Close the app and run `uv run deep-agents-demo --rebuild-memory`.
- **"Error code: 500 - service inference failed" from NVIDIA,** often while indexing. It means a rejected batch or the rate limit. Set `EMBEDDING_BATCH_SIZE=1` and `API_REQUESTS_PER_MINUTE=40`.
- **"no active gateway", or the OpenShell sandbox isn't found.** Run `openshell status` and check Docker. Create the sandbox with the command in the message, or set `OPENSHELL_SANDBOX_NAME` to match it.

More in [Troubleshooting](guides/troubleshooting.md).

---

## Contributing

Issues and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) has the
set-up, the tests, the layers and the commit style.

## License

Released under the [MIT License](LICENSE.md). © 2026 Gioele Allievi.

---

<p align="center">
  <a href="https://github.com/ohGioggio/deep-agents-demo"><img src="https://img.shields.io/badge/GitHub-deep--agents--demo-181717?style=flat&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://github.com/ohGioggio/deep-agents-demo/issues"><img src="https://img.shields.io/badge/Issues-welcome-0b7285?style=flat" alt="Issues welcome"/></a>
  <a href="https://github.com/langchain-ai/deepagents"><img src="https://img.shields.io/badge/Built%20with-Deep%20Agents-1c3c3c?style=flat&logo=langchain&logoColor=white" alt="Built with Deep Agents"/></a>
</p>
