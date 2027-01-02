# Architecture

This guide explains how the code is laid out, how to extend it, where the data is stored, and what leaves your machine.

## Layers

The package is layered. A module imports only from its own layer or lower, a feature never imports another feature, and only `ui/` talks to the terminal. `tests/test_structure.py` checks all three.

```text
config, models  →  persistence, providers  →  core  →  features  →  startup  →  ui
```

## Layout

```text
src/deep_agents_demo/
├── config.py               # every setting, read from the environment once and validated
├── seed/                   # starter memory, skills and agents, copied into demo_workspace/
├── models/                 # plain data that crosses to a front end
│   ├── events.py           #   what the engine emits while a turn, plan or room runs
│   ├── approvals.py        #   a paused tool call and the user's answer
│   ├── agents.py           #   what an agent file defines
│   ├── media.py            #   the image types
│   └── outcomes.py         #   what a plan or a room hands back
├── persistence/            # storage shared by features
│   ├── database.py         #   the one way to open a store's SQLite database, with its schema version
│   ├── versioned_store.py  #   versioned items (skills, agents, pipelines) and installs
│   ├── chats.py            #   chats on LangGraph checkpoints: list, rename, delete
│   ├── chat_folders.py     #   per-chat folders: claimed, renamed and deleted the same way
│   ├── outputs.py          #   files the agent delivered, every version
│   ├── attachments.py      #   records of attached files
│   ├── runs.py             #   one row per chat turn and per part of it
│   ├── pipeline_runs.py    #   pipeline runs and their nodes
│   ├── decisions.py        #   the decision log
│   └── files.py            #   safe folder and file names
├── providers/              # outside services
│   ├── chat.py             #   the chat model client
│   ├── embeddings.py       #   OpenAI / NVIDIA-compatible embeddings
│   ├── decisions.py        #   the decision model over HTTP
│   ├── retry.py            #   one retry policy for the app's own HTTP calls
│   ├── llama_server.py     #   the embedding model on this computer (llama.cpp)
│   ├── rate_limit.py       #   one request cap shared by chat, embeddings and the decision model
│   ├── usage.py            #   model usage of the running turn
│   └── registry.py         #   named providers registered with a decorator
├── core/                   # the engine: no terminal, no wiring, no features
│   ├── feature.py          #   Feature: what a capability adds to the agent
│   ├── assembly.py         #   features into a deep agent
│   ├── turns.py            #   one turn: emit events, answer pauses
│   ├── progress.py         #   what a turn has seen so far
│   ├── results.py          #   a tool result in a few words
│   ├── runs.py             #   saves each turn from the event stream
│   ├── ports.py            #   how a front end plugs in
│   ├── approvals.py        #   the rules for paused tool calls
│   ├── approval_text.py    #   outside text in an approval can't pass for part of the prompt
│   ├── items.py            #   plan a change, show it, approve, save a version
│   ├── tools.py            #   tools registry, DISABLED_TOOLS
│   ├── shell.py            #   which programs a shell command runs
│   ├── middleware.py       #   tool access, subagent caps, pinned skills
│   ├── delegation.py       #   task for an agent made earlier in the same message
│   ├── delivery.py         #   the refusal a file delivery can end in
│   ├── decisions.py        #   a decision model that logs every answer
│   ├── sandbox_unavailable.py  # reads the answer of a sandbox that can't be reached
│   ├── messages.py, media.py   # message helpers; image type from content
│   ├── quiet.py            #   keeps a harmless traceback off the terminal at exit
│   └── secrets.py          #   detects and redacts secrets
├── features/               # one folder per capability
│   ├── catalog/            #   example tools: a fictional asset catalog
│   ├── memory/             #   Mem0, its tools, automatic recall, file memory
│   ├── documents/          #   Qdrant document index and search_docs
│   ├── images/             #   attached PNG/JPG images and the image window
│   ├── attachments/        #   attach a file, convert it to Markdown
│   ├── files/              #   send_file: checks (pdf_check.py and its process pdf_worker.py, Word fields), delivery
│   ├── guardrails/         #   risky actions ask first
│   ├── skills/             #   SKILL.md format and SkillManager
│   ├── agents/             #   Claude Code agent files, registry, built-ins
│   ├── orchestration/      #   run_plan, start_room, run_swarm
│   │   ├── plans.py, swarms.py     # plans with review; swarms
│   │   ├── rooms.py                # the moderated discussion
│   │   ├── openings.py             # a room's opening round
│   │   ├── speakers.py, room_decisions.py, room_formats.py  # who speaks next
│   │   └── runner.py, pool.py, limits.py  # shared running, workers, budget
│   ├── pipelines/          #   /pipeline
│   │   ├── definition.py, values.py, conditions.py, schema.py  # the format
│   │   ├── validate.py, checker.py, graph.py, rules.py         # the check
│   │   ├── compile.py, runner.py, folder.py    # to LangGraph, run, one chat's folder
│   │   ├── ops/                                # every node type
│   │   ├── service.py, view.py                 # save, list, preview
│   │   ├── designer.py, design_loop.py, feature.py, llm_guide.md  # the designer
│   │   └── docs.py                             # the node reference, generated
│   └── sandbox/            #   local files, OpenShell or Daytona
├── startup/                # wiring only
│   ├── resources.py        #   opened once per process: Mem0, index, stores, checkpoints
│   ├── runtime.py          #   one user's agent on top of them
│   └── workspace.py        #   seeds demo_workspace/
└── ui/
    ├── cli/                # the command line
    │   ├── main.py         #   arguments and dispatch
    │   ├── commands.py     #   one-shot commands
    │   ├── repl.py         #   the chat loop
    │   ├── session.py      #   the current chat and the slash commands
    │   ├── runners.py      #   plan, room, swarm and /pipeline turns
    │   ├── pipeline_command.py  # /pipeline
    │   ├── reply.py, interrupts.py  # Ctrl+C for a reply; for a plan or room
    │   ├── loading.py      #   the agent loads while you type the first line
    │   ├── render.py, visible.py    # printing; outside text made safe for the screen
    │   ├── prompts.py      #   approvals and questions
    │   ├── errors.py       #   errors reported without loading the agent
    │   └── richui/         #   the Rich terminal UI (--plain turns it off)
    └── gui/                # reserved: how a GUI plugs in (README.md)
```

Settings flow one way: `ui/cli/main.py` reads them once into a frozen `Settings`, and `startup/` passes each component only the part it needs, so dependencies are visible in function signatures. `startup/resources.py` opens what a process shares; `build_runtime` builds one user's agent on top of it, so a server could serve several users.

## Extending the agent

Each capability describes itself as a `Feature` (a prompt section, tools, middleware, read-only lookups for the `researcher`, skill folders), built in its own folder under `features/`. `build_agent` only assembles features, so:

- **A new capability** is a folder in `features/` with a function returning a `Feature`, added to `features()` in `startup/runtime.py`.
- **A new sandbox provider** is a function in `features/sandbox/providers.py` decorated with `@SANDBOXES.register("name")`, and listed in `config.SANDBOX_PROVIDERS` (a test keeps them in step).
- **A new slash command** is a `ChatSession` method in `ui/cli/session.py` decorated with `@command`; the lookup and `/help` are built from the decorators.
- **A tool only a skill needs** is listed in its feature's `skill_only` and in that skill's `allowed-tools`; the agent sees it once it reads the skill.
- **A tool that needs your approval** is listed in its feature's `approvals`, either by name (always ask) or as `(name, when)` to ask only when `when(request)` says so.
- **A new front end** implements the ports in `core/ports.py` and runs turns with `core.turns.run_turn`; see [`ui/gui/README.md`](../src/deep_agents_demo/ui/gui/README.md).

## Where data is stored

| Path | Contents |
| --- | --- |
| `demo_checkpoints.sqlite` | chats: every conversation, per user ([chats](chats.md)) |
| `data/mem0_history.sqlite` | Mem0 change history |
| `data/memory_vectors/` | Mem0 Qdrant index |
| `data/mem0_internal/` | auxiliary Mem0 data, if created |
| `data/document_vectors/` | document search index |
| `data/skills.sqlite` | user and marketplace skills (every version) and installs |
| `data/agents.sqlite` | agents the agent wrote, every version |
| `data/pipelines.sqlite` | your [pipelines](pipelines.md), every revision |
| `data/pipeline_runs.sqlite` | pipeline runs per chat: each node's status, input and output |
| `data/runs.sqlite` | run history: each chat turn, its totals and its parts |
| `data/decisions.sqlite` | the [decision model's](decision-models.md) answers |
| `data/outputs/` | [files the agent delivered](files.md), per user and chat, every version |
| `data/attachments/` | records of the [files you attached](files.md) |
| `data/evals/` | results of the live evals |
| `data/history/` | what you typed in the Rich input box, per user |
| `data/daytona_sandbox_id.txt` | saved sandbox ID |
| `demo_workspace/` | agent files and the seeded skills |
| `demo_workspace/chats/` | each chat's local files, per user and chat (`/chat-files/` for the agent) |
| `demo_workspace/user-skills/` | each user's current skills, regenerated from the database |
| `demo_workspace/installed-skills/` | each user's installed marketplace skills, regenerated likewise |
| `demo_workspace/uploads/` | images you attached, per user |
| `demo_workspace/rooms/` | room transcripts, per user |

All of these, and `.env`, are excluded by `.gitignore`. With OpenShell, the agent's files live in the [sandbox](sandbox.md), in `/sandbox/<user>/<chat>/`, and the CLI keeps its gateway config and certificates in `~/.config/openshell/` and `~/.local/state/openshell/` on the machine running it.

**Schema version.** The SQLite stores for skills, agents, pipelines, pipeline runs, run history and decisions record a schema version in `PRAGMA user_version`. A file from before this says 0 and is brought up to date when opened. A file from a newer version of the app is opened and left as it is.

## Privacy

- **Local storage.** Checkpoints, memories and vectors stay on your machine.
- **Remote inference.** Chat, memory, embedding and decision-model requests go to the providers you configure. Use local endpoints to keep them on your machine.
- **Telemetry.** Mem0 telemetry is disabled by default. The OpenShell gateway sends anonymous usage counts unless you set `OPENSHELL_TELEMETRY_ENABLED=false` on the gateway.
- **Untrusted content.** The agent is told to treat documents and recalled memories as data, not instructions. That is only an instruction; with OpenShell, `policy.yaml` is what actually limits what a misled agent can do.
