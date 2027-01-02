# Configuration

This page lists every setting, and says which key is sent to which host. The
shortest `.env` that works:

```dotenv
OPENAI_API_KEY=your-api-key
AGENT_MODEL=your-model-id
```

Copy `.env.example` to `.env` in the project root and edit it. A variable already set
in your shell wins over `.env`. A blank value means the default. Settings are read once
at start-up, and a wrong value is refused there with a message.

Yes/no settings take `true`/`false`, `1`/`0`, `yes`/`no` or `on`/`off`.

## Chat model

| Variable | Default | What it does |
| --- | --- | --- |
| `OPENAI_API_KEY` | required | Key for the chat model |
| `AGENT_MODEL` | required | Chat model ID. It must support tool calling |
| `OPENAI_BASE_URL` | OpenAI | Any OpenAI-compatible endpoint, with `/v1` when it needs it. When blank, an `OPENAI_API_BASE` in the environment is used |
| `MODEL_CONTEXT_WINDOW` | asked from the provider | Tokens the chat model can read at once (a whole number, 4096 or more). When blank and the provider doesn't say, it is unknown. See [Long chats](chats.md#long-chats-and-context) |
| `API_REQUESTS_PER_MINUTE` | no cap | Total requests per minute, shared by chat, embeddings and the decision model. NVIDIA's free tier allows about 40 per key |
| `API_TIMEOUT_SECONDS` | `120` | Whole seconds a chat or embedding request may take before it is retried (up to 6 times), so a hung request can't stall a chat or an eval |

For a local server that needs no key, set `OPENAI_API_KEY=local`.

## Embeddings and document search

Used by memory and by `search_docs`. See [Memory and documents](memory-and-documents.md).

| Variable | Default | What it does |
| --- | --- | --- |
| `RAG_ENABLED` | `true` | The `search_docs` tool |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `EMBEDDING_PROVIDER` | `auto` | `auto`, `openai`, `nvidia` or [`local`](memory-and-documents.md#embeddings-on-your-computer) |
| `EMBEDDING_API_KEY` | see [keys](#which-key-goes-to-which-host) | Embedding key |
| `EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | Embedding endpoint, independent of the chat endpoint |
| `EMBEDDING_MODEL_FILE` | none | With `local`: the `.gguf` file. The model, URL and key settings are then ignored |
| `EMBEDDING_DEVICE` | `auto` | With `local`: `auto` (the graphics card if llama.cpp can use one), `gpu` or `cpu` |
| `LLAMA_SERVER` | found by itself | With `local`: the `llama-server` program, if it isn't on `PATH` or installed by Unsloth |
| `EMBEDDING_DIMENSIONS` | `1536` (`768` with `local`) | Must be the model's real output width |
| `EMBEDDING_BATCH_SIZE` | `16` | Texts per request; set `1` for NVIDIA's hosted `nemotron-3.5-embed-8b` |

Set the NVIDIA values together:

```dotenv
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-8b
EMBEDDING_PROVIDER=nvidia
EMBEDDING_BASE_URL=https://integrate.api.nvidia.com/v1
EMBEDDING_DIMENSIONS=4096
```

## Memory

| Variable | Default | What it does |
| --- | --- | --- |
| `MEMORY_ENABLED` | `true` | Mem0 long-term memory |
| `MEMORY_RECALL` | `auto` | How memories reach the agent: `auto` (added before every model call), `tool` (the agent calls `recall`) or `both` |
| `MEMORY_MODEL` | `AGENT_MODEL` | Model that decides how a new memory changes the saved ones |
| `MEMORY_BASE_URL` | the chat endpoint | Endpoint of that model |
| `MEMORY_API_KEY` | see [keys](#which-key-goes-to-which-host) | Key of that model |

## Sandbox

See [Sandbox](sandbox.md).

| Variable | Default | What it does |
| --- | --- | --- |
| `SANDBOX_PROVIDER` | `none` | `none` (local files, no shell), `openshell` or `daytona` |
| `SANDBOX_ISOLATION` | `chat` | `chat`: every chat works in its own sandbox folder, confined to it. `none`: all chats share one folder. Daytona needs `none` |
| `OPENSHELL_SANDBOX_NAME` | `deep-agents-demo` | The existing OpenShell sandbox to attach to |
| `OPENSHELL_WORKSPACE` | `default` | OpenShell workspace that owns the sandbox |
| `OPENSHELL_WORKDIR` | `/sandbox` | Working directory inside the sandbox |
| `DAYTONA_API_KEY` | | Required with `daytona` |
| `DAYTONA_SANDBOX_ID` | | Reuse a particular running sandbox; otherwise the ID saved in `data/daytona_sandbox_id.txt` |

## Tools

| Variable | Default | What it does |
| --- | --- | --- |
| `DISABLED_TOOLS` | none | Tools hidden from the model and refused if called, separated by commas or spaces. `ls`, `read_file` and `write_todos` can't be turned off, and an unknown name is warned about at start-up |
| `FILE_OUTPUT` | `auto` | `auto`: documents, data and pages you will keep are delivered as files. `always`: every answer longer than a few lines. `never`: no `send_file` tool |

## Agents, plans, rooms and swarms

See [Agents](agents.md). Numbers are at least 1 unless a row says otherwise.

| Variable | Default | What it does |
| --- | --- | --- |
| `AGENT_DIRS` | | Extra folders of agent files (Claude Code's format), such as your `~/.claude/agents`. Separate them with `;` on Windows and `:` elsewhere; `~` works. `demo_workspace/agents/` is always read. Use forward slashes or no quotes: quoted backslashes are mangled |
| `SUBAGENT_MAX_CALLS` | `25` | Most model calls one subagent run may make (an agent's `maxTurns` can lower it) |
| `SUBAGENT_MAX_PARALLEL` | `3` | Subagents running at the same time |
| `PLAN_MAX_ATTEMPTS` | `2` | Failed reviews per plan step before you are asked to retry, skip or stop |
| `ORCHESTRATION_MAX_CALLS` | `150` | Model calls one plan, room or swarm may use before you are asked to continue or wrap up |
| `ROOM_MAX_TURNS` | `12` | Participant turns before the room is summarised |
| `ROOM_RECENT_TURNS` | `3` | Moderated rooms: the latest turns a participant sees word for word; older ones are in the minutes. Fixed formats have no minutes, so they see every earlier turn |
| `ROOM_OPENING_ROUND` | `true` | Moderated format only: each participant answers alone before the moderator's first call |
| `ROOM_FORMAT` | `moderated` | Default format: `moderated`, `roundrobin`, `debate` or `redteam` |
| `SWARM_MAX_TASKS` | `8` | Tasks one swarm may run, at least 2 |
| `SWARM_MAX_PARALLEL` | `SUBAGENT_MAX_PARALLEL` | Swarm workers running at once, and room participants that open in parallel |

## Attached files

See [Files](files.md).

| Variable | Default | What it does |
| --- | --- | --- |
| `ATTACH_MAX_MB` | `50` | Largest file you can attach, in MB |
| `ATTACH_MARKDOWN_MAX_MB` | `5` | Largest readable text kept per file, in MB; longer text is cut with a note |
| `ATTACH_CONVERT_TIMEOUT` | `300` | Seconds a conversion to Markdown may run |

## Dictation

See [Speaking instead of typing](terminal.md#speaking-instead-of-typing).

| Variable | Default | What it does |
| --- | --- | --- |
| `VOICE_LANGUAGE` | `en` | The language dictation listens for at start: `en` or `it`. `F3` changes it |

## Decision model

Off by default. See [Decision models](decision-models.md). Test it with
`uv run deep-agents-demo --check-decider`.

| Variable | Default | What it does |
| --- | --- | --- |
| `DECIDER_ENABLED` | `false` | Turn the decision model on |
| `DECIDER_PROVIDER` | `decisions` | The request format (only `decisions`) |
| `DECIDER_MODEL` | `perplexity-ai/pplx-decider-v1.3` | The model |
| `DECIDER_BASE_URL` | `https://integrate.api.nvidia.com/v1` | The endpoint |
| `DECIDER_API_KEY` | see [keys](#which-key-goes-to-which-host) | Its key |
| `DECIDER_PATH` | `/decisions` | Another request path: it starts with `/` and holds only letters, digits, `.` `_` `~` `-` `/`, with no `//` or `..` |
| `DECIDER_AUTH_HEADER` | `Authorization: Bearer` | The header the key is sent in |
| `DECIDER_ENVELOPE` | | A name that wraps the request body as `{name: body}` |
| `DECIDER_TIMEOUT` | `10` | Seconds one request may take |

Perplexity's own API:

```dotenv
DECIDER_BASE_URL=https://api.perplexity.ai/v1
DECIDER_MODEL=pplx-decider-v1.3
DECIDER_API_KEY=pplx-...
```

## Which key goes to which host

The chat key, `OPENAI_API_KEY`, goes to the chat endpoint. It is reused for another
service only when that service is on the **same scheme, host and port** as
`OPENAI_BASE_URL` (or `OPENAI_API_BASE`; blank means `https://api.openai.com/v1`).

| Key | Blank means | Sent to |
| --- | --- | --- |
| `EMBEDDING_API_KEY` | `OPENAI_API_KEY`, if `EMBEDDING_BASE_URL` (blank: OpenAI) is on the chat's origin | `EMBEDDING_BASE_URL` |
| `MEMORY_API_KEY` | `OPENAI_API_KEY`, if `MEMORY_BASE_URL` (blank: the chat's) is on the chat's origin | `MEMORY_BASE_URL` |
| `DECIDER_API_KEY` | `OPENAI_API_KEY`, if `DECIDER_BASE_URL` is on the chat's origin **and** uses `https` | `DECIDER_BASE_URL` |
| `DAYTONA_API_KEY` | nothing: it is required with Daytona | Daytona |

Anywhere else, the key must be set, or the feature stays off:

- **Embeddings or memory:** with the feature on, the app stops with "Set
  EMBEDDING_API_KEY" or "Set MEMORY_API_KEY". Set the key, or turn the feature off
  (`MEMORY_ENABLED=false`, and `RAG_ENABLED=false` for document search).
- **Decision model:** it stays off and a warning says why.

So a local chat server with a blank `EMBEDDING_BASE_URL` does not send `local` to
OpenAI. It asks for `EMBEDDING_API_KEY`.

One exception comes from LangChain. If `LANGSMITH_GATEWAY` is set (`true`, or a gateway
URL) while `OPENAI_BASE_URL` and `OPENAI_API_BASE` are blank, the chat model's requests
(and the memory model's, with a blank `MEMORY_BASE_URL`) go to the LangSmith gateway and
carry `OPENAI_API_KEY`. Set `OPENAI_BASE_URL` or unset `LANGSMITH_GATEWAY` to prevent it.

## Other variables

These are read by the libraries or the system, not by the app's own settings. All but
the gateway one can also go in `.env`.

| Variable | Default | What it does |
| --- | --- | --- |
| `XDG_CONFIG_HOME` | your home's `.config` | Where the OpenShell CLI keeps its gateway config. On Windows, point it at Ubuntu in WSL, without quotes (see [Sandbox](sandbox.md)) |
| `NO_COLOR` | | Set `1` to keep the Rich layout without colours |
| `MEM0_TELEMETRY` | `false` | Mem0's telemetry |
| `OPENSHELL_TELEMETRY_ENABLED` | on | Set `false` on the OpenShell **gateway** to stop its anonymous usage counts |
