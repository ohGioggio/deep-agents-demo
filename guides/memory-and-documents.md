# Memory and documents

How the agent remembers facts about you across chats, and how it searches your own documents.

```bash
uv run deep-agents-demo --user alice --thread first
```

Say `Remember that I prefer pine trees and use uv for Python.`, quit, then:

```bash
uv run deep-agents-demo --user alice --thread second
```

Say `Recall my preferences and plan a city under 100000 triangles.`

## Long-term memory

<p align="center"><a href="../assets/memory.svg"><img src="../assets/memory.svg" width="100%" alt="Long-term memory: remember refuses secrets, shows a decider your 5 most similar memories and the last 6 chat messages, then adds, updates, leaves as known, or asks to forget. Memories are recalled into later chats. Live eval, 3 runs, Mem0 add against remember: clean sequences 33% to 96%, stale memories per sequence 0.7 to 0.0, seconds per write p50 30.2 to 23.7."/></a></p>

The memory tools work only on the current `--user`:

| Tool | What it does |
| --- | --- |
| `remember` | Saves a fact, only when you ask. Refuses secrets. Updates, skips or proposes forgetting a memory that already covers it |
| `recall` | Searches your memories (only when `MEMORY_RECALL` is `tool` or `both`; in `auto` they arrive by themselves) |
| `list_memories` | Shows what is remembered about you, with ids (up to 100). Try `What do you remember about me?` |
| `forget` | Deletes one memory by id, after your approval. Try `Forget that I like red cars.` |

`MEMORY_ENABLED=false` turns Mem0 off; saved preferences then go to
`demo_workspace/memories/AGENTS.md`, one file shared by every `--user`.

### How memories reach the agent

`MEMORY_RECALL` sets it:

| Mode | How it works | Trade-off |
| --- | --- | --- |
| `auto` (default) | Up to 5 memories most relevant to your message are added to the system prompt; there is no `recall` tool | Never forgets to look. A memory search per message, and up to 5 memories added to each prompt |
| `tool` | The agent calls `recall` when it thinks a preference matters | No search when memory isn't needed, but it may not think to look, and each recall costs a model call |
| `both` | Automatic recall, plus the `recall` tool | For when the injected memories aren't enough; in the eval the agent never needed the tool |

Automatic recall searches once per message, and again when the memories change.
It only changes the prompt sent to the model: nothing is added to the saved
conversation. If the search fails, you get one warning and a reply without
memories. To compare the modes on your own model, run the
[memory eval](evaluations.md).

### Secrets are never stored

Before anything reaches Mem0, `remember` checks it for passwords and secret
values, API keys (OpenAI, Anthropic, NVIDIA, AWS, GitHub, Slack, Google,
Stripe), bearer tokens, JSON web tokens, private keys, credentials in URLs,
payment card numbers and long random tokens. A match is refused and the agent is
told why, so the secret never reaches the memory model or Mem0's history
database. The same check applies to the text the memory model proposes, and
memories shown by `recall`, `list_memories` or automatic recall are redacted, in
case an older one slipped through. The detector errs on the side of refusing.

### How a write is decided

Mem0 does not rewrite the fact, but the `MEMORY_MODEL` may: a new fact is stored
in its wording (a short third-person sentence), or as given when it offers none,
when there is no saved memory yet, or when the decision fails. Before storing,
`remember` searches your five saved memories most similar to it and
takes the last six chat messages. Both go to the `MEMORY_MODEL` with secrets
redacted, and it returns one decision:

- **added**: the fact is new.
- **updated**: the fact changes a saved memory (`Lives in Milan` replaces
  `Lives in Rome`). The result has the memory before and after.
- **already known**: a saved memory says it. Nothing is stored.
- **to forget**: you took a memory back. Nothing is deleted yet; the agent calls
  `forget` with its id and you approve.

The model may only name a memory it was shown; any other id adds the fact
instead. If the decision fails, the fact is added and the reply says why. With no
saved memory, the model isn't asked. How well this works is measured in
[evaluations](evaluations.md).

- **Across chats.** Memories belong to the user, not the chat.
- **Scoped deletes.** `forget` only deletes your own memories; another user's id
  gets the same answer as an id that doesn't exist.
- **One place for the rules.** `MemoryService` is the only code that talks to Mem0
  for a user, and its `WritePolicy` (secret detection and redaction) can be
  swapped.
- **Not authentication.** `--user` is a name. The document index,
  `demo_workspace/memories/` and a shared sandbox are not per user: this is a
  single-user demo.

## Searching your documents (RAG)

Put UTF-8 `.md` and `.txt` files in `docs/`, index them, then ask. What you add
there is ignored by git; only `example_requirements.md` is part of the repo.

```bash
uv run deep-agents-demo --index-docs docs
uv run deep-agents-demo --prompt "Search the documents for the default triangle budget and cite the source."
```

- **Full rebuilds.** Indexing replaces the whole collection, so chunks of deleted
  files disappear. With nothing to index, the old index is kept.
- **The agent knows what's indexed.** The document names (the first 30, then a
  count) are in its system prompt, so it calls `search_docs` when they could
  answer, and says so when they have nothing relevant.
- **Cited results.** A search returns up to four passages with source, chunk and
  score.
- **Text only,** at most 2 MB a file; a larger one stops the indexing and the old
  index is kept. Hidden files and links are skipped. To read
  a PDF or an Office file, [attach it](files.md) to a chat.
- **One process at a time.** The local Qdrant folder can be opened by one process,
  so don't index while a chat is running.

`RAG_ENABLED=false` turns document search off.

## Embeddings

Memory and documents share one embedding model. `OPENAI_API_KEY` is reused for it
only when `EMBEDDING_BASE_URL` has the same scheme, host and port as the chat's
URL; otherwise set `EMBEDDING_API_KEY`. The same rule holds for `MEMORY_API_KEY`
and `MEMORY_BASE_URL`. `API_TIMEOUT_SECONDS` applies to embedding requests too.
All settings are in [configuration](configuration.md).

### Embeddings on your computer

With `EMBEDDING_PROVIDER=local`, [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)
runs on your computer through [llama.cpp](https://github.com/ggml-org/llama.cpp). It needs no
key, and no text is sent out to be embedded.

1. Install llama.cpp, or use the one that came with Unsloth.
2. Download `embeddinggemma-2-Q8_0.gguf` (310 MB) from
   [ggml-org/embeddinggemma-2-GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF).
3. In `.env`:

```dotenv
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL_FILE=/path/to/embeddinggemma-2-Q8_0.gguf
```

The app starts the model in the background and stops it when you leave. It uses about 300 MB of
memory; a search took about 30 ms on a laptop processor. With `EMBEDDING_DEVICE=auto` it uses
the graphics card when llama.cpp can. To use a server you run yourself, set `EMBEDDING_BASE_URL`
to it instead of the file; only an address on this computer is accepted.

The app adds EmbeddingGemma's own labels to each text, so another model may find less.

### Changing the embedding model

Vectors of two models can't be compared. After a change the app says so, replies without
memories, and waits for you to index them again:

```bash
uv run deep-agents-demo --rebuild-memory
uv run deep-agents-demo --index-docs docs
```

The first asks before it starts, covers every user's memories, and keeps the old index in
`data/memory_vectors.before-<date>`. To go back, restore the old settings, put that folder back
as `data/memory_vectors` and delete `data/memory_index.json`. Memories saved after the change
are only in the new index.

### NVIDIA NIM embeddings

```dotenv
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-8b
EMBEDDING_PROVIDER=nvidia
EMBEDDING_BASE_URL=https://integrate.api.nvidia.com/v1
EMBEDDING_DIMENSIONS=4096
EMBEDDING_API_KEY=your-nvidia-key
```

Leave out `EMBEDDING_API_KEY` if the chat also goes to NVIDIA.

- **Raw strings, float vectors.** Never OpenAI token-ID arrays.
- **Passage and query modes.** `input_type=passage` when indexing or saving
  memories, `input_type=query` when searching.
- **Batches of 16** (`EMBEDDING_BATCH_SIZE`).
- **Auto-detection.** `EMBEDDING_PROVIDER=auto` recognises
  `integrate.api.nvidia.com`; set `nvidia` for a self-hosted NIM.

Errors from NVIDIA are in [troubleshooting](troubleshooting.md).
