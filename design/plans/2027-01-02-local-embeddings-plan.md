# Local embeddings with llama.cpp

**Goal:** `EMBEDDING_PROVIDER=local` in `.env` makes memory and document search use EmbeddingGemma 2 on this
computer, through the `llama-server` program of llama.cpp. No key, and no text sent out for embeddings.

**Why:** NVIDIA's hosted `nemotron-3.5-embed-8b` and `-1b` answer 400 "DEGRADED function cannot be invoked"; forum
posts say since 2026-12-22 and 2026-12-19. No date for a fix was found.

## Trial (2027-01-02, nothing downloaded)
The user's own llama.cpp (build 13729, from Unsloth) and cached `google/embeddinggemma-2`, converted to one 310 MB file
(text part, Q8_0). 40 made-up memories, 26 in English and 14 in Italian; one question in each language for every memory.

| | English questions | Italian questions |
|---|---|---|
| Right memory first | 32 of 40 | 36 of 40 |
| In the first five | 39 of 40 | 39 of 40 |
| The same without the two labels | 27 first, 37 in five | 30 first, 38 in five |

On the processor: about 30-35 ms per search (worst 60), 40 memories stored in about 1 s, ready in 2.5 s, 315 MB of memory.
**The graphics card was not measured:** this llama.cpp lists no device (CUDA library files not found). It isn't needed.

## The settings
```
EMBEDDING_PROVIDER=local        # auto, nvidia, openai, local
EMBEDDING_MODEL_FILE=...        # the .gguf file
LLAMA_SERVER=...                # blank: found on PATH or in ~/.unsloth/llama.cpp
EMBEDDING_DEVICE=auto           # auto: the card if llama.cpp lists one with enough free memory; gpu; cpu
```
`EMBEDDING_DIMENSIONS` is 768 by default when local. Instead of a file, `EMBEDDING_BASE_URL` can name a server already running.

## Rules
- No new Python package: the app already speaks this format. Without `local`, nothing changes.
- The device may change by itself, the model never does: vectors of two models can't be compared. When the local model
  can't run, the app says why and replies without memories, as today.
- The server listens on 127.0.0.1 only, on a free port, with a random key made at each start, and always stops with the app.
- The user's memories are never changed without a backup and a yes.

## Task 1: settings
`config.py`, `.env.example`, `tests/test_config.py`. The settings above; `local` needs no key. A missing program or
file gives one line that says what to set.

## Task 2: the labels
`providers/embeddings.py`, `tests/test_embeddings.py`. Search `task: search result | query: `, store
`title: none | text: `, as in the model's own file. Other providers send exactly what they send today.

## Task 3: the program
New `providers/llama_server.py`, new `tests/test_llama_server.py` (with a stand-in program), `startup/resources.py`.
- Started at the first search or in the background after the box opens; one for the app, shared by agents.
- Ready check with a time limit; stopped on a normal end, Ctrl+C and an error. Stopped unexpectedly: started once more.
- `auto` leaves the choice to llama.cpp, which fits the model to the card's free memory; `gpu` asks `--list-devices`.

## Task 4: never mix two models
`features/memory/service.py`, `features/documents/index.py`, tests. Each index records the model and vector size that
made it. A different setting stops memory search with one line naming the command to run. An index without a record is
from before: its vector size is compared.

## Task 5: rebuild the memories
New `features/memory/rebuild.py`, `ui/cli/main.py`, tests. `--rebuild-memory` counts the memories, asks, copies the old
index to a dated folder, embeds the saved texts in a new index, checks counts and ids, and only then swaps. Interrupted
or failed: the old index is still in place. Every user's memories, with ids, dates and owners unchanged. First read
which collections Mem0 2.2.1 keeps there. Documents: `--index-docs` replaces its index (it failed for another vector size on Windows: fixed).

## Task 6: the guides
README, `guides/configuration.md`, `guides/memory-and-documents.md`: turning it on, where to get llama.cpp and the
ready-made 310 MB file (`ggml-org/embeddinggemma-2-GGUF`), what needs a rebuild.

## Checks
Related tests, types and lint per task; the full suite once. CI never needs the model. Then on the user's computer, with
their yes: the model file moved to a lasting place, the rebuild, a remembered fact found again.

## Not in this plan
Searching pictures and audio, installing CUDA, shipping llama.cpp with the app.
