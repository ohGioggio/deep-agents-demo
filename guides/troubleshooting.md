# Troubleshooting

What to do when the demo says something went wrong; find your message below.

Start by checking `.env` in the project root against [configuration](configuration.md).
For example, "Fill in OPENAI_API_KEY and AGENT_MODEL" is fixed by these lines:

```dotenv
OPENAI_API_KEY=your-real-key
AGENT_MODEL=your-model-name
```

## Start-up and keys

- **"Fill in OPENAI_API_KEY and AGENT_MODEL".** `.env` is missing or still has the
  placeholder values. It must sit in the project root.
- **"Set EMBEDDING_API_KEY" or "Set MEMORY_API_KEY".** `OPENAI_API_KEY` is reused
  only for a URL with the same scheme, host and port as the chat's. Set the key.
  Or turn off both `MEMORY_ENABLED` and `RAG_ENABLED` (for `MEMORY_API_KEY`,
  `MEMORY_ENABLED=false` is enough).
- **URLs not loading from `.env`.** Lines must not end with a backslash or contain
  escaped URLs such as `https\://`.
- **"Couldn't start: the document index is in use by another copy of the app"**
  (or an "already accessed by another instance of Qdrant client" error). Another
  process has `data/` open. Close the other chat or indexing run.
- **"nvidia/nemotron-3.5-embed-8b returns 4096 dimensions".** Set
  `EMBEDDING_DIMENSIONS=4096`.

- **"the microphone can't be opened" or "gives only silence".** Another program is using it,
  or the terminal isn't allowed to. On Windows: Settings, Privacy & security, Microphone,
  "Let desktop apps access your microphone". On macOS: System Settings, Privacy & Security,
  Microphone. The app uses the system's default microphone; if it doesn't see one
  you have just plugged in, restart it.
- **F2 or F3 does nothing.** Some terminals keep these keys for themselves; free them in the
  terminal's settings.

## Documents and memory

- **"No documents indexed".** Run `uv run deep-agents-demo --index-docs docs`.
- **"Returned embedding width differs from EMBEDDING_DIMENSIONS".** Set the real
  width of your model. If the memory index was created with the wrong size, stop
  the app, back up `data/memory_vectors/` and move it aside; a new index is
  created on the next start, without the old memories.
- **"Error code: 500 - service inference failed" from NVIDIA,** often while
  indexing. NVIDIA returns this for two different things: its hosted
  `nemotron-3.5-embed-8b` fails on some requests with more than one text, and the
  free tier's rate limit (about 40 requests per minute per key) is reported the
  same way, not as a 429. The client handles both: it splits failing batches,
  remembers the size that works, and retries single texts with waits of up to a
  minute. To avoid the errors, set `EMBEDDING_BATCH_SIZE=1` and
  `API_REQUESTS_PER_MINUTE=40`.
- **"NVIDIA is not accepting images at the moment; answering without them."** NVIDIA checks each image
  first, and that check is down (the 503 "content safety screening is temporarily unavailable").
  The image stays in the chat; the app tries one again after five minutes.
- **Switched embedding models.** Run `--rebuild-memory` and `--index-docs docs`; see
  [Changing the embedding model](memory-and-documents.md#changing-the-embedding-model).

## Skills

- **The agent ignores a new or edited skill.** Skills are reloaded with every
  message, so check that the folder name matches `name:` in `SKILL.md` and that
  the frontmatter has a `description`. Skills under `user-skills/` and
  `installed-skills/` follow the database; change them through the agent.
- **"Warning: Skill ... couldn't be written to disk".** Close the program that has
  a file of that skill open. It is tried again at the next skill change or start.

## Sandbox

More in the [sandbox guide](sandbox.md).

- **"OpenShell sandbox ... not found".** Create it with the command in the
  message, or set `OPENSHELL_SANDBOX_NAME` / `OPENSHELL_WORKSPACE` to match it.
- **"no active gateway" or connection errors.** Run `openshell status` and make
  sure Docker is running. On Windows, check `XDG_CONFIG_HOME` in `.env`, and
  after a reboot run `systemctl --user restart openshell-gateway` in Ubuntu.
- **OpenShell file tools fail with "python3: command not found".** The sandbox was
  created from the default image; recreate it with `--from`.
- **A command can't download something.** The policy denied it. Check
  `openshell logs`, then add a rule to `policy.yaml` and apply it with
  `openshell policy set`.
- **Daytona sandbox won't attach.** Start a stopped sandbox in Daytona before
  reusing it. Daytona can't isolate chats, so set `SANDBOX_ISOLATION=none`.
