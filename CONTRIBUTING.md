# Contributing

This page is for changing the code: how to set it up, run the tests and decide where a
new thing goes. Issues and pull requests are welcome. Keep the demo small: it is meant
to be read in one sitting. The shortest loop:

```bash
uv sync --locked
uv run python tools/run_tests.py
```

## Set-up

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ohGioggio/deep-agents-demo.git
cd deep-agents-demo
uv sync --locked                    # add --extra attach to convert attached PDF and HTML files locally
cp .env.example .env                # only needed to run the app; the tests need no keys
uv run deep-agents-demo --help
```

See [Configuration](guides/configuration.md) for the settings. Keep `.env` out of
version control; it is already in `.gitignore`.

```text
deep-agents-demo/
├── src/deep_agents_demo/   # the agent, tools and integrations
├── tests/                  # offline unit tests
├── evals/                  # live evals (memory recall and updates, files, orchestration, pipelines)
├── examples/               # example pipelines, with the results of a live run
├── changelogs/             # what changed, one file per version
├── guides/                 # the documentation
├── docs/                   # your documents for search (git-ignored, except the example)
├── sandbox/                # OpenShell sandbox image (Dockerfile)
├── tools/                  # scripts for releases
├── policy.yaml             # OpenShell sandbox policy
├── data/                   # memory and document vectors, run history (created on first run)
└── demo_workspace/         # agent files and the seeded skills (created on first run)
```

## Tests

```bash
uv run python tools/run_tests.py                                 # everything, in parallel (-j N: processes)
uv run python -m unittest tests.test_memory                      # one file
uvx ruff@0.17.8 check                                            # the lint CI runs
uvx mypy@2.5.0 --python-executable .venv/bin/python               # the type check CI runs (Windows: .venv/Scripts/python.exe)
```

A file that fails is run again by itself, since some tests measure time; the summary names it.
The tests run offline and need no API keys. They cover, among other things:

- **Document search:** a real local Qdrant with fake embeddings covers indexing,
  retrieval, reindexing and persistence.
- **Memory:** the write policy (secrets refused before reaching Mem0, secret rewrites
  deleted, redaction), user scoping for `list_memories` and `forget`, and automatic
  recall inside the real Deep Agents graph: memories reach the model but never the saved
  conversation.
- **Embeddings:** NVIDIA request bodies checked against a mocked HTTP endpoint.
- **Chats:** listing, transcripts, rename and delete on a real SQLite checkpoint file
  through the real agent graph, plus every slash command.
- **Agent:** the real Deep Agents graph with a fake model checks that skills reload on
  every message; seeding and skill format are checked too.
- **OpenShell:** the backend and `--clear-sandbox` run against a fake session, and on
  Linux (as in CI) also end to end through a real bash, including all of Deep Agents'
  file tools.
- **Policy:** `policy.yaml` is checked to enforce every rule.
- **Repository:** no private file, key or home folder is committed, and the version in
  `pyproject.toml` has its changelog, listed in the index.
- **Structure:** the layering rules below, and the CLI's exact output, through a
  recording front end that renders with the real CLI renderer.

Live model calls and real OpenShell or Daytona sandboxes are not covered. The
OpenShell policy was checked by hand against a running sandbox. CI runs the tests on
Ubuntu (Python 3.11, 3.12, 3.13) and Windows (3.13). The evals in `evals/` make paid
calls; see [Evaluations](guides/evaluations.md).

If you change pipeline ops or their error codes, refresh the generated blocks of the
pipeline guides, or a test fails:

```bash
uv run python -m deep_agents_demo.features.pipelines.docs
```

## Layers

A module imports only from its own layer or a lower one, a feature never imports
another feature, and only `ui/` talks to the terminal. `tests/test_structure.py` checks
all three.

```text
config, models  →  persistence, providers  →  core  →  features  →  startup  →  ui
```

| Layer | What is in it |
| --- | --- |
| `config.py`, `models/` | Settings, and the plain data that crosses to a front end |
| `persistence/`, `providers/` | Storage, and outside services (chat, embeddings, decisions) |
| `core/` | The engine: features, turns, approvals, the tools registry. No terminal, no wiring |
| `features/` | One folder per capability |
| `startup/` | Wiring only: what is opened once, and one user's agent |
| `ui/` | The command line (`ui/cli/`), and a reserved place for a GUI |

Only `config.py` reads the app's settings from the environment; each component gets
just the part it needs. The full file map is in [Architecture](guides/architecture.md).

## Where a new thing goes

- **A capability** is a folder in `features/` with a function returning a `Feature`
  (a prompt section, tools, middleware, read-only lookups for the `researcher`, skill
  folders), added to `features()` in `startup/runtime.py`.
- **A setting** goes in `config.py` (read and validated there), in `.env.example` and in
  [Configuration](guides/configuration.md).
- **A sandbox provider** is a function in `features/sandbox/providers.py` decorated with
  `@SANDBOXES.register("name")`, also listed in `config.SANDBOX_PROVIDERS`; a test keeps
  them in step.
- **A slash command** is a `ChatSession` method in `ui/cli/session.py` decorated with
  `@command`; the lookup and `/help` are built from the decorators. Add it to
  [Commands](guides/commands.md).
- **A command-line option** is declared in `ui/cli/main.py`, and its work goes in
  `ui/cli/commands.py`.
- **A tool only a skill needs** is listed in its feature's `skill_only` and in that
  skill's `allowed-tools`; the agent sees it once it reads the skill.
- **A tool that needs approval** is listed in its feature's `approvals`, by name (always
  ask) or as `(name, when)` to ask only when `when(request)` says so.
- **A front end** (a GUI, a server) implements the ports in `core/ports.py` and runs
  turns with `core.turns.run_turn`; see [ui/gui](src/deep_agents_demo/ui/gui/README.md).

## Commits and pull requests

Write the subject as `Area: what changes for the user`, in plain words:

```text
Chat: the input box appears at once and the agent loads in the background while you type
Files: /files diff says when a kept version is missing, not that the list can't be read
Docs: a commands guide lists every option, every / command and the exit codes
```

Run the tests and the lint before you open a pull request. If a user would notice the
change, say so in the pull request: the release collects those lines in
[changelogs/](changelogs/README.md).

## Branches and releases

`main` can always be released. Work happens on a short branch (`fix/...`, `feat/...`,
`docs/...`) and reaches `main` through a pull request with CI green.

A patch number (v0.10.**2**) is for fixes, a minor one (v0.**11**.0) for features. To
release:

1. On the branch, set the version in `pyproject.toml`, run `uv lock`, and give the version
   its file, `changelogs/vX.Y.Z.md`, with the title `# vX.Y.Z (YYYY-MM-DD)`, and a row in
   [the index](changelogs/README.md).
2. Merge the pull request and wait for CI to be green on `main`.
3. Tag that commit, never one whose CI is still running or red:

   ```bash
   git tag -a vX.Y.Z -m "vX.Y.Z: what it brings"
   git push origin vX.Y.Z
   ```

The tag starts the Release workflow. It checks that the tag is on `main` and matches the
version and its changelog, runs the tests again, and publishes the GitHub release with
that file as its text. Every Monday the Dependencies workflow looks for known
vulnerabilities in the locked packages.
