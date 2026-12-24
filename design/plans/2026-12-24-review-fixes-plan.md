# Review fixes (v0.10.2) — Implementation Plan

**Goal:** fix the bugs found by the general review of v0.10.1 (68c1dbd), then refactor, correct the docs, and add a changelog and stronger CI.

**Spec:** this plan. The user approved the scope on 2026-12-24 (bugs, code organisation, documentation, changelog/CI, in separate commits, built by parallel Sonnet agents).

## How the work runs

1. **Foundation** (done first, alone): the rules several lanes need, in `persistence/files.py`.
2. **Wave 1, bugs:** five lanes in parallel, each in its own worktree and branch. A lane owns its files; no other lane edits them. One commit per task.
3. **Gate per lane:** a fresh reviewer reads the lane's diff against this plan and tries to break it. The builder fixes; the reviewer re-checks only the fixes. The same kind of bug twice stops the lane for a rethink.
   **Safety tasks (A1, B3, C1, C2, D2, D3) have a stricter gate:** the builder stops before committing and hands over the uncommitted diff; an adversarial reviewer tries to get something past it and mutates the rule to check that a test fails. Only then is it committed. The rule changes only as listed here.
4. **Integration:** lanes are cherry-picked onto `fix/v0.10.2-review-fixes`, then the whole suite runs.
5. **Wave 2, refactoring** (own plan, written against the merged code), then **docs, changelog and CI**, then a whole-branch review.

Nothing is pushed, merged into `main` or tagged without the user's word.

## Global constraints

- Test first: every fix starts with a test that fails on the old code, through the real path (real client on a mock transport, real runner, real manager), not a stand-in for the part that was wrong.
- Each fix covers its examples AND normal inputs that must stay as they are.
- No live model, network, Docker or sandbox. Never open `.env` or `data/`.
- Layers point one way (`tests/test_structure.py`): config/models → persistence/providers → core → features → startup → ui. A feature never imports another; only `ui/` prints or reads input.
- An existing test may change only where the task says the behaviour changes; anything else is reported, not edited.
- New tests go in a new file per task (`tests/test_<topic>.py`), so lanes never edit the same test file.
- A builder that needs a file outside its lane stops and reports it. It never edits it.
- Tests run only through `.superpowers/factory/t.sh`, never `uv run`. `test_pipeline_validate`, `test_pipeline_engine`, `test_delegation` and `test_reply_stop` depend on timing: a failure there is rerun once alone and reported either way.
- `README.md`, `pyproject.toml`, `uv.lock`, `.github/` belong to the docs wave. Lanes list the README lines they make wrong.
- Commit subject in the repo's style ("Area: what changes for the user"); no Co-Authored-By trailer.

## Lane A: terminal (`ui/`)

Owns `src/deep_agents_demo/ui/**` and its tests.

- **A1 Hidden control characters.** New `ui/cli/visible.py`: `visible(text: str) -> str`. CRLF becomes LF; newline and tab stay; every other C0/C1 control, DEL and bidi control (U+202A–202E, U+2066–2069) is shown as an escape such as `\x1b`. Used for approval summary, diff and full text, model and tool text, file names, notices and transcripts, in plain and Rich. Example: `rm -rf /work \x1b[1G\x1b[2K  Command: rm build/tmp.log` shows `rm -rf /work` and no ESC byte in both UIs. Accents, emoji, box drawing and the app's own colours are unchanged. Streamed text split inside a sequence is safe too.
- **A2 One action at a time.** Two action flags together, or an action with `--prompt`, is a `UsageError` naming both; nothing runs. `--tidy-sandbox --dry-run` still works. `--clear-sandbox` asks first unless `--yes`; no answer means no.
- **A3 An error doesn't close the chat.** In the interactive loop an ordinary exception from a slash command or a reply prints one plain line (`visible`, no traceback) and the chat goes on; Ctrl+C inside a slash command stops that command only. Quitting, EOF, stopped replies and a failed load behave as today. This replaces v0.9.4's "a provider error ends the chat, as today".
- **A4 `--prompt` tells the truth.** Stdout carries only the answer or the command's output; errors and "Attached …" go to stderr. Unknown command, refused command, failed reply and failed pipeline run exit 1; success exits 0.
- **A5 Windows paths in `/pipeline`.** Unquoted backslashes and apostrophes are kept: `check --from C:\Users\me\t.json`, `run p folder=C:\new\data`, `text=don't`. Double quotes still group words with spaces, and single quotes do when they open a word or a value.
- **A6 Small ones, one commit:** `/delete` of the current chat clears pending attachments; `/threads` shows local time; `--list-decisions` prints a label like `[/bug]` literally; a 64-character chat name leaves room to type at 40 columns; a failed pipeline design prints no traceback.

## Lane B: approved items (`core/items.py`, `core/delegation.py`, `features/skills`, `features/agents`, `startup/runtime.py`, `core/approvals.py`, `persistence/chats.py`, `persistence/versioned_store.py`, `persistence/pipeline_runs.py`)

- **B1 Skill files can't lock the app out.** `validate` refuses names `unportable_path` refuses, names equal ignoring case, and a file that is also a folder (`notes` with `notes/a.md`). `_sync_folder` builds a new folder and swaps it in; a skill that can't be written is skipped with a warning the UI shows, and the others stay. A bad skill already in the database no longer stops start-up.
- **B2 Bad YAML is an error message.** `split_frontmatter` raises `ValueError` for invalid YAML (`description: Use when: x`); every caller (create, update, import, folder reads, agent files) ends in a normal refusal.
- **B3 Saved is what was approved.** The change shown for approval is the one applied: the content is fingerprinted at approval, and if applying would save anything else, nothing is saved and the message says it changed after approval. Covers import, update, restore, publish and install, for skills and agents, and two changes in one reply. A change that never needed approval works as today.
- **B4 No approved agent goes missing.** `AgentManager.changed` is cleared before `refresh` reads the definitions (or replaced by a revision counter); an agent saved during a rebuild is picked up by the next `refresh`. A failed rebuild is retried as today. `restore_agent`, and `import_agent` whose file name differs from the agent's name, count as creating calls for a `task` in the same reply.
- **B5 Delegated runs belong to their chat.** Thread id `<chat thread>:task:<message id>:<call id>`; delete and rename include them; the same call id in two chats doesn't clash. Old `task-*` threads are left alone and reported in the hand-off.
- **B6 All or nothing.** A chat rename that fails part-way rolls back (LangGraph's `cursor()` commits in `finally`); a failed COMMIT in `versioned_store` and `pipeline_runs` rolls back too. A new chat can't be named after a Windows device (`nul`); an existing one can still be opened, renamed and deleted.

## Lane C: keys, stops and memory (`core/secrets.py`, `core/turns.py`, `config.py`, `providers/`, `features/memory`, `features/documents`, `features/pipelines/runner.py`, `startup/resources.py`, `.env.example`, `evals/`)

- **C1 Secrets.** Caught: `DB_PASSWORD=hunter22x`, `OPENAI_API_KEY=abcd1234efgh`, `{"password": "hunter22x"}`, `'client_secret': 'abcd1234'`, `export MY_TOKEN="abcd1234"`. Not caught: `max_tokens=4096`, `token_count: 1200`, `{"password": null}`, `the password policy is documented here`, `tokenizer = tiktoken`, `API_KEY=` (blank), `password_hash_rounds=12`. A placeholder (`OPENAI_API_KEY=your-key-here`) is caught, as `api_key=your-key-here` is today. **Next stops:** this rule also gates skills, agents, delivered files, attachments' reports and the decision log, so run `test_skills`, `test_agent_manager`, `test_files`, `test_outputs`, `test_memory`, `test_decision_log`, `test_pipeline_decide`, `test_pipeline_files`, `test_secrets_decimals`, and check that ordinary Python, YAML and JSON (`token = next(tokens)`, `password: str`, `secret_name: db`) that passes today still passes. Redaction masks the value and keeps the rest readable. The card rule is untouched.
- **C2 Keys stay with their host.** The chat key is reused for embeddings or memory only when the scheme, host and port match the chat's (the decider's rule, shared). Otherwise it is a clear settings error naming the variable to set, only when that feature is on. Plain OpenAI set-ups work unchanged, with a blank `OPENAI_BASE_URL` meaning api.openai.com. The tests in `test_config.py` that pin the old fallback to another host may change.
- **C3 Settings.** Booleans accept true/false, 1/0, yes/no, on/off in any case and refuse the rest. `EMBEDDING_DIMENSIONS` must be at least 1, `EMBEDDING_PROVIDER` is checked in any case, `API_REQUESTS_PER_MINUTE` must be finite and not negative.
- **C4 Stops reach every retry.** Embedding and decision retries check for a stop before each attempt and during the wait (at most 0.2 s late). `PipelineRunner` sets the check for its nodes, chat-model steps included. Embeddings use `API_TIMEOUT_SECONDS` and wait at most 120 s, `Retry-After` included; the 60 s back-off step stays. `test_embeddings_retry_pin.py` pins the uncapped wait and may change for that alone. A single Ctrl+C (pause) lets the running node finish, retries included; only the stop cuts them short, the node ends as stopped (never failed), and resuming works at once.
- **C5 Dropped connections retry.** The decider retries `httpx.TransportError` except `UnsupportedProtocol` and `LocalProtocolError`; the key is masked before a message is cut.
- **C6 Memory.** `remember` (add or update) and `forget` make the next recall search again, also in the same turn. When a search fails, the reply goes on without memories and one warning is shown per outage. `list_memories`, `forget` and `search_docs` return a readable tool error. `list_memories` says when its list is cut.
- **C7 Small ones, one commit:** an empty new answer never prints the previous turn's (`final_answer`); the decision eval counts chat tokens once, tested with the real client on a mock transport; `memory_recall.grade` matches whole words; `--rescore` refuses a cut answer and new runs save it whole.

## Lane D: files and sandbox (`features/images`, `features/files`, `features/attachments`, `features/guardrails`, `features/sandbox`, `core/tools.py`, `persistence/outputs.py`, `persistence/attachments.py`)

- **D1 Long pastes.** Path search is linear: 200,000 unbroken characters in under 1 s; the same paths are found as before in quoted, unquoted, Windows and mid-sentence cases.
- **D2 PDFs with images.** Random bytes in image streams never read as an action: seeded random streams totalling 20 MB pass, 20 seeds. Every script, launch, remote-action and disguised form refused today is still refused, including `/S%comment⏎/JavaScript`.
- **D3 Guardrails.** The command is read as shell words, per segment (`;`, `&&`, `||`, `|`, `&`, newline, continuation joined), looking through `env`, `VAR=x`, `sudo`, `xargs`, `time`, `nohup`, full program paths and `bash -c "…"`. Asks: `rm build -rf`, `rm --recursive x`, `git -C repo push`, `git --no-pager reset --hard`, `/bin/rm -r x`, `find . | xargs rm`, `git \⏎push`. Doesn't ask: `git status`, `git log --oneline -5`, `rm file.txt`, `git commit -m 'reset --hard docs'`, `ls -R`, `grep -r TODO .`, `python push.py`, and everything else in the existing safe list. **Strictly additive:** whatever the old patterns catch today still asks, quoted text included, as the README says; the new reading only adds. A command that can't be parsed falls back to the patterns. `DISABLED_TOOLS=delete` uses the same reading, so `/bin/rm x` and `\rm x` are blocked too; the shared parser lives in `core/`. **Not fully reviewed (the user's decision):** the reviewer's own list of disguised commands, its list of everyday commands that must not ask, and its extra `DISABLED_TOOLS=delete` cases were not run. These rest on the builder's tests and on reading the code.
- **D4 A gateway outage is called one.** An RPC error is reported as OpenShell being unreachable, never as missing Landlock, and never suggests `SANDBOX_ISOLATION=none`. A failed download is not `file_not_found` unless the file is missing. After an unavailable error the next call reconnects, once per call, safely with parallel calls.
- **D5 Images.** A decompression bomb is an `ImageError`; two same-named images in one second both survive; EXIF rotation is applied before scaling.
- **D6 Small ones, one commit:** `send_file` checks the size before downloading; local writes use `unportable_path` on Windows; JSON with a UTF-8 BOM is accepted; a briefly locked `outputs` index is not rebuilt (as `attachments` does).

## Lane E: pipelines and rooms (`features/pipelines` except `runner.py`, `features/orchestration`, `core/middleware.py`, `core/assembly.py`, `examples/pipelines`)

- **E1 Rooms keep thinking.** `SubagentCallCap` counts per run, not per thread; resuming after an approval doesn't reset it. A participant with a limit of 2 answers on its third turn.
- **E2 `check` finds what would fail.** Refused, each with its own code and a message naming the fix: classify labels that are reserved (`reason`, `confidence`), not text, empty or not a list; an empty score level; a probability branch on a label or level that doesn't exist (literal labels only); node ids with `:` or `|`, or `__start__`/`__end__`; schema properties Pydantic can't hold (`_id`, `model_config`, `model_dump`); a report section without `heading` or `value`; two equal headings in a JSON report; negative limits; `one_of` not covering its branches without `else`. Labels and levels share one rule with the ops. The shipped examples and every documented pipeline stay valid.
- **E3 Parallel ends.** With several `finish` nodes the run's status is the most serious one, whatever the order: `needs_input` outranks `completed`. This is decided in `runner.py::_final`; lane E may edit that one function, lane C the rest of the file.
- **E4 The model is told its limits.** `max_chars`, `max_length` and `max_items` appear in the first prompt and the schema.
- **E5 Files.** `file.write` refuses a name the disk can't hold (`unportable_path`, local mode) with a clear node error; a resumed write reuses the name it chose; titles and headings in Markdown reports are escaped like body text and kept on one line (a line break becomes a space). The shipped examples' reports stay byte for byte the same.
- **E6 Small ones, one commit:** a provider error is not reported as `invalid_output` and not retried as one; a room result survives a failed transcript write; the generated guides are refreshed.

## Foundation (committed with this plan)

`persistence/files.py`: `user_folder(user) -> str` (moved from the sandbox scope; now used for uploads, skills, room transcripts and input history) and `unportable_path(rel) -> str | None`. A user whose name has capitals, spaces or symbols gets a new folder; the old one stays on disk and is not read, because it may be shared with a look-alike user.

## Later, not in this plan

Retry a failed run from its failed node; pipeline cost limits; `--doctor`; `--prompt --json`; chat backup; memory limit for local MarkItDown; Dockerfile digests; replacing `meteorjson` before 2027-05-31. Word fields in parts with unusual names (`word/header1.XML`).

**PDF check:** one known gap, older than this plan, found in review. It gets its own change and review.

**Faster full test suite** (asked by the user on 2026-12-24), for `uv run` on a developer's machine and for CI. Measured on 87 files and 2,065 tests, on Windows with 16 cores: every process spends about 3.5 s loading libraries, more than half the time of a typical file; six processes that each run a group of files take 2 minutes, with other work going on. To do: one project command that runs groups in parallel (as many as free memory allows), runs a failing file again by itself and keeps the real-data guard; block the network in tests; shorten the slowest file (`test_reply_stop.py`, about 40 s, a third of the whole); the same groups as parallel CI jobs. Target: under one minute locally.

## Findings not fixed here, and why

- Orchestration eval: false findings and unused swarms are not shown in the results table (eval reporting; roadmap).
- Real-data guard for the whole suite: done with the CI wave.
- `threshold`/`outcome` always empty in the decision log, and the log's unlimited growth: as designed.
- Two app copies writing the same JSON index: Qdrant's lock normally prevents it.
