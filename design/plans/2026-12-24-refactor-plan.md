# Code organisation: plan (wave 2 of v0.10.2)

**Goal:** the big files split along the boundaries they already have, and code that exists twice exists once. Nothing a user sees changes, except the four small fixes marked FIX.

**Spec:** this plan, and the global constraints of `2026-12-24-review-fixes-plan.md` (layers, no network, no `.env` or `data/`, tests only through `t.sh`).

## Rules for every task

- **Behaviour stays.** Same messages, exit codes, files on disk, database contents, order of events and import cost. Code moves as it is; it is not rewritten on the way. Something wrong found on the way is reported, not fixed.
- **Existing tests are the proof.** They change only in import paths and patch targets, never in what they assert. A test that patches a module global must still patch the place where it is used.
- **No leftovers:** no re-exports, aliases or empty shells at the old place; every importer (src, tests, evals) uses the new path. A file outside your area may be edited for its import lines only.
- **Start-up stays fast:** `test_fast_start` passes; a heavy import that is inside a function stays inside a function.
- A new module has a docstring that says what it is for, and one job. Don't split further than the plan: small files with one caller are not a goal.
- One commit per task. Subject: "Code: ...". FIX tasks: a test seen failing first, own commit, subject in the usual style.

## R1. The chat (`ui/cli/`)

1. `repl.py`: `ChatSession` and what only it uses move to `ui/cli/session.py`; `runners_for`, `ctrl_c_runner`, `pipeline_executor`, `pipeline_design_recorder`, `_NewestWorkers` to `ui/cli/runners.py`.
2. `run_chat` (222 lines) becomes a small class in `repl.py` with one method per step (open, begin, read a line, wait for the load, run a line, report an error, close). The order of the teardown, the handling of Ctrl+C and the one-shot path stay exactly as they are.
3. FIX: a settings or key error made for the user has its own class (a `ValueError` in `config.py`), so a one-shot command shows one line for it and a bug's plain `ValueError` keeps its traceback.
4. FIX: `/files diff` with a missing kept version says that, not that the file list can't be read.

## R2. Pipelines (`features/pipelines/`)

1. `validate.py`: edges, cycles, scenarios and `paths` move to `graph.py`; `_Checker` with its types to `checker.py`; the rules stay in `validate.py`.
2. A rule about one op lives beside that op: `Op` gets an optional check, and the tables of op ids in `validate.py` (`_CONDITION_ARGS`, `_LITERAL_SCHEMA_OPS`, `_LIMIT_ARGS`, `_CLASSIFY_OPS`, the `report.render@1` and `decide.score@1` cases) go. The diagnostics, their order included, are the same for every definition in the tests, the examples and the guide.

## R3. Stores and turns (`persistence/`, `core/turns.py`)

1. One way to open a database, `persistence/database.py`: the connection, the lock's rules, closing after a failed set-up, and a schema version in `PRAGMA user_version`. The four stores use it with the timeouts and transaction modes they have now. A database made by v0.10.1 opens unchanged, with all its rows, and v0.10.1 can still open one touched by the new code.
2. The per-chat folders of `outputs.py` and `attachments.py` (claim, owner file, delete, rename and the undo of both) become one class in `persistence/chat_folders.py`. **SAFETY:** it deletes user files. The confinement check, the owner file going last and the undo stay for both; the differences (the attachments' `NEXT` file) stay too.
3. `core/turns.py`: how a tool result is summarised (`_parsed` to `summarize_result`) moves to `core/results.py`, and `_Progress` with `_Run` to `core/progress.py`.

## R4. Rooms, files, approvals (`features/orchestration/`, `features/files/`, `core/items.py`)

1. `rooms.py`: speaker policies to `speakers.py`; the parts of `RoomRunner` about the opening round (`_open*`, `_opening*`, `_worker_opening`, `_hold_position`, `_record_openings`, `_Openings`) to `openings.py`; `_run` (126 lines) in named steps.
2. `features/files/validate.py`: the PDF check to `pdf_check.py`, unchanged (**SAFETY:** moved, not edited).
3. FIX: the file list of an approval summary has a cap for the whole list, so many long names can't fill the screen; what is cut is in the full text.

## R5. Tests (after R1 to R4 are merged)

1. The fakes that exist several times (`Model`, `call`, `FakeBackend`, `Collect`, `Workspace`, `console`, `codes`) live once in `tests/support/`, and a test file no longer imports another test file for its helpers.
2. `test_structure.py`: the finished migration's leftovers (`LEGACY`, `IO_PENDING`) go; it also catches writing through `sys.stdout`/`sys.stderr`/`sys.stdin` outside `ui/`, circular imports between modules, and a source file over 600 lines (a list with a reason for each exception).

## Gate

A reviewer per area compares old and new: every moved function is the same text (`git diff --color-moved`, or by `ast`), no test's assertions changed, nothing left behind. R3.2 and R4.3 are read before they are committed. Then the full suite once, and one commit per area.
