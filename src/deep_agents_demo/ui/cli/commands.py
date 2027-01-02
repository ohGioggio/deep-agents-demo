"""One-shot commands: index documents, clear the sandbox, manage chats.

They report bad input by raising ``UsageError``; the CLI turns that into its
usual error message, so these functions don't depend on argparse.
"""
import sys
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from deep_agents_demo.config import Settings
from deep_agents_demo.core.results import format_size
from deep_agents_demo.core.secrets import redact
from deep_agents_demo.features.documents.index import DocumentError
from deep_agents_demo.features.memory.rebuild import RebuildError, count_memories, rebuild_memories
from deep_agents_demo.features.sandbox.providers import clear_sandbox
from deep_agents_demo.persistence.decisions import DecisionLog
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.persistence.runs import RunStore
from deep_agents_demo.startup.resources import (
    decider_problem,
    document_index,
    embeddings,
    make_decider,
    sandbox_backend,
)
from deep_agents_demo.startup.runtime import chat_folders, history_runtime
from deep_agents_demo.startup.workspace import prepare_workspace
from deep_agents_demo.ui.cli.errors import (  # noqa: F401 (UsageError is also exported here)
    UsageError,
    files_unreadable,
    opening_features,
)
from deep_agents_demo.ui.cli.prompts import confirm
from deep_agents_demo.ui.cli.render import (
    format_decisions,
    format_files,
    format_run,
    format_runs,
    format_table,
    format_transcript,
)
from deep_agents_demo.ui.cli.richui.tables import RichTables
from deep_agents_demo.ui.cli.richui.theme import make_console
from deep_agents_demo.ui.cli.visible import one_row, shown_name, visible


def show(*args, **kwargs) -> None:
    """``print`` for what comes from outside: chats, files, the sandbox, errors."""
    print(*map(visible, args), **kwargs)


def index_docs(settings: Settings, folder: Path) -> None:
    folder = folder.resolve()
    if not folder.is_dir():
        raise UsageError("--index-docs must name an existing directory")
    prepare_workspace(settings)
    with opening_features():
        index = document_index(settings, warn=lambda message: show(visible(message, strict=True), file=sys.stderr))
    try:
        show(f"Indexed {index.index(folder)} chunks from {shown_name(folder)}")
    except DocumentError as error:  # as at opening: one line; any other error is a bug's
        print(one_row(error, strict=True), file=sys.stderr)
        raise SystemExit(1) from None
    finally:
        index.close()


def rebuild_memory(settings: Settings, yes: bool = False, ask=input) -> None:
    """Index the saved memories again with the embedding model the settings name now."""
    data, chosen = settings.paths.data, settings.embeddings
    with opening_features():
        embedder = embeddings(settings, warn=lambda message: show(visible(message, strict=True), file=sys.stderr))
    try:
        count = count_memories(data)
        if not count:
            show("No memories are saved yet; the next one is indexed with the new model."
                 if not (data / "memory_vectors").is_dir() else "No memories are saved; the empty index is made again.")
        elif not yes and not confirm(f"Index {count} memories (every user's) again with {one_row(chosen.model)}? "
                                     "The old index is kept in a dated folder.", ask):
            show("Nothing was changed.")
            return
        if (data / "memory_vectors").is_dir():
            count, backup = rebuild_memories(data, embedder, chosen.model, chosen.dimensions)
            show(f"Indexed {count} memories with {one_row(chosen.model)}. The old index is in {backup}")
    except RebuildError as error:
        print(one_row(error, strict=True), file=sys.stderr)
        raise SystemExit(1) from None
    finally:
        embedder.close()


def setup_voice(settings: Settings, yes: bool = False, ask=input, client=None) -> None:
    """Download the voice files dictation needs, after showing what comes from where."""
    from deep_agents_demo.features.voice import VoiceError
    from deep_agents_demo.features.voice.dictation import INSTALL, installed
    from deep_agents_demo.features.voice.download import fetch, missing
    folder = settings.paths.data / "models" / "tinyasr"
    wanted = missing(folder, check=True)  # a damaged file is fetched again
    if wanted:
        for file in wanted:
            show(f"  {format_size(file.size):>8}  {file.name}  from {urlsplit(file.url).hostname}")
        total = format_size(sum(file.size for file in wanted))
        if not yes and not confirm(f"Download these {len(wanted)} files ({total}) to {folder}?", ask):
            show("Nothing was downloaded.")
            return
        try:
            fetch(folder, client, said=show)
        except VoiceError as error:
            print(one_row(error, strict=True), file=sys.stderr)
            raise SystemExit(1) from None
    show("The voice files are ready: press F2 in the chat to speak." if installed() else
         f"The voice files are ready. Dictation also needs its two packages: {INSTALL}")


def clear_openshell_sandbox(settings: Settings, yes: bool = False, ask=input) -> None:
    if settings.sandbox.provider != "openshell":
        raise UsageError("--clear-sandbox needs SANDBOX_PROVIDER=openshell")
    if not yes and not confirm("Delete every file the agent created in the sandbox (all users and chats)?", ask):
        print("Nothing was cleared.")
        return
    with ExitStack() as stack:
        setup = sandbox_backend(settings, stack, notify=show)
        workdir = setup.workdir
        work, tmp = clear_sandbox(setup.backend.default, workdir)
    show(f"Cleared {work} entries from {workdir} and {tmp} from /tmp. "
          "The sandbox, image and policy are unchanged.")
    print("Conversation history is kept; use a new --thread for a fresh start.")


def tidy_openshell_sandbox(settings: Settings, user: str | None, dry_run: bool = False, say=show,
                           setup=None) -> None:
    """Move the shared-sandbox leftovers of ``/sandbox`` into the user's old-files chat and drop
    ``.venv`` and ``.cache`` (``dry_run`` only prints that plan). ``setup`` is for tests."""
    from deep_agents_demo.features.sandbox.tidy import apply_plan, describe, make_plan
    if settings.sandbox.provider != "openshell":
        raise UsageError("--tidy-sandbox needs SANDBOX_PROVIDER=openshell")
    if settings.sandbox.isolation != "chat":
        raise UsageError("--tidy-sandbox has nothing to tidy with SANDBOX_ISOLATION=none")
    if not user:
        raise UsageError("--tidy-sandbox needs --user: the leftovers go to that user's old-files chat")
    def tell(line):  # sandbox file names
        say(visible(line, strict=True))

    with ExitStack() as stack:
        setup = setup or sandbox_backend(settings, stack, notify=tell)
        run = setup.backend.default.maintenance_execute
        try:
            plan = make_plan(run, setup.workdir, user)
            if dry_run:
                for line in describe(plan, dry_run=True):
                    tell(line)
                tell("Dry run: nothing was changed.")
                return
            problems = apply_plan(run, plan)
        except Exception as error:  # an RpcError, a bad name: a clean message, no traceback
            message = str(error) or type(error).__name__
            raise UsageError(message if isinstance(error, (RuntimeError, ValueError))
                             else f"Tidying the sandbox failed: {message}") from None
    for line in describe(plan, dry_run=False):
        tell(line)
    for problem in problems:
        tell(problem)
    if problems:
        raise UsageError(f"{len(problems)} step(s) failed (see above); run it again to retry")


def chat_exists(settings: Settings, user: str, name: str) -> bool:
    with ExitStack() as stack:
        return history_runtime(settings, user, stack).chats.exists(name)


def list_threads(settings: Settings, user: str, current: str) -> None:
    with ExitStack() as stack:
        show(format_table(history_runtime(settings, user, stack).chats.list(), current))


def list_files(settings: Settings, user: str, thread: str) -> None:
    outputs = OutputStore(settings.paths.data / "outputs")
    try:
        files, folder = outputs.list(user, thread), outputs.folder(user, thread)
    except OSError as error:
        print(files_unreadable(error), file=sys.stderr)
        raise SystemExit(1) from None
    show(format_files(files, folder))


def show_thread(settings: Settings, user: str, name: str) -> None:
    with ExitStack() as stack:
        chats = history_runtime(settings, user, stack).chats
        if not chats.exists(name):
            raise UsageError(f"no chat named {name!r} for user {user!r}")
        show(format_transcript(chats.transcript(name)))


def _folders(settings: Settings, user: str, stack: ExitStack):
    """The chat folders of ``user`` (sandbox and local), or None when they can't be reached."""
    try:
        sandboxed = settings.sandbox.provider == "openshell" and settings.sandbox.isolation == "chat"
        setup = sandbox_backend(settings, stack, notify=show) if sandboxed else None
        return chat_folders(settings, setup, user)
    except Exception as error:  # the chat is handled anyway; the folders are best effort
        show(visible(f"Couldn't reach the chat folders: {error}", strict=True))
        return None


def delete_thread(settings: Settings, user: str, name: str, yes: bool = False, ask=input) -> None:
    with ExitStack() as stack:
        chats = history_runtime(settings, user, stack).chats
        if not chats.exists(name):
            raise UsageError(f"no chat named {name!r} for user {user!r}")
        if yes or confirm(f"Delete chat {name!r} ({chats.info(name).turns} turns)?", ask):
            try:
                chats.delete(name)
            except ValueError as error:
                raise UsageError(str(error)) from error
            print(f"Deleted {name!r}.")
            folders = _folders(settings, user, stack)
            for problem in folders.delete(name) if folders is not None else ():
                show(visible(problem, strict=True))
        else:
            print("Kept.")


def rename_thread(settings: Settings, user: str, old: str, new: str) -> None:
    with ExitStack() as stack:
        chats = history_runtime(settings, user, stack).chats
        folders = _folders(settings, user, stack)
        if folders is not None:
            blocked = folders.blocked(old, new)
            if blocked:
                raise UsageError(blocked)
        try:
            chats.rename(old, new)
        except ValueError as error:
            raise UsageError(str(error)) from None
        print(f"Renamed {old!r} to {new!r}.")
        for problem in folders.rename(old, new) if folders is not None else ():
            show(visible(problem, strict=True))


def _runs_store(settings: Settings, stack: ExitStack) -> RunStore:
    settings.paths.data.mkdir(parents=True, exist_ok=True)
    store = RunStore(settings.paths.data / "runs.sqlite")
    stack.callback(store.close)
    return store


def list_runs(settings: Settings, user: str, limit: int = 20) -> None:
    if limit < 1:
        raise UsageError("--runs needs a number of at least 1")
    start_of_today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    with ExitStack() as stack:
        store = _runs_store(settings, stack)
        runs = store.recent(user, limit)
        totals = store.totals(user, since=start_of_today)
    if sys.stdout.isatty():
        RichTables(make_console()).runs(runs, totals)
    else:
        show(format_runs(runs, totals))


def show_run(settings: Settings, user: str, run_id: str) -> None:
    with ExitStack() as stack:
        run = _runs_store(settings, stack).get(user, run_id)
    if run is None:
        print(f"No run with id {run_id!r} for user {user!r}. List your runs with --runs.", file=sys.stderr)
        raise SystemExit(1)
    if sys.stdout.isatty():
        RichTables(make_console()).run(run)
    else:
        show(format_run(run))


def list_decisions(settings: Settings, user: str, limit: int = 20) -> None:
    if limit < 1:
        raise UsageError("--list-decisions needs a number of at least 1")
    path = settings.paths.data / "decisions.sqlite"
    if path.exists():  # never create the log just to list it
        log = DecisionLog(path, redact=redact)
        try:
            rows = log.recent(user, limit)
        finally:
            log.close()
    else:
        rows = []
    if sys.stdout.isatty():
        RichTables(make_console()).decisions(rows)
    else:
        show(format_decisions(rows))


CHECK_SENTENCE = "I was charged twice for invoice 2291 and need the duplicate refunded today."


def check_decider(settings: Settings, client=None, sleep=None) -> None:
    """Send one yes/no question to the decision model and report; exits 1 on any problem.
    ``client`` and ``sleep`` are for tests (a mock transport and no waiting)."""
    from langchain_core.decisions import Noul

    from deep_agents_demo.providers.decisions import DecisionError

    def fail(message: str):
        show(message, file=sys.stderr)
        raise SystemExit(1)

    problem = decider_problem(settings)
    if problem:
        fail(problem)
    decider = make_decider(settings, warn=lambda message: show(message, file=sys.stderr), client=client,
                           sleep=sleep)
    started = time.monotonic()
    try:
        response = decider.invoke({"state": CHECK_SENTENCE, "questions": {
            "check": Noul(instructions="Does the sender ask for money back?")}})
    except DecisionError as error:
        fail(f"The decision model failed: {error}")
    milliseconds = round((time.monotonic() - started) * 1000)
    answer = response.nouls.get("check")
    if answer is None:
        fail("The decision model failed: its answer had no result for the test question.")
    print(f"Decision model {settings.decider.model} at {settings.decider.base_url}: "
          f"probability {answer.noul:.3f} ({milliseconds} ms)")
