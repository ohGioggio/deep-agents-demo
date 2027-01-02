"""Command-line entry point for the Deep Agents demo.

    uv run deep-agents-demo
    uv run deep-agents-demo --thread another-conversation
    uv run deep-agents-demo --list-threads

Inside a chat, type /help for chat commands (/threads, /new, /switch, ...).

Settings come from .env in the project root (see .env.example); existing shell
variables take precedence. Local agent files live in demo_workspace/, memory and
document vectors in data/, and conversation checkpoints in
demo_checkpoints.sqlite. The same user/thread resumes history; a new thread
keeps the user's memories. The harness owns the model/tool loop; the loop below
only handles chat. Context compression is built in, so a short demo may never
trigger it.
"""
import argparse
import logging
import sys
import traceback
from pathlib import Path

from dotenv import load_dotenv

from deep_agents_demo.config import ENV_FILE, Settings
from deep_agents_demo.features.sandbox.scope import chat_folder
from deep_agents_demo.persistence.chats import valid_name, valid_new_name
from deep_agents_demo.ui.cli.errors import UsageError, bad_new_name
from deep_agents_demo.ui.cli.repl import run_chat
from deep_agents_demo.ui.cli.visible import visible


class _Commands:
    """``ui.cli.commands``, imported at its first use: it loads the agent stack, which ``--help``,
    a usage error and the start of a chat don't need. ``commands`` stays a name in this module,
    read when ``dispatch`` runs, so a test that patches it is the one called."""

    def __getattr__(self, name):
        from deep_agents_demo.ui.cli import commands as loaded
        return getattr(loaded, name)


commands = _Commands()

DEFAULT_USER = "demo-user"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="deep-agents-demo", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--thread", default="city-demo")
    parser.add_argument("--user", default=None, help="Mem0 user namespace; not authentication (default: demo-user)")
    parser.add_argument("--index-docs", metavar="FOLDER",
                        help="Rebuild RAG index from .md/.txt files in FOLDER, then exit")
    parser.add_argument("--rebuild-memory", action="store_true",
                        help="After changing the embedding model: index the saved memories again, then exit")
    parser.add_argument("--setup-voice", action="store_true",
                        help="Download the files dictation (F2) needs, after asking, then exit")
    parser.add_argument("--prompt", help="Run one prompt instead of interactive chat (prints the answer)")
    parser.add_argument("--verbose", action="store_true",
                        help="With --prompt, print every step (tool calls, subagents), not just the answer")
    parser.add_argument("--plain", action="store_true",
                        help="Plain text chat: no colours, boxes or menu (also used when output is redirected)")
    parser.add_argument("--clear-sandbox", action="store_true",
                        help="Delete all files the agent created in the OpenShell sandbox, then exit")
    parser.add_argument("--tidy-sandbox", action="store_true",
                        help="With --user: move the old shared files of the OpenShell sandbox into that user's "
                             "old-files chat and delete the old .venv and .cache, then exit")
    parser.add_argument("--check-decider", action="store_true",
                        help="Send one test question to the decision model (DECIDER_*), print the result, then exit")
    parser.add_argument("--dry-run", action="store_true", help="With --tidy-sandbox: print the plan, change nothing")
    chats = parser.add_argument_group("chat management (for --user; each exits when done)")
    chats.add_argument("--list-threads", action="store_true", help="List chats, most recent first")
    chats.add_argument("--show-thread", metavar="NAME", help="Print a chat's transcript")
    chats.add_argument("--delete-thread", metavar="NAME", help="Delete a chat and its history")
    chats.add_argument("--rename-thread", nargs=2, metavar=("OLD", "NEW"), help="Rename a chat")
    chats.add_argument("--list-files", metavar="THREAD", help="List the files the agent delivered in a chat")
    chats.add_argument("--yes", action="store_true", help="Don't ask before deleting or clearing")
    chats.add_argument("--runs", nargs="?", const=20, type=int, metavar="N",
                       help="List your last N chat turns (default 20), newest first, with today's totals")
    chats.add_argument("--list-decisions", nargs="?", const=20, type=int, metavar="N",
                       help="List the decision model's last N answers (default 20), newest first")
    chats.add_argument("--show-run", metavar="ID", help="Print one run and its parts as a tree")
    args = parser.parse_args(argv)
    args.user_given = args.user is not None
    if args.user is None:
        args.user = DEFAULT_USER
    return parser, args


# The value flags an empty value is refused for: (attribute, flag).
VALUE_FLAGS = (("list_files", "--list-files"), ("show_thread", "--show-thread"),
               ("delete_thread", "--delete-thread"), ("rename_thread", "--rename-thread"),
               ("show_run", "--show-run"), ("index_docs", "--index-docs"), ("user", "--user"),
               ("thread", "--thread"), ("prompt", "--prompt"))


def check_values(args) -> None:
    """A value flag given with an empty (or blank) value is a usage error, not a silent no-op."""
    for attribute, flag in VALUE_FLAGS:
        value = getattr(args, attribute)
        if value is None:
            continue
        values = value if isinstance(value, list) else [value]
        if any(not str(item).strip() for item in values):
            raise UsageError(f"{flag} needs a value")


# The flags that each run one thing and exit: at most one per run.
ACTION_FLAGS = (("clear_sandbox", "--clear-sandbox"), ("tidy_sandbox", "--tidy-sandbox"),
                ("check_decider", "--check-decider"), ("rebuild_memory", "--rebuild-memory"), ("setup_voice", "--setup-voice"),
                ("list_threads", "--list-threads"),
                ("list_files", "--list-files"), ("show_thread", "--show-thread"),
                ("delete_thread", "--delete-thread"), ("rename_thread", "--rename-thread"),
                ("runs", "--runs"), ("list_decisions", "--list-decisions"), ("show_run", "--show-run"),
                ("index_docs", "--index-docs"), ("prompt", "--prompt"))


def check_one_action(args) -> None:
    """Two actions together are a usage error: one of them would silently not happen."""
    # ``is``, not ``==``: --runs 0 is given.
    given = [flag for attribute, flag in ACTION_FLAGS
             if getattr(args, attribute) is not None and getattr(args, attribute) is not False]
    if len(given) > 1:
        raise UsageError(f"{given[0]} and {given[1]} can't be used together: run one at a time")


def dispatch(settings: Settings, args) -> None:
    """Run the one action the arguments ask for."""
    check_values(args)
    check_one_action(args)
    try:
        chat_folder("/sandbox", args.user, "chat")
    except ValueError:
        raise UsageError(f"--user {args.user!r} cannot name a folder: use a plain name") from None
    if args.dry_run and not args.tidy_sandbox:
        raise UsageError("--dry-run only works with --tidy-sandbox")
    if args.clear_sandbox:
        commands.clear_openshell_sandbox(settings, yes=args.yes)
    elif args.tidy_sandbox:
        commands.tidy_openshell_sandbox(settings, args.user if args.user_given else None, args.dry_run)
    elif args.check_decider:
        commands.check_decider(settings)
    elif args.rebuild_memory:
        commands.rebuild_memory(settings, yes=args.yes)
    elif args.setup_voice:
        commands.setup_voice(settings, yes=args.yes)
    elif args.list_threads:
        commands.list_threads(settings, args.user, args.thread)
    elif args.list_files is not None:
        commands.list_files(settings, args.user, args.list_files)
    elif args.show_thread is not None:
        commands.show_thread(settings, args.user, args.show_thread)
    elif args.delete_thread is not None:
        commands.delete_thread(settings, args.user, args.delete_thread, yes=args.yes)
    elif args.rename_thread is not None:
        commands.rename_thread(settings, args.user, *args.rename_thread)
    elif args.runs is not None:
        commands.list_runs(settings, args.user, args.runs)
    elif args.list_decisions is not None:
        commands.list_decisions(settings, args.user, args.list_decisions)
    elif args.show_run is not None:
        commands.show_run(settings, args.user, args.show_run)
    elif args.index_docs is not None:
        commands.index_docs(settings, Path(args.index_docs))
    else:
        if not valid_name(args.thread):
            raise UsageError(
                f"--thread {args.thread!r} is not a valid chat name: use letters, digits, '.', '_' or '-'")
        problem = settings.chat.problem()
        if problem:
            raise UsageError(problem)
        # Asked of the history only for such a name: a chat that already has it still opens.
        if not valid_new_name(args.thread) and not commands.chat_exists(settings, args.user, args.thread):
            raise UsageError(bad_new_name(args.thread))
        run_chat(settings, args.user, args.thread, args.prompt, verbose=args.verbose,
                 plain=args.plain)


def _show_traceback(kind, error, trace) -> None:
    """``sys.excepthook``: an error's message can quote what a model, tool or file said."""
    sys.stderr.write(visible("".join(traceback.format_exception(kind, error, trace))))


class _VisibleLines(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return visible(super().format(record))


def main(argv=None) -> None:
    # Chats can contain any character; on a legacy console or a redirected pipe
    # (Windows cp1252), print a replacement instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    sys.excepthook = _show_traceback
    if logging.lastResort is not None:  # what a library logs when nothing is configured
        logging.lastResort.setFormatter(_VisibleLines())
    parser, args = parse_args(argv)
    # Explicit path: works even when launched from another directory.
    # Existing shell environment variables take precedence over .env.
    load_dotenv(ENV_FILE, override=False)
    try:
        settings = Settings.from_env()  # invalid settings are reported up front
    except ValueError as error:
        parser.error(visible(error, strict=True))
    try:
        dispatch(settings, args)
    except UsageError as error:
        parser.error(visible(error, strict=True))


if __name__ == "__main__":
    main()
