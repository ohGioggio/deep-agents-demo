"""The interactive chat: the input loop, slash commands and streamed output.

This module is light: it imports only the standard library and the app's light modules, so the
chat's input box can be shown before the agent stack (deepagents, LangChain, OpenAI, Qdrant) is
loaded. The heavy parts are imported where they are used, and the interactive chat loads them on a
background thread while the user types (ui/cli/loading.py). ``build_runtime``, ``Resources``,
``stream_turn``, ``runners_for`` and ``prepare_workspace`` stay names of this module, read when
they are called, so a test that patches them here is the one that runs.
"""
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from deep_agents_demo.config import Settings
from deep_agents_demo.core.approvals import Approvals
from deep_agents_demo.core.runs import RunRecorder
from deep_agents_demo.features.images.uploads import (
    IMAGE_EXTENSIONS,
    ImageError,
    file_paths,
    image_paths,
    message_content,
)
from deep_agents_demo.persistence.chats import Chats, new_name, thread_id, valid_name, valid_new_name
from deep_agents_demo.persistence.files import user_folder
from deep_agents_demo.startup.workspace import prepare_workspace
from deep_agents_demo.ui.cli.errors import bad_new_name, files_unreadable, opening_features
from deep_agents_demo.ui.cli.interrupts import ctrl_c_controls
from deep_agents_demo.ui.cli.loading import Cancelled, Loader, Notices, presses_recorded, start_problem
from deep_agents_demo.ui.cli.prompts import CliInteraction
from deep_agents_demo.ui.cli.render import (
    CliRenderer,
    format_files,
    format_table,
    format_transcript,
    one_line,
)
from deep_agents_demo.ui.cli.visible import masked, shown_name, visible

GREETING = ("Ask anything. Ideas: a question about your indexed documents, "
            "'Remember that I prefer short answers', or the example skill: "
            "'Plan a city scene under 100000 triangles'.\n"
            "Type /help for chat commands, exit to quit.")


QUIT = {"exit", "quit", "/exit", "/quit"}


def build_runtime(*args, **kwargs):
    """``startup.runtime.build_runtime``, imported when called (it loads deepagents)."""
    from deep_agents_demo.startup.runtime import build_runtime as build
    return build(*args, **kwargs)


class Resources:
    """``startup.resources.Resources.open``, imported when called (it loads LangGraph and Qdrant)."""

    @staticmethod
    def open(*args, **kwargs):
        from deep_agents_demo.startup.resources import Resources as opened
        return opened.open(*args, **kwargs)


def confirm(question: str, ask=input) -> bool:
    try:
        return ask(f"{visible(question)} [y/N] ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


def stream_turn(agent, prompt, config, reload_skills=True, approver=None, runners=None,
                label=None, quiet=False, show=None, sink=None, should_stop=None) -> None:
    """One turn printed by the CLI renderer, with ``approver`` deciding paused calls
    (without one, paused calls are rejected: nobody can approve them). ``should_stop`` ends
    it early (a reply the user stopped, ui/cli/reply.py)."""
    from deep_agents_demo.core.turns import run_turn
    approver = approver or Approvals()
    run_turn(agent, prompt, config, sink or CliRenderer(), approver.decide, runners, reload_skills, label,
             quiet, show, should_stop)


class _NewestWorkers:
    """The worker factory for plans and rooms, from the newest agents: an agent change
    approved earlier in this message is rebuilt in first, so a room can use an agent the
    user just made (the main agent's own ``task`` still gets it from the next message)."""

    def __init__(self, runtime):
        self.runtime = runtime

    def _current(self):
        from deep_agents_demo.startup.runtime import newest_worker_factory
        return newest_worker_factory(self.runtime)

    @property
    def names(self):
        return getattr(self._current(), "names", None)

    @property
    def read_only(self):
        return getattr(self._current(), "read_only", frozenset())

    def __call__(self, name, extra=()):
        return self._current()(name, extra)


def runners_for(runtime, settings, thread: str, approver, interactive: bool, quiet: bool = False,
                interaction=None, sink=None, notify=None) -> dict:
    """What answers non-approval pauses in a turn: the plan runner (run_plan), the room runner
    (start_room) and the swarm runner (run_swarm), all on this thread so approvals and Ctrl+C work."""

    from deep_agents_demo.features.orchestration.plans import PlanRunner
    from deep_agents_demo.features.orchestration.rooms import RoomRunner
    from deep_agents_demo.features.orchestration.swarms import SwarmRunner
    from deep_agents_demo.models.agents import READ_ONLY
    if runtime.make_worker is None:
        return {}
    interaction, sink = interaction or CliInteraction(), sink or CliRenderer()
    workers = _NewestWorkers(runtime)
    plans = PlanRunner(workers, approver, interaction, sink, thread=thread,
                       max_attempts=settings.plan_max_attempts,
                       budget=settings.orchestration_max_calls, interactive=interactive)
    plans.quiet = quiet

    def describe(name):
        agent = runtime.agents.get(name) if runtime.agents is not None else None
        return agent.description if agent else ""
    folder = user_folder(runtime.chats.user)
    rooms = RoomRunner(workers, approver, interaction, sink, thread=thread,
                       max_turns=settings.room_max_turns, budget=settings.orchestration_max_calls,
                       interactive=interactive, transcripts=settings.paths.workspace / "rooms" / folder,
                       describe=describe, recent_turns=settings.room_recent_turns,
                       opening_round=settings.room_opening_round, format=settings.room_format,
                       max_parallel=settings.swarm_max_parallel)
    rooms.quiet = quiet
    # A swarm's workers may read what the read-only tools and the enabled lookups read.
    swarms = SwarmRunner(workers, approver, interaction, sink, thread=thread,
                         budget=settings.orchestration_max_calls, interactive=interactive,
                         max_tasks=settings.swarm_max_tasks, max_parallel=settings.swarm_max_parallel,
                         reports=settings.paths.workspace / "swarms" / folder,
                         allowed_tools=frozenset(READ_ONLY) | getattr(runtime, "lookup_tools", frozenset()))
    swarms.quiet = quiet

    def with_ctrl_c(runner):
        return ctrl_c_runner(runner, interactive, notify)
    return {"run_plan": with_ctrl_c(plans), "start_room": with_ctrl_c(rooms),
            "run_swarm": with_ctrl_c(swarms)}


def ctrl_c_runner(runner, interactive: bool, notify=None):
    """Ctrl+C pauses the runner (twice: stops it) while it runs."""
    def run(request):
        with ctrl_c_controls(runner, interactive, getattr(runner, "notice_label", runner.label), notify=notify):
            return runner.run(request)
    return run


def pipeline_executor(runtime, recorder, sink, interactive: bool, notify=None):
    """What /pipeline run and resume call: ``execute(chat, text, name, request) -> RunResult``. Like /room,
    it is one recorded turn with a ``pipeline`` part, and Ctrl+C pauses or stops the runner."""
    def execute(chat, text, name, request):
        with recorder.turn(chat, text):
            runner = ctrl_c_runner(runtime.pipeline_runner(sink), interactive, notify)
            with recorder.scope("pipeline", name) as part:
                result = runner(request)
                if result.status in ("refused", "failed"):
                    part.status = result.status
                return result
    return execute


def pipeline_design_recorder(recorder):
    """What /pipeline create and edit with ``--`` call: ``record(chat, text, name, work)`` runs ``work()`` (the
    designer) as one recorded turn with a ``pipeline`` part, so /runs shows its steps and tokens. Ctrl+C
    reaches ``work`` as a KeyboardInterrupt; the turn is saved as interrupted."""
    def record(chat, text, name, work):
        with recorder.turn(chat, text):
            with recorder.scope("pipeline", name):
                return work()
    return record


def command(*names, usage, summary):
    """Register a ChatSession method as a slash command: /name, any aliases, and its help line."""
    def register(method):
        method.command = (names, usage, summary)
        return method
    return register


class ChatSession:
    """Tracks the current chat and handles slash commands typed in the chat loop.

    Each command is one method decorated with ``@command``; the lookup table and
    the /help text are built from those decorators, so adding a command is
    adding a method.
    """

    def __init__(self, chats: Chats, current: str, ask=None, say=None, uploads=None, agents=None,
                 room=None, outputs=None, tables=None, scope=None, folders=None, attachments=None,
                 fail=None, note=None):
        self.chats, self.current = chats, current
        self.scope = scope  # the ChatScope the agent's backend reads: kept in step with ``current``
        self.folders = folders  # the ChatFolders: moves or removes a chat's folders
        # input/print are looked up at each call, not bound once (tests patch them).
        self.ask = ask or (lambda prompt: input(prompt))
        out = say or (lambda *args, **kwargs: print(*args, **kwargs))
        # Everything a command says, /pipeline included: chat names, files, model and error text.
        self.say = lambda *args, **kwargs: out(*map(visible, args), **kwargs)
        # Under --prompt stdout is the command's output only: errors (``fail``) and notices such
        # as "Attached …" (``note``) are then given their own way out. In the chat both are ``say``.
        self._fail, self._note = fail, note
        self.failed = False  # a command was refused or failed
        self.uploads, self.agents = uploads, agents
        self.attachments = attachments  # the Attachments service: stores files in the chat
        self.outputs = outputs  # the OutputStore, for /files
        self.tables = tables  # RichTables: /threads, /files, /agents as tables when given
        self.pipeline = None  # (arg) -> runs a /pipeline command (set in run_chat)
        self.room = room  # (participants, question, format) -> runs a room and tells the agent
        self.pending = []  # (image or None, file record or None) attached with /attach or /image, sent with the next message
        self.reload_skills = True  # reload once per chat, on its first turn this session
        self.stored = True  # whether the last /attach also stored the file in the chat

    def fail(self, message) -> None:
        """Something asked for was refused or could not be done."""
        self.failed = True
        (self._fail or self.say)(visible(message))

    def note(self, message) -> None:
        """A line about what happened that is not part of a command's output."""
        (self._note or self.say)(visible(message))

    @property
    def config(self):
        return {"configurable": {"thread_id": thread_id(self.chats.user, self.current)},
                "recursion_limit": 80}

    def _enter(self, name, note):
        self.current, self.reload_skills = name, True
        if self.scope is not None:
            self.scope.chat = name
        if self.pending:  # what was attached belongs to the chat it was attached in
            self.say(f"Dropped {len(self.pending)} attachment(s) not yet sent: they belonged to the previous chat.")
            self.pending = []
        self.say(note)

    def _folders_moved(self, old, new):
        """The chat's folders follow a rename; a problem is said, never raised."""
        if self.scope is not None:
            self.scope.chat = new
        if self.folders is not None:
            for problem in self.folders.rename(old, new):
                self.note(visible(problem, strict=True))

    def handle(self, line: str) -> bool:
        """Run a slash command. Returns False if ``line`` is not a command."""
        if not line.startswith("/"):
            return False
        name, _, arg = line[1:].partition(" ")
        method = COMMANDS.get(name.lower())
        if method is None:
            self.fail(f"Unknown command /{name.lower()}. Type /help.")
        else:
            method(self, arg.strip())
        return True

    def attach(self, path) -> bool:
        """Attach one file for the next message; say why if it can't be. An image goes to the
        model inline (when images are on) and is also stored as a file (when files are on)."""
        from deep_agents_demo.features.attachments.service import AttachError
        image = Path(str(path)).suffix.lower().lstrip(".") in IMAGE_EXTENSIONS and self.uploads is not None
        if not image and self.attachments is None:
            self.fail("Images can't be attached here.")
            return False
        attachment = None
        if image:
            try:
                attachment = self.uploads.attach(path)
            except ImageError as error:
                self.fail(visible(f"Not attached: {error}.", strict=True))
                return False
        if self.attachments is None:  # images only
            self.pending.append((attachment, None))
            self.note(f"Attached {shown_name(attachment.describe())}.")
            return True
        try:
            record = self.attachments.attach(path, on_convert=lambda name: self.note(
                f"Converting {_attached_name(name)} to readable text (the first time in a chat downloads MarkItDown)…"))
        except (AttachError, KeyboardInterrupt, Exception) as error:
            reason = "stopped by Ctrl+C" if isinstance(error, KeyboardInterrupt) else (
                str(error) or type(error).__name__)
            if attachment is None:
                self.fail(visible(f"Not attached: {reason}.", strict=True))
                return False
            self.pending.append((attachment, None))  # the image still goes inline
            self.stored = False
            self.note(visible(f"Not stored as a file: {reason}.", strict=True))
            return True
        self.pending.append((attachment, record))
        self.stored = True
        self.note(self._confirmation(record, Path(str(path)).resolve()))
        return True

    @staticmethod
    def _confirmation(record, where) -> str:
        from deep_agents_demo.core.turns import format_size
        markdown = record.get("markdown")
        if markdown is None:
            conversion = ""
        elif markdown["status"] == "ok":
            conversion = "; readable text ready"
        else:
            conversion = f"; no readable text: {(markdown.get('warnings') or ['conversion failed'])[0]}"
        return (f"Attached {_attached_name(record['name'])} ({record['kind'].upper()}, "
                f"{format_size(record['bytes'])}) from {shown_name(where)}{conversion}.")

    def content(self, line: str):
        """The message to send: the text, plus files attached with /attach or /image or named in it."""
        for path in (file_paths(line) if self.attachments is not None else image_paths(line)):
            self.attach(path)
        pending, self.pending = self.pending, []
        # Notes are made now, from the records and the chat's folder as it is now (a /rename may have moved it).
        return message_content(line, [a for a, _ in pending if a is not None],
                               [self.attachments.note(record) for _, record in pending if record])

    @command("image", usage="/image PATH", summary="attach a PNG or JPG to your next message")
    def image(self, arg):
        path = arg.strip().strip('"').strip("'")
        if not path:
            self.fail("Usage: /image PATH (or just write the image's path in your message)")
        elif self.attach(path):
            self.note("It will be sent with your next message.")

    @command("attach", usage="/attach PATH", summary="attach a file (PDF, Office, CSV, text, image) to your next message")
    def attach_command(self, arg):
        path = arg.strip().strip('"').strip("'")
        if self.attachments is None:
            self.fail("Files can't be attached here.")
        elif not path:
            self.fail("Usage: /attach PATH (or just write the file's path in your message)")
        elif self.attach(path):
            self.note("It will be sent with your next message." if self.stored
                     else "The image will be sent with your next message.")

    @command("attachments", usage="/attachments", summary="list the files attached in this chat")
    def attachments_command(self, arg):
        if self.attachments is None:
            self.fail("Files can't be attached here.")
            return
        records = self.attachments.list()
        if not records:
            self.say("No files attached in this chat.")
            return
        from deep_agents_demo.core.turns import format_size
        rows = [(r["id"], _attached_name(r["name"]), r["kind"], format_size(r["bytes"]),
                 (r.get("markdown") or {}).get("status", "-")) for r in records]
        rows.insert(0, ("id", "name", "kind", "size", "text"))
        widths = [max(len(row[i]) for row in rows) for i in range(4)]
        self.say("\n".join("  ".join(f"{cell:<{widths[i]}}" for i, cell in enumerate(row[:4])) + "  " + row[4]
                           for row in rows))

    @command("agents", usage="/agents", summary="list the subagents the agent can hand work to")
    def list_agents(self, arg):
        if self.agents is None:
            self.fail("No agents here.")
            return
        rows = self.agents.overview()
        footer = ("general-purpose (and researcher, when documents or the catalog are on) are "
                  "built in unless an agent replaces them.")
        if self.tables is not None:
            self.tables.agents(rows)
            self.say(footer)
            return
        width = max(len(r["name"]) for r in rows)
        lines = [f"  {'NAME':<{width}}  TOOLS / MODEL / SOURCE"]
        for r in rows:
            note = f" (overrides {shown_name(r['overrides'])})" if r["overrides"] else ""
            lines.append(f"  {r['name']:<{width}}  tools: {r['tools']}; model: {r['model']}; "
                         f"source: {shown_name(r['source'])}{note}")
        lines.append("  " + footer)
        self.say("Subagents:\n" + "\n".join(lines))

    @command("room", usage="/room AGENT AGENT [...] [--format moderated|roundrobin|debate|redteam] -- QUESTION",
             summary="let agents discuss a question (moderated, or a fixed format)")
    def room_command(self, arg):
        from deep_agents_demo.features.orchestration.rooms import parse_room_command
        parsed = parse_room_command(arg)
        if isinstance(parsed, str):
            self.fail(parsed)
            return
        names, question, room_format = parsed
        # The demo's own general-purpose (and researcher, when it exists) aren't in the
        # registry; the room runner checks every name before any model call.
        built_in = ("general-purpose", "researcher")
        unknown = [n for n in names if n not in built_in
                   and (self.agents is None or self.agents.get(n) is None)]
        if unknown:
            self.fail(f"There's no agent named {unknown[0]!r}. See /agents.")
        elif self.room is None:
            self.fail("Rooms can't run here.")
        else:
            self.room(names, question, room_format)

    @command("pipeline", usage="/pipeline list|show|create|edit|check|delete|run|runs|trace|resume|stop ...",
             summary="your pipelines: write (create NAME -- DESCRIPTION), manage, run and inspect them")
    def pipeline_command(self, arg):
        if self.pipeline is None:
            self.fail("Pipelines can't run here.")
        else:
            self.pipeline(arg)

    @command("help", usage="/help", summary="show this help")
    def help(self, arg):
        self.say(HELP)

    @command("files", usage="/files [diff NAME [V1 V2]]",
             summary="list the files the agent delivered in this chat; diff compares two versions")
    def files(self, arg):
        if self.outputs is None:
            self.fail("Files aren't available here.")
            return
        user = self.chats.user
        words = arg.split()
        if words[:1] == ["diff"]:
            rest = words[1:]
            numbers = [w[1:] if w[:1] in ("v", "V") else w for w in rest[-2:]]
            pair = len(rest) >= 3 and all(n.isdigit() for n in numbers)
            name = " ".join(rest[:-2] if pair else rest)
            stray = not pair and len(rest) > 1 and rest[-1].lstrip("vV").isdigit()
            if not name or stray:
                self.fail("Usage: /files diff NAME [V1 V2] (names and versions: /files)")
                return
            v1, v2 = (int(n) for n in numbers) if pair else (None, None)
            try:
                text = self.outputs.diff(user, self.current, name, v1, v2)
            except ValueError as error:
                self.fail(visible(str(error), strict=True))
                return
            except OSError as error:
                self.fail(files_unreadable(error))
                return
            # The header lines carry the file's name; the rest is the file's own text.
            head, hunk, body = text.partition("\n@@")  # a body line may start "--- " too
            head = "\n".join(visible(line, strict=True) if line.startswith(("--- ", "+++ ")) else line
                             for line in head.split("\n"))
            text = head + hunk + body
            if self.tables is not None:
                self.tables.diff(text)
            else:
                self.say(text)
            return
        try:
            files, folder = self.outputs.list(user, self.current), self.outputs.folder(user, self.current)
        except OSError as error:
            self.fail(files_unreadable(error))
            return
        if self.tables is not None:
            self.tables.files(files, folder)
        else:
            self.say(format_files(files, folder))

    @command("threads", "chats", "list", usage="/threads", summary="list your chats (* marks the current one)")
    def threads(self, arg):
        chats = self.chats.list()
        new = not self.chats.exists(self.current)
        if self.tables is not None:
            self.tables.threads(chats, self.current)
            if new:
                self.say(f"*  {self.current} (new: saved after your first message)")
            return
        table = format_table(chats, self.current)
        if new:
            table += f"\n*  {self.current} (new: saved after your first message)"
        self.say(table)

    @command("new", usage="/new [name]", summary="start a new chat (a dated name if you give none)")
    def new(self, arg):
        name = arg or new_name()
        if not valid_name(name):
            self.fail(f"Invalid name {name!r}: use letters, digits, '.', '_' or '-'.")
        elif self.chats.exists(name):
            self.fail(f"A chat named {name!r} already exists; use /switch {name}.")
        elif not valid_new_name(name):
            self.fail(bad_new_name(name))
        elif (left := self.folders.leftover(name) if self.folders is not None else None) and left[0]:
            self.fail(f"{left[1]}. Pick a different name, or /switch {name} if that chat exists.")
        else:
            if left:  # could not be checked: go on, but say so
                self.note(f"Couldn't check the sandbox for a leftover folder named {name}; "
                         "if it exists, this chat will use it.")
            self._enter(name, f"New chat {name!r}. It is saved once you send a message.")

    @command("switch", usage="/switch NAME", summary="continue another chat")
    def switch(self, arg):
        if not arg:
            self.fail("Usage: /switch NAME (see /threads)")
        elif not self.chats.exists(arg):
            self.fail(f"No chat named {arg!r}. See /threads, or start one with /new {arg}.")
        else:
            self._enter(arg, f"Switched to {arg!r} ({self.chats.info(arg).turns} turns).")

    @command("history", usage="/history", summary="show this chat's messages")
    def history(self, arg):
        if self.chats.exists(self.current):
            self.say(format_transcript(self.chats.transcript(self.current)))
        else:
            self.say("(empty chat)")

    @command("rename", usage="/rename NAME", summary="rename this chat")
    def rename(self, arg):
        old = self.current
        blocked = self.folders.blocked(old, arg) if self.folders is not None else None
        if blocked:  # the chat must not adopt a leftover folder's files
            self.fail(visible(blocked, strict=True))
            return
        try:
            self.chats.rename(old, arg)
        except ValueError as error:
            self.fail(str(error))
            if self.chats.has_checkpoint(arg) and not self.chats.has_checkpoint(old):  # left under the new name
                self.current = arg
                self._folders_moved(old, arg)
        else:
            self.current = arg
            self.say(f"Renamed to {arg!r}.")
            self._folders_moved(old, arg)

    @command("delete", usage="/delete NAME", summary="delete a chat and its history")
    def delete(self, arg):
        if not arg or not self.chats.exists(arg):
            self.fail(f"No chat named {arg!r}. See /threads.")
        elif confirm(f"Delete chat {arg!r} ({self.chats.info(arg).turns} turns)?", self.ask):
            try:
                self.chats.delete(arg)
            except ValueError as error:
                self.fail(str(error))
                return
            current = arg == self.current
            self.say(f"Deleted {arg!r}." + (" You are still in it, now empty." if current else ""))
            if self.folders is not None:
                for problem in self.folders.delete(arg):
                    self.note(visible(problem, strict=True))
            if current:
                self.reload_skills = True
                if self.pending:  # attached in the chat that is gone, its stored files with it
                    self.note(f"Dropped {len(self.pending)} attachment(s) not yet sent: their chat was deleted.")
                    self.pending = []
        else:
            self.fail("Kept.")


# Built from the @command decorators: name or alias -> method, and the /help text.
_REGISTERED = [m for m in vars(ChatSession).values() if hasattr(m, "command")]
COMMANDS = {name: m for m in _REGISTERED for name in m.command[0]}
HELP = "Chat commands:\n" + "\n".join(
    f"  {usage:<15} {summary}" for _names, usage, summary in
    sorted((m.command for m in _REGISTERED), key=lambda c: c[1] == "/help")
) + f"\n  {'exit':<15} quit"


def _attached_name(name: str) -> str:
    """An attachment's name on screen: controls and brackets as "_" (as the note the model
    gets), a character nobody sees as its escape; at most 80 characters of the name."""
    cleaned = "".join("_" if masked(c) != c or c in "[]" else c for c in name)
    return shown_name(cleaned[:80]) + ("…" if len(cleaned) > 80 else "")


def _warn(message: str) -> None:
    """Warnings (embedding retries) go to stderr, also in one-shot runs."""
    print(visible(message, strict=True), file=sys.stderr)


def _rich_parts(verbose: bool):
    """The Rich renderer, interaction and tables for one chat (imported here: plain runs
    never load Rich)."""
    from deep_agents_demo.ui.cli.richui.interaction import RichInteraction
    from deep_agents_demo.ui.cli.richui.renderer import RichRenderer
    from deep_agents_demo.ui.cli.richui.tables import RichTables
    from deep_agents_demo.ui.cli.richui.theme import make_console
    console = make_console()
    renderer = RichRenderer(console, verbose)
    return renderer, RichInteraction(console, renderer), RichTables(console)


def _load(settings: Settings, user: str, thread: str, notices: Notices, stack: ExitStack, cancelled):
    """The loader thread's work: the heavy imports, the resources (entered into ``stack``, which the
    loader owns until the hand-over) and the agent. Nothing here draws or reads the terminal: its
    output goes to ``notices``."""
    # Warm what the first reply and /pipeline import. Not mem0: make_memory switches its
    # telemetry off before importing it.
    import deep_agents_demo.ui.cli.pipeline_command  # noqa: F401
    import deep_agents_demo.ui.cli.reply  # noqa: F401
    resources = stack.enter_context(Resources.open(settings, notify=notices.say, warn=notices.warn))
    if cancelled():
        raise Cancelled
    return resources, build_runtime(resources, user, notify=notices.say, chat=thread)


def run_chat(settings: Settings, user: str, thread: str, prompt: str | None = None,
             verbose: bool = False, plain: bool = False) -> None:
    """Interactive chat, or a single ``prompt`` that prints only the answer (every step
    with ``verbose``). In a terminal the chat uses the Rich UI unless ``plain``.

    The interactive chat shows its input box at once and loads the agent on a background thread
    (ui/cli/loading.py); the first line waits for it ("Loading… N s"). A one-shot ``prompt``
    loads everything first, as before."""
    from deep_agents_demo.ui.cli.richui.mode import use_rich
    quiet = prompt is not None and not verbose
    rich = use_rich(prompt is None, plain, sys.stdin.isatty(), sys.stdout.isatty())
    # Startup chatter only helps in an interactive chat; --prompt prints just the answer.
    say = (lambda *args: print(*map(visible, args))) if prompt is None else (lambda *_args, **_kwargs: None)
    prepare_workspace(settings)
    say(GREETING)
    with ExitStack() as owned:  # the resources, once loaded here or handed over by the loader
        loader = notices = chat = renderer = None
        failed = False  # a one-shot command that was refused or failed
        try:
            if prompt is None:
                notices = Notices()
                loader = Loader(lambda stack, cancelled: _load(settings, user, thread, notices, stack, cancelled))
                loader.start()
            else:
                with opening_features():
                    opened = Resources.open(settings, notify=say, warn=_warn)
                resources = owned.enter_context(opened)
                loaded = (resources, build_runtime(resources, user, notify=say, chat=thread))
            tables = box = None
            interaction, notify = CliInteraction(), None
            if rich:
                renderer, interaction, tables = _rich_parts(verbose)
                notify = renderer.notify
            view = renderer if renderer is not None else CliRenderer()
            if rich:
                from deep_agents_demo.ui.cli.richui.input_box import InputBox
                history = settings.paths.data / "history" / f"{user_folder(user)}.txt"
                # Until the agent is loaded, completion lists no chats and no agents.
                box = InputBox(
                    COMMANDS, lambda: chat.runtime.chats.list() if chat is not None else [],
                    lambda: [(a["name"], a["description"]) for a in chat.session.agents.overview()]
                    if chat is not None and chat.session.agents is not None else [],
                    history, thread, console=renderer.console)

            def begin(resources, runtime):
                """The chat's session, built here on the main thread once the agent is loaded."""
                from deep_agents_demo.providers.chat import usage_counter
                from deep_agents_demo.ui.cli.pipeline_command import PipelineCommands, parse_pipeline_command
                from deep_agents_demo.ui.cli.reply import Replies, ReplyStopped
                # The sink every turn, plan, room and swarm emits to: it saves each turn as a run.
                recorder = RunRecorder(view, resources.runs, usage_counter(), user=user,
                                       model=settings.chat.model, say=notify or _warn)
                sink = recorder
                # Interactive replies run on a worker thread so Ctrl+C stops them (ui/cli/reply.py);
                # a one-shot --prompt keeps the direct call, and Ctrl+C exits.
                replies = Replies(say, view=view) if prompt is None else None

                def reply(text, active):
                    """One chat reply (a message, or a /room's follow-up). Skills reload every turn
                    (local files, cheap), so an approved change is visible from the next message.
                    Interactive: on a worker thread, and Ctrl+C stops it (ReplyStopped)."""
                    if replies is None:
                        stream_turn(runtime.agent, text, session.config, reload_skills=True, approver=approver,
                                    runners=active, quiet=quiet, sink=sink)
                        return
                    replies.run_reply(
                        lambda config, **parts: stream_turn(runtime.agent, text, config, reload_skills=True,
                                                            quiet=quiet, **parts),
                        session.config, approver=approver, runners=active, sink=sink)
                session = ChatSession(runtime.chats, thread, uploads=runtime.uploads, agents=runtime.agents,
                                      outputs=runtime.outputs, tables=tables, scope=runtime.scope,
                                      folders=runtime.folders, attachments=runtime.attachments,
                                      fail=None if prompt is None else _warn,
                                      note=None if prompt is None else _warn)

                def runners():
                    return runners_for(runtime, settings, thread_id(runtime.chats.user, session.current),
                                       approver, interactive=prompt is None, quiet=quiet,
                                       interaction=interaction, sink=sink, notify=notify)

                def run_room(names, question, room_format=None):
                    """/room: run it, then tell the agent the outcome as an ordinary turn. The
                    room and its follow-up are one recorded run."""
                    from deep_agents_demo.features.orchestration.rooms import room_followup
                    with recorder.turn(session.current, f"/room {question}"):
                        active = runners()
                        request = {"type": "start_room", "question": question, "participants": names}
                        if room_format:  # else the room's default (ROOM_FORMAT)
                            request["format"] = room_format
                        with recorder.scope("room", question) as room:  # no tool call starts a /room
                            outcome = active["start_room"](request)
                            if "summary" not in outcome:  # refused before it started
                                room.status = "refused"
                        if "summary" not in outcome:  # e.g. an unknown agent
                            session.fail(f"Room not started: {outcome.get('error')}")
                            return
                        reply(room_followup(question, names, outcome), active)
                session.room = run_room
                pipeline_commands = PipelineCommands(
                    runtime, session, interaction,
                    execute=pipeline_executor(runtime, recorder, sink, prompt is None, notify),
                    record_design=pipeline_design_recorder(recorder), sink=sink)

                def run_pipeline(arg):
                    parsed = parse_pipeline_command(arg)
                    if isinstance(parsed, str):
                        session.fail(parsed)
                    else:
                        pipeline_commands.handle(parsed)
                session.pipeline = run_pipeline
                approver = Approvals(runtime.preview, interaction, interactive=prompt is None)
                return SimpleNamespace(runtime=runtime, session=session, recorder=recorder, replies=replies,
                                       reply=reply, runners=runners, stopped=ReplyStopped)

            def give_up(line):
                """The load failed: say so in plain lines, then raise its own exception (its
                traceback is kept)."""
                nonlocal renderer
                if renderer is not None:
                    renderer.close()
                    renderer = None
                print(visible(f"Couldn't start: {start_problem(loader.error)}"))
                if line and line.lower() not in QUIT:
                    print(visible(f"What you typed was not sent: {line}"))
                raise loader.error

            if loader is None:
                chat = begin(*loaded)
            while True:
                current = chat.session.current if chat is not None else thread
                try:
                    if prompt is not None:
                        line = prompt
                    elif box is not None:
                        line = box.read(current).strip()
                    else:
                        line = input(f"\n[{current}] You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if chat is None:  # the first line: wait for the agent before acting on it
                    if line.lower() in QUIT:
                        if loader.ready.is_set() and loader.error is not None:
                            give_up(line)
                        break  # the loader is cancelled and joined below
                    with presses_recorded() as pressed:  # a press while waiting quits
                        if loader.wait(pressed) and loader.error is None:
                            handed = loader.take()
                            owned.enter_context(handed[0])
                    if pressed.is_set():
                        break
                    notices.release()  # what the load said, now that the prompt is gone
                    if loader.error is not None:
                        give_up(line)
                    chat = begin(*handed[1])
                if line.lower() in QUIT:
                    break
                if chat.replies is not None:
                    # A stopped reply still finishing writes its chat: nothing else may touch a
                    # chat meanwhile (a message, /switch, /rename, /delete, /room, /pipeline).
                    try:
                        chat.replies.finish()
                    except KeyboardInterrupt:
                        break
                command = None  # the slash command being run, for its error line
                try:
                    handled = not line
                    if line.startswith("/"):
                        command = line.split(None, 1)[0]
                        try:
                            handled = chat.session.handle(line)
                        except chat.stopped:
                            raise
                        except KeyboardInterrupt:  # stops this command only
                            if prompt is not None:
                                raise
                            view.stop_reply()
                            view.ready()
                            say("Stopped.")
                            handled = True
                    if handled:
                        if prompt is not None:
                            failed = chat.session.failed
                            break
                        continue
                    with chat.recorder.turn(chat.session.current, line):
                        chat.reply(chat.session.content(line), chat.runners())
                except chat.stopped:  # the reply (or a /room's follow-up) was stopped: next line
                    continue
                except Exception as error:  # the chat goes on; one-shot still fails
                    if prompt is not None:
                        raise
                    # Asked before ready(), which forgets. A command's line is always printed, but
                    # not /room's when it is its follow-up reply that failed: that one is on screen.
                    printed = view.showed(error) and (command is None or command.lower() == "/room")
                    view.stop_reply()  # nothing left drawing when the line is printed
                    view.ready()
                    if not printed:
                        say(f"{command or 'Reply'} failed: {one_line(error)}")
                    continue
                # An approved agent change: available from the next message (a room or plan
                # in this message may have rebuilt the agents already). A rebuild that failed
                # during the message is tried again here, once per message.
                if chat.runtime.refresh(retry=True) or chat.session.agents is not chat.runtime.agents:
                    chat.session.agents = chat.runtime.agents
                    say("Agents updated.")
                if prompt is not None:
                    break
        finally:  # before the resources' teardown, so nothing draws over it
            if chat is not None and chat.replies is not None:
                try:
                    chat.replies.close()  # a stopped reply still running gets up to 1 s
                except KeyboardInterrupt:
                    pass
            if renderer is not None:
                renderer.close()  # Ctrl+C mid-turn raises no RunError; stop the live view first
            if loader is not None:
                try:
                    loader.shutdown()  # cancel, close what it handed over and nobody took, join up to 1 s
                except KeyboardInterrupt:
                    pass
    if failed:  # after the teardown above
        raise SystemExit(1)
