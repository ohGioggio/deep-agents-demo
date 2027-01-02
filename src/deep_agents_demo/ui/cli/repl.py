"""The interactive chat: the input loop and streamed output. The slash commands are in
ui/cli/session.py, the plan, room, swarm and /pipeline runners in ui/cli/runners.py.

This module is light: it imports only the standard library and the app's light modules, so the
chat's input box can be shown before the agent stack (deepagents, LangChain, OpenAI, Qdrant) is
loaded. The heavy parts are imported where they are used, and the interactive chat loads them on a
background thread while the user types (ui/cli/loading.py). ``build_runtime``, ``Resources``,
``stream_turn``, ``runners_for`` and ``prepare_workspace`` stay names of this module, read when
they are called, so a test that patches them here is the one that runs.
"""
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

from deep_agents_demo.config import Settings
from deep_agents_demo.core.approvals import Approvals
from deep_agents_demo.core.runs import RunRecorder
from deep_agents_demo.persistence.chats import thread_id
from deep_agents_demo.persistence.files import user_folder
from deep_agents_demo.startup.workspace import prepare_workspace
from deep_agents_demo.ui.cli.errors import opening_features
from deep_agents_demo.ui.cli.loading import (
    Cancelled,
    Loader,
    Notices,
    presses_recorded,
    start_problem,
)
from deep_agents_demo.ui.cli.prompts import CliInteraction
from deep_agents_demo.ui.cli.render import CliRenderer, one_line
from deep_agents_demo.ui.cli.runners import (
    pipeline_design_recorder,
    pipeline_executor,
    runners_for,
)
from deep_agents_demo.ui.cli.session import COMMANDS, ChatSession
from deep_agents_demo.ui.cli.visible import visible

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


def stream_turn(agent, prompt, config, reload_skills=True, approver=None, runners=None,
                label=None, quiet=False, show=None, sink=None, should_stop=None) -> None:
    """One turn printed by the CLI renderer, with ``approver`` deciding paused calls
    (without one, paused calls are rejected: nobody can approve them). ``should_stop`` ends
    it early (a reply the user stopped, ui/cli/reply.py)."""
    from deep_agents_demo.core.turns import run_turn
    approver = approver or Approvals()
    run_turn(agent, prompt, config, sink or CliRenderer(), approver.decide, runners, reload_skills, label,
             quiet, show, should_stop)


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
    _ChatRun(settings, user, thread, prompt, verbose, plain).run()


class _ChatRun:
    """One ``run_chat``: a method per step, and what the steps share."""

    def __init__(self, settings: Settings, user: str, thread: str, prompt: str | None,
                 verbose: bool, plain: bool):
        from deep_agents_demo.ui.cli.richui.mode import use_rich
        self.settings, self.user, self.thread = settings, user, thread
        self.prompt, self.verbose = prompt, verbose
        self.quiet = prompt is not None and not verbose
        self.rich = use_rich(prompt is None, plain, sys.stdin.isatty(), sys.stdout.isatty())
        # Startup chatter only helps in an interactive chat; --prompt prints just the answer.
        self.say = (lambda *args: print(*map(visible, args))) if prompt is None else (lambda *_args, **_kwargs: None)
        # Filled in by _open; the chat is ready once the agent is loaded (_begin).
        self.loader: Loader | None = None
        self.notices: Notices | None = None
        self.chat: Any = None
        self.renderer: Any = None
        self.failed = False  # a one-shot command that was refused or failed

    def run(self) -> None:
        prepare_workspace(self.settings)
        self.say(GREETING)
        with ExitStack() as owned:  # the resources, once loaded here or handed over by the loader
            try:
                loaded = self._open(owned)
                if self.loader is None:
                    self.chat = self._begin(*loaded)
                while True:
                    line = self._read_line()
                    if line is None:
                        break
                    if self.chat is None and not self._wait_for_load(line, owned):
                        break
                    if not self._run_line(line):
                        break
            finally:  # before the resources' teardown, so nothing draws over it
                self._close()
        if self.failed:  # after the teardown above
            raise SystemExit(1)

    def _open(self, owned: ExitStack):
        """Start the loader (interactive) or load here (one-shot), then the screen. Returns what a
        one-shot run loaded, or None."""
        settings, user, thread, prompt, say = self.settings, self.user, self.thread, self.prompt, self.say
        loaded = None
        if prompt is None:
            notices = self.notices = Notices()
            loader = self.loader = Loader(
                lambda stack, cancelled: _load(settings, user, thread, notices, stack, cancelled))
            loader.start()
        else:
            with opening_features():
                opened = Resources.open(settings, notify=say, warn=_warn)
            resources = owned.enter_context(opened)
            loaded = (resources, build_runtime(resources, user, notify=say, chat=thread))
        self.tables: Any = None
        self.box: Any = None
        self.interaction: Any = CliInteraction()
        self.notify: Any = None
        if self.rich:
            self.renderer, self.interaction, self.tables = _rich_parts(self.verbose)
            self.notify = self.renderer.notify
        renderer = self.renderer
        self.view: Any = renderer if renderer is not None else CliRenderer()
        if self.rich:
            from deep_agents_demo.features.voice.dictation import Dictation
            from deep_agents_demo.ui.cli.richui.input_box import InputBox
            history = settings.paths.data / "history" / f"{user_folder(user)}.txt"
            # Until the agent is loaded, completion lists no chats and no agents.
            self.box = InputBox(
                COMMANDS, lambda: self.chat.runtime.chats.list() if self.chat is not None else [],
                lambda: [(a["name"], a["description"]) for a in self.chat.session.agents.overview()]
                if self.chat is not None and self.chat.session.agents is not None else [],
                history, thread, console=renderer.console, dictation=Dictation(
                    settings.paths.data / "models" / "tinyasr", settings.voice.language))
        return loaded

    def _begin(self, resources, runtime):
        """The chat's session, built here on the main thread once the agent is loaded."""
        settings, user, thread, prompt, quiet = self.settings, self.user, self.thread, self.prompt, self.quiet
        say, view, interaction, notify, tables = self.say, self.view, self.interaction, self.notify, self.tables
        from deep_agents_demo.providers.chat import usage_counter
        from deep_agents_demo.ui.cli.pipeline_command import (
            PipelineCommands,
            parse_pipeline_command,
        )
        from deep_agents_demo.ui.cli.reply import Replies, ReplyStopped
        # The sink every turn, plan, room and swarm emits to: it saves each turn as a run.
        recorder = RunRecorder(view, resources.runs, usage_counter(), user=user,
                               model=settings.chat.model,  # type: ignore[arg-type]  # the app refuses to start without one
                               say=notify or _warn)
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
                              limits=runtime.limits,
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

    def _read_line(self) -> str | None:
        """The next line (the prompt itself in a one-shot run), or None to quit."""
        current = self.chat.session.current if self.chat is not None else self.thread
        try:
            if self.prompt is not None:
                return self.prompt
            if self.box is not None:
                return self.box.read(current).strip()
            return input(f"\n[{current}] You: ").strip()
        except (EOFError, KeyboardInterrupt):
            return None

    def _wait_for_load(self, line: str, owned: ExitStack) -> bool:
        """The first line: wait for the agent before acting on it. False to quit."""
        loader = self.loader
        assert loader is not None and self.notices is not None  # an interactive chat has both
        if line.lower() in QUIT:
            if loader.ready.is_set() and loader.error is not None:
                self._give_up(line, loader.error)
            return False  # the loader is cancelled and joined in _close
        with presses_recorded() as pressed:  # a press while waiting quits
            if loader.wait(pressed) and loader.error is None:
                handed = loader.take()
                owned.enter_context(handed[0])
        if pressed.is_set():
            return False
        self.notices.release()  # what the load said, now that the prompt is gone
        if loader.error is not None:
            self._give_up(line, loader.error)
        self.chat = self._begin(*handed[1])
        return True

    def _give_up(self, line: str, error: BaseException) -> None:
        """The load failed: say so in plain lines, then raise its own exception (its
        traceback is kept)."""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        print(visible(f"Couldn't start: {start_problem(error)}"))
        if line and line.lower() not in QUIT:
            print(visible(f"What you typed was not sent: {line}"))
        raise error

    def _run_line(self, line: str) -> bool:
        """Act on one line: a command or a message. False to quit."""
        chat, prompt = self.chat, self.prompt
        if line.lower() in QUIT:
            return False
        if chat.replies is not None:
            # A stopped reply still finishing writes its chat: nothing else may touch a
            # chat meanwhile (a message, /switch, /rename, /delete, /room, /pipeline).
            try:
                chat.replies.finish()
            except KeyboardInterrupt:
                return False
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
                    self.view.stop_reply()
                    self.view.ready()
                    self.say("Stopped.")
                    handled = True
            if handled:
                if prompt is not None:
                    self.failed = chat.session.failed
                    return False
                return True
            with chat.recorder.turn(chat.session.current, line):
                chat.reply(chat.session.content(line), chat.runners())
        except chat.stopped:  # the reply (or a /room's follow-up) was stopped: next line
            return True
        except Exception as error:  # the chat goes on; one-shot still fails
            if prompt is not None:
                raise
            self._report_error(error, command)
            return True
        # An approved agent change: available from the next message (a room or plan
        # in this message may have rebuilt the agents already). A rebuild that failed
        # during the message is tried again here, once per message.
        if chat.runtime.refresh(retry=True) or chat.session.agents is not chat.runtime.agents:
            chat.session.agents = chat.runtime.agents
            self.say("Agents updated.")
        return prompt is None

    def _report_error(self, error: Exception, command: str | None) -> None:
        """A line that failed in the chat: one line, unless the screen shows the error already."""
        # Asked before ready(), which forgets. A command's line is always printed, but
        # not /room's when it is its follow-up reply that failed: that one is on screen.
        printed = self.view.showed(error) and (command is None or command.lower() == "/room")
        self.view.stop_reply()  # nothing left drawing when the line is printed
        self.view.ready()
        if not printed:
            self.say(f"{command or 'Reply'} failed: {one_line(error)}")

    def _close(self) -> None:
        """Stop what still runs or draws, in this order, before the resources close."""
        if self.chat is not None and self.chat.replies is not None:
            try:
                self.chat.replies.close()  # a stopped reply still running gets up to 1 s
            except KeyboardInterrupt:
                pass
        if self.renderer is not None:
            self.renderer.close()  # Ctrl+C mid-turn raises no RunError; stop the live view first
        if self.loader is not None:
            try:
                self.loader.shutdown()  # cancel, close what it handed over and nobody took, join up to 1 s
            except KeyboardInterrupt:
                pass
