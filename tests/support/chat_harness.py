"""Drives run_chat and run_reply with real graphs, scripted models and a guarded Ctrl+C."""
import _thread
import contextlib
import dataclasses
import io
import json
import signal
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field, PrivateAttr

from deep_agents_demo.config import Settings
from deep_agents_demo.core import turns
from deep_agents_demo.persistence.runs import RunStore
from deep_agents_demo.ui.cli import repl as chat
from deep_agents_demo.ui.cli.richui.renderer import RichRenderer
from deep_agents_demo.ui.cli.richui.theme import make_console

STOPPED = "Reply stopped. Send a message to continue, or Ctrl+C again at the prompt to quit."
CONFIG = {"configurable": {"thread_id": "t"}}


def reply_module():
    """Imported per test, so a missing module fails each test on its own."""
    from deep_agents_demo.ui.cli import reply
    return reply


@dataclasses.dataclass
class Say:
    """One model call: its text (streamed word by word), tool calls and usage."""
    text: str = ""
    calls: tuple = ()             # (name, args, id)
    usage: tuple = (0, 0)
    before: float = 0.0           # seconds before the first token
    gap: float = 0.0              # seconds between tokens
    started: threading.Event | None = None
    ready_at: int = 0             # set ``ready`` once this many tokens were sent
    ready: threading.Event | None = None
    fail: BaseException | None = None
    sent: int = 0                 # tokens sent so far
    sent_at_stop: int | None = None   # tokens sent when the reply's stop event was first seen set

    def tool_calls(self):
        return [{"name": n, "args": a, "id": i} for n, a, i in self.calls]


class Quiet(BaseChatModel):
    """A scripted model that answers each call whole (no tokens)."""
    script: list = Field(default_factory=list)
    seen: list = Field(default_factory=list)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _take(self, messages) -> Say:
        with self._lock:
            self.seen.append(list(messages))
            return self.script.pop(0)

    @staticmethod
    def _begin(say: Say) -> None:
        if say.started is not None:
            say.started.set()
        if say.before:
            time.sleep(say.before)
        if say.fail is not None:
            raise say.fail

    @staticmethod
    def _usage(say):
        return {"input_tokens": say.usage[0], "output_tokens": say.usage[1],
                "total_tokens": say.usage[0] + say.usage[1]}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        say = self._take(messages)
        self._begin(say)
        message = AIMessage(content=say.text, tool_calls=say.tool_calls(), usage_metadata=self._usage(say))
        return ChatResult(generations=[ChatGeneration(message=message)])


class Talker(Quiet):
    """A scripted model that streams: each word is a token (``on_llm_new_token``), then the tool
    calls, then a last chunk with the usage."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        say = self._take(messages)
        self._begin(say)
        mid = f"run-{uuid.uuid4()}"
        pieces = say.text.split(" ") if say.text else []
        for n, word in enumerate(pieces, 1):
            event = turns.STOP.get()
            if say.sent_at_stop is None and event is not None and event.is_set():
                say.sent_at_stop = say.sent
            piece = word + (" " if n < len(pieces) else "")
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece, id=mid))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            say.sent = n
            if say.ready is not None and n == say.ready_at:
                say.ready.set()
            yield chunk
            if say.gap:
                time.sleep(say.gap)
        if say.calls:
            chunk = ChatGenerationChunk(message=AIMessageChunk(content="", id=mid, tool_call_chunks=[
                {"name": n, "args": json.dumps(a), "id": i, "index": k} for k, (n, a, i) in enumerate(say.calls)]))
            if run_manager:
                run_manager.on_llm_new_token("", chunk=chunk)
            yield chunk
        last = ChatGenerationChunk(message=AIMessageChunk(content="", id=mid, usage_metadata=self._usage(say),
                                                          chunk_position="last"))
        if run_manager:
            run_manager.on_llm_new_token("", chunk=last)
        yield last


def graph(model, tools=(), approve=()):
    """A chat agent like the main one: stop handling, patched tool calls, approvals."""
    middleware = [turns.StopMiddleware(), PatchToolCallsMiddleware()]
    if approve:
        middleware.append(HumanInTheLoopMiddleware(interrupt_on={name: True for name in approve}))
    return create_agent(model, list(tools), middleware=middleware, checkpointer=InMemorySaver())


class Chat:
    """run_chat with a real graph, scripted input lines, a real run store; prints are kept."""

    def __init__(self, test, agent, lines, root=None):
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = RunStore(self.root / "runs.sqlite")
        test.addCleanup(self.store.close)
        self.test, self.out, self.lines = test, [], list(lines)
        runtime = MagicMock()
        runtime.agent = agent
        runtime.chats.user = "alice"
        runtime.chats.exists.return_value = True
        runtime.chats.info.return_value = SimpleNamespace(turns=0)
        runtime.scope = SimpleNamespace(chat="c1")
        runtime.uploads = runtime.attachments = runtime.folders = None
        runtime.make_worker = None
        runtime.refresh.return_value = False
        self.runtime = runtime

    def _read(self, *_args):
        if not self.lines:
            raise EOFError
        item = self.lines.pop(0)
        return item() if callable(item) else item

    def _print(self, *args, **kwargs):
        self.out.append(" ".join(map(str, args)) + kwargs.get("end", "\n"))

    def text(self):
        return "".join(self.out)

    def run(self, prompt=None, extra=()):
        from deep_agents_demo.ui.cli.richui import mode
        resources = MagicMock()
        resources.runs = self.store
        opened = MagicMock()
        opened.__enter__.return_value = resources
        opened.__exit__.return_value = False
        with contextlib.ExitStack() as stack:
            for p in (patch.object(chat, "build_runtime", return_value=self.runtime),
                      patch.object(chat.Resources, "open", return_value=opened),
                      patch.object(chat, "prepare_workspace"),
                      patch.object(mode, "use_rich", return_value=False),
                      patch("builtins.print", self._print),
                      patch("builtins.input", self._read), *extra):
                stack.enter_context(p)
            base = Settings.from_env({})
            settings = dataclasses.replace(base, chat=dataclasses.replace(base.chat, model="fake-model"))
            chat.run_chat(settings, "alice", "c1", prompt=prompt)

    def statuses(self):
        return [run.status for run in self.store.recent("alice")]


class Guarded(unittest.TestCase):
    def setUp(self):
        self.stray = []
        self.pressers = []
        self.pressed_at = []
        self._original = signal.getsignal(signal.SIGINT)
        self.hung = None  # set by the finish() watchdog: the guard then fails the test

        def guard(_signum, _frame):
            if self.hung is not None:
                message, self.hung = self.hung, None
                raise AssertionError(message)
            self.stray.append(time.monotonic())
        self.guard = guard
        signal.signal(signal.SIGINT, self.guard)
        self.addCleanup(self._unguard)

    def _unguard(self):
        for presser in self.pressers:
            presser.join(2)
        time.sleep(0.02)  # a press raised just now is handled here, by the guard
        handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._original)
        self.assertIs(handler, self.guard, "the code under test left its own SIGINT handler")
        self.assertEqual(self.stray, [], "a Ctrl+C reached no code under test")

    @contextlib.contextmanager
    def raising(self):
        """Ctrl+C raises KeyboardInterrupt here, as in the app (the guard comes back afterwards)."""
        signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, self.guard)

    def press_when(self, *readies, then=None):
        """One press after each ready event, in order (an unset event within 2 s: no more presses)."""
        def run():
            for ready in readies:
                if not ready.wait(2):
                    return
                self.pressed_at.append(time.monotonic())
                signal.raise_signal(signal.SIGINT)
            if then is not None:
                then()
        presser = threading.Thread(target=run, daemon=True)
        presser.start()
        self.pressers.append(presser)
        return presser

    def replies(self, view=None):
        said, shown = [], []
        replies = reply_module().Replies(said.append, view=view, show=shown.append)
        self.addCleanup(replies.close)
        return replies, said, shown

    def stops(self, call):
        """Run ``call``, which must end with ReplyStopped; returns the time it ended."""
        reply = reply_module()
        try:
            call()
        except reply.ReplyStopped:
            return time.monotonic()
        except KeyboardInterrupt:
            raise AssertionError("a plain KeyboardInterrupt left run_reply") from None
        self.fail("run_reply returned: the reply was not stopped")

    def finish(self, replies, limit=5.0):
        """``replies.finish()``, failing the test (never hanging the suite) after ``limit`` seconds.
        Over 2 s: the slow-tool test's tool sleeps 2 s and this measures the wait for it."""
        def hung():
            self.hung = f"the stopped reply never finished: finish() still waited after {limit:.0f} s"
            _thread.interrupt_main()  # the guard raises it in the main thread
        watchdog = threading.Timer(limit, hung)
        watchdog.daemon = True
        began = time.monotonic()
        watchdog.start()
        try:
            replies.finish()
        finally:
            watchdog.cancel()
        return time.monotonic() - began


def rich_chat(self, script, lines, **patches):
    buffer = io.StringIO()
    renderer = RichRenderer(make_console(file=buffer, width=100, force_terminal=False))
    session = Chat(self, graph(Talker(script=list(script))), [])
    box = MagicMock()
    box.read.side_effect = [*lines, EOFError]
    resources = MagicMock()
    resources.runs = session.store
    opened = MagicMock()
    opened.__enter__.return_value = resources
    opened.__exit__.return_value = False
    from deep_agents_demo.ui.cli.richui import input_box, mode
    base = Settings.from_env({})
    with self.raising(), patch.object(chat, "build_runtime", return_value=session.runtime), \
            patch.object(chat.Resources, "open", return_value=opened), \
            patch.object(chat, "prepare_workspace"), patch.object(mode, "use_rich", return_value=True), \
            patch.object(chat, "_rich_parts", return_value=(renderer, MagicMock(), None)), \
            patch.object(input_box, "InputBox", return_value=box), patch("builtins.print", session._print), \
            patch.multiple(chat, **patches) if patches else patch.object(chat, "QUIT", chat.QUIT):
        chat.run_chat(dataclasses.replace(base, chat=dataclasses.replace(base.chat, model="m")), "alice", "c1")
    return buffer.getvalue() + session.text()
