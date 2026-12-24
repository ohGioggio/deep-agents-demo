"""Ctrl+C stops a reply, handled in one place (v0.9.4): ``run_reply`` runs the chat turn on a worker
thread while the main thread waits in 0.1 s slices and owns every Ctrl+C of the reply.

Fake models, tools and graphs only: no network, no sandbox. A press is ``signal.raise_signal``
from a helper thread, fired only once the code under test said it is ready (an Event set by a fake
model, tool or sink). Every test runs under a guard SIGINT handler that records stray presses and
fails the test, so a late press never aborts the suite.
"""
import _thread
import contextlib
import contextvars
import dataclasses
import io
import json
import random
import signal
import sys
import tempfile
import threading
import time
import traceback
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx2
from deepagents.backends import FilesystemBackend
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from pydantic import Field, PrivateAttr

import test_slash_menu
from deep_agents_demo.config import Settings
from deep_agents_demo.core import turns
from deep_agents_demo.core.runs import RunRecorder
from deep_agents_demo.models.events import (
    ApprovalRequested,
    RunError,
    RunFinished,
    RunStarted,
    TextMessageContent,
    TextMessageEnd,
    TextMessageStart,
)
from deep_agents_demo.persistence.runs import RunStore
from deep_agents_demo.providers.chat import usage_counter
from deep_agents_demo.ui.cli import repl as chat, runners
from deep_agents_demo.ui.cli.render import CliRenderer
from deep_agents_demo.ui.cli.richui.renderer import RichRenderer
from deep_agents_demo.ui.cli.richui.theme import make_console

STOPPED = "Reply stopped. Send a message to continue, or Ctrl+C again at the prompt to quit."
FINISHING = "Finishing the stopped reply… 0 s (Ctrl+C to quit)"
CONFIG = {"configurable": {"thread_id": "t"}}


def reply_module():
    """Imported per test, so a missing module fails each test on its own."""
    from deep_agents_demo.ui.cli import reply
    return reply


# ---- fake models -------------------------------------------------------------------------------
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


def words(count, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(count))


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


def turn_for(agent, text):
    """What the chat loop hands run_reply: the turn, on the worker, with the reply's parts."""
    def turn(config, **parts):
        chat.stream_turn(agent, text, config, reload_skills=False, **parts)
    return turn


def messages(agent, config=CONFIG):
    return agent.get_state(config).values.get("messages", [])


class Collect:
    def __init__(self):
        self.events = []

    def emit(self, event):
        self.events.append(event)


class Nobody:
    """An approver the test never expects to be asked."""

    def __init__(self):
        self.asked = []

    def decide(self, request):
        self.asked.append(request)
        return {"decisions": [{"type": "approve"} for _ in request.get("action_requests", [])]}


APPROVE = {"decisions": [{"type": "approve"}]}


# ---- the guard ---------------------------------------------------------------------------------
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


# ---- the turn engine ---------------------------------------------------------------------------
class EngineTests(unittest.TestCase):
    def test_stream_once_stops_reading_and_closes_the_stream_when_told(self):
        stop, consumed, closed = threading.Event(), [], []

        def chunks():
            try:
                for n in range(1, 6):
                    if n == 3:
                        stop.set()
                    consumed.append(n)
                    yield (), "updates", {"model": {"messages": [AIMessage(content=f"part {n}", id=f"m{n}")]}}
            finally:
                closed.append(True)
        agent = SimpleNamespace(stream=lambda *args, **kwargs: chunks())
        sink = Collect()
        paused = turns.stream_once(agent, {}, CONFIG, sink, should_stop=stop.is_set)
        self.assertEqual(paused, [])
        self.assertEqual(consumed, [1, 2, 3], "nothing read after the stop")
        self.assertEqual(closed, [True], "the stream is closed")
        shown = [e.text for e in sink.events if type(e).__name__ == "MessageEvent"]
        self.assertEqual(shown, ["part 1", "part 2"])

    def test_run_turn_checks_the_stop_before_every_stream(self):
        stop, streams = threading.Event(), []

        class Agent:
            def stream(self, payload, **kwargs):
                streams.append(payload)
                yield (), "updates", {"__interrupt__": [SimpleNamespace(id="i1", value={"action_requests": []})]}

        def decide(request):
            stop.set()  # a press just after the approval was answered
            return {"decisions": []}
        sink = Collect()
        turns.run_turn(Agent(), "hi", CONFIG, sink, decide, should_stop=stop.is_set)
        self.assertEqual(len(streams), 1, "no resume after the stop")
        self.assertFalse(any(isinstance(e, RunFinished) for e in sink.events))
        turns.run_turn(Agent(), "hi", CONFIG, sink, decide, should_stop=lambda: True)
        self.assertEqual(len(streams), 1, "a stopped turn starts no stream")


class StopMiddlewareTests(unittest.TestCase):
    def run_with(self, event, agent, text="go"):
        context = contextvars.copy_context()
        if event is not None:
            context.run(turns.STOP.set, event)
        return context.run(agent.invoke, {"messages": [{"role": "user", "content": text}]}, CONFIG)

    def test_without_a_stop_event_it_does_nothing(self):
        ran = []

        @tool
        def work(x: str) -> str:
            """Work."""
            ran.append(x)
            return "worked"
        agent = graph(Quiet(script=[Say(calls=(("work", {"x": "a"}, "c1"),)), Say("done")]), [work])
        self.run_with(None, agent)
        self.assertEqual(ran, ["a"])
        self.assertEqual(messages(agent)[-1].content, "done")

    def test_a_set_stop_event_refuses_tools_and_ends_the_model_call(self):
        ran = []

        @tool
        def work(x: str) -> str:
            """Work."""
            ran.append(x)
            return "worked"
        model = Quiet(script=[Say(calls=(("work", {"x": "a"}, "c1"),)), Say("never")])
        agent = graph(model, [work])
        event = threading.Event()
        event.set()
        self.run_with(event, agent)
        self.assertEqual(model.seen, [], "no model call starts")
        self.assertEqual(messages(agent)[-1].content, "(stopped)")
        self.assertFalse(messages(agent)[-1].tool_calls)
        refused = turns.StopMiddleware().wrap_tool_call(
            SimpleNamespace(tool_call={"name": "work", "args": {}, "id": "c9"}), lambda request: "ran")
        self.assertEqual(refused, "ran", "no stop event in this context")
        context = contextvars.copy_context()
        context.run(turns.STOP.set, event)
        refused = context.run(turns.StopMiddleware().wrap_tool_call,
                              SimpleNamespace(tool_call={"name": "work", "args": {}, "id": "c9"}),
                              lambda request: "ran")
        self.assertEqual(refused.content, "Not run: the user stopped this reply.")
        self.assertEqual(refused.tool_call_id, "c9")
        self.assertEqual(ran, [])

    def test_the_main_agent_and_every_subagent_and_worker_have_it(self):
        from deep_agents_demo.core import assembly
        from deep_agents_demo.models.agents import AgentDefinition
        captured = {}
        with patch.object(assembly, "create_deep_agent", side_effect=lambda **kw: captured.update(kw)):
            assembly.build_agent("model", None, object(), [], agents=[AgentDefinition(
                name="critic", description="d", prompt="p")])
        has = lambda middleware: sum(isinstance(m, turns.StopMiddleware) for m in middleware)  # noqa: E731
        self.assertEqual(has(captured["middleware"]), 1, "the main agent")
        self.assertTrue(captured["subagents"])
        for spec in captured["subagents"]:
            self.assertEqual(has(spec["middleware"]), 1, spec["name"])
        make = assembly.worker_factory(Quiet(script=[Say("never")]), InMemorySaver(), FilesystemBackend(
            root_dir=tempfile.mkdtemp(), virtual_mode=True), agents=[AgentDefinition(
                name="critic", description="d", prompt="p")])
        worker = make("critic")
        event = threading.Event()
        event.set()
        out = self.run_with(event, worker)
        self.assertEqual(out["messages"][-1].content, "(stopped)", "a plan or room worker built in a reply")


# ---- run_reply ---------------------------------------------------------------------------------
class ReplyTests(Guarded):
    def assertNextTokenStop(self, say):
        """The call ended at its next token after the stop was set (no timing involved)."""
        self.assertIsNotNone(say.sent_at_stop, "the model call saw the stop event set")
        self.assertLessEqual(say.sent - say.sent_at_stop, 1, "the call ended at its next token after the stop")

    def recorder(self, sink):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = RunStore(Path(tmp.name) / "runs.sqlite")
        self.addCleanup(store.close)
        return RunRecorder(sink, store, usage_counter(), user="alice", model="fake"), store

    def test_ctrl_c_while_the_model_streams_stops_at_once_and_nothing_later_is_drawn(self):
        ready = threading.Event()
        say = Say(words(50), gap=0.05, ready_at=5, ready=ready)
        model = Talker(script=[say])
        agent = graph(model)
        seen = Collect()
        recorder, store = self.recorder(seen)
        replies, said, _ = self.replies()
        self.press_when(ready)

        def reply():
            with recorder.turn("c1", "hello"):
                replies.run_reply(turn_for(agent, "hello"), CONFIG, approver=Nobody(), runners={}, sink=recorder)
        ended = self.stops(reply)
        self.assertLess(ended - self.pressed_at[0], 1.0)
        self.assertEqual(said, [STOPPED])
        drawn = len(seen.events)
        self.finish(replies)
        self.assertEqual(len(seen.events), drawn, "no chunk of the stopped reply is drawn later")
        self.assertEqual([run.status for run in store.recent("alice")], ["interrupted"])
        self.assertNextTokenStop(say)

    def test_ctrl_c_during_a_slow_tool_returns_before_the_tool_and_the_next_message_waits(self):
        started = threading.Event()

        @tool
        def slow(x: str) -> str:
            """Sleep."""
            started.set()
            time.sleep(2)
            return "slow done"
        model = Talker(script=[Say(calls=(("slow", {"x": "a"}, "c1"),)), Say("all good")])
        agent = graph(model, [slow])
        replies, said, shown = self.replies()
        self.press_when(started)
        ended = self.stops(lambda: replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Nobody(),
                                                     runners={}, sink=Collect()))
        self.assertLess(ended - self.pressed_at[0], 1.0, "not after the tool")
        self.assertEqual(said, [STOPPED])
        waited = self.finish(replies)
        self.assertGreater(waited, 0.5, "the next message waits for the stopped reply")
        self.assertIn(FINISHING, "".join(shown))
        tool_results = [m.content for m in messages(agent) if m.type == "tool"]
        self.assertEqual(tool_results, ["slow done"], "the tool's result is saved")
        replies.run_reply(turn_for(agent, "again"), CONFIG, approver=Nobody(), runners={}, sink=Collect())
        self.assertEqual(messages(agent)[-1].content, "all good")
        self.assertEqual(len(model.seen), 2, "the stopped reply made no model call after the tool")

    def test_ctrl_c_before_the_first_token_stops_at_once_and_saves_nothing(self):
        started = threading.Event()
        say = Say(words(20), before=1.0, started=started)
        agent = graph(Talker(script=[say]))
        replies, said, _ = self.replies()
        self.press_when(started)
        ended = self.stops(lambda: replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Nobody(),
                                                     runners={}, sink=Collect()))
        self.assertLess(ended - self.pressed_at[0], 1.0)
        self.finish(replies)
        self.assertEqual(say.sent, 1, "the answer ended at its first token")
        self.assertEqual([m.type for m in messages(agent)], ["human"], "nothing unseen is saved")

    def test_ctrl_c_mid_answer_saves_no_part_of_it_and_the_next_turn_never_sees_it(self):
        ready = threading.Event()
        say = Say(words(50), gap=0.05, ready_at=5, ready=ready)
        model = Talker(script=[say, Say("fresh")])
        agent = graph(model)
        replies, _, _ = self.replies()
        self.press_when(ready)
        self.stops(lambda: replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Nobody(), runners={},
                                             sink=Collect()))
        self.finish(replies)
        self.assertNextTokenStop(say)
        self.assertEqual([m.type for m in messages(agent)], ["human"])
        replies.run_reply(turn_for(agent, "again"), CONFIG, approver=Nobody(), runners={}, sink=Collect())
        model_input = " ".join(str(m.content) for m in model.seen[-1])
        self.assertNotIn("w0", model_input)
        self.assertEqual(messages(agent)[-1].content, "fresh")

    def test_no_retry_starts_after_a_stop(self):
        from deep_agents_demo.providers.chat import _client
        attempts, ready = [], threading.Event()

        def handler(request):
            attempts.append(time.monotonic())
            if len(attempts) == 1:
                ready.set()
                event = turns.STOP.get()
                if event is not None:
                    event.wait(2)
                return httpx2.Response(500, json={"error": {"message": "busy"}})
            body = "".join("data: " + json.dumps({
                "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [{"index": 0, "delta": {"content": f"late{i} "}, "finish_reason": None}]}) + "\n\n"
                for i in range(3)) + "data: [DONE]\n\n"
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
        model = _client(Settings.from_env({}), "m", "k", "http://model.test/v1",
                        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
        agent = graph(model)
        replies, said, _ = self.replies()
        self.press_when(ready)
        self.stops(lambda: replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Nobody(), runners={},
                                             sink=Collect()))
        self.finish(replies)
        self.assertEqual(len(attempts), 1, "no second attempt after the stop")
        self.assertEqual([m.type for m in messages(agent)], ["human"])

    def test_ctrl_c_mid_answer_in_a_task_subagent_ends_its_call_and_saves_no_answer(self):
        from deep_agents_demo.core.assembly import build_agent
        ready = threading.Event()
        sub = Say(words(50, "s"), gap=0.05, ready_at=5, ready=ready)
        model = Talker(script=[Say(calls=(("task", {"description": "go", "subagent_type": "general-purpose"}, "t1"),)),
                               sub, Say("after")])
        agent = build_agent(model, InMemorySaver(), FilesystemBackend(root_dir=tempfile.mkdtemp(), virtual_mode=True))
        replies, _, _ = self.replies()
        self.press_when(ready)
        self.stops(lambda: replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Nobody(), runners={},
                                             sink=Collect()))
        self.finish(replies)
        self.assertNextTokenStop(sub)
        saved = " ".join(str(m.content) for m in messages(agent))
        self.assertNotIn("s9", saved, "the parent has no answer from the subagent")
        replies.run_reply(turn_for(agent, "again"), CONFIG, approver=Nobody(), runners={}, sink=Collect())
        self.assertEqual(messages(agent)[-1].content, "after")

    def test_ctrl_c_at_an_approval_prompt_rejects_as_today(self):
        ran, asking = [], threading.Event()

        @tool
        def danger(x: str) -> str:
            """Dangerous."""
            ran.append(x)
            return "done"

        class Prompting:
            def decide(self, request):
                asking.set()
                try:  # the prompt's own Ctrl+C handling
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline:
                        time.sleep(0.01)
                except KeyboardInterrupt:
                    return {"decisions": [{"type": "reject", "message": "no"}]}
                return APPROVE
        model = Talker(script=[Say(calls=(("danger", {"x": "a"}, "c1"),)), Say("as you wish")])
        agent = graph(model, [danger], approve=["danger"])
        replies, said, _ = self.replies()
        self.press_when(asking)
        with self.raising():
            replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Prompting(), runners={}, sink=Collect())
        self.assertEqual(ran, [], "rejected")
        self.assertEqual(said, [], "the reply was not stopped")
        self.assertEqual(messages(agent)[-1].content, "as you wish", "the reply went on with the rejection")

    def test_a_request_posted_with_a_press_is_never_run_and_the_pending_call_is_patched_next_turn(self):
        class Pressing(Collect):
            def emit(self, event):
                super().emit(event)
                if isinstance(event, ApprovalRequested):  # the worker, just before it posts the request
                    signal.raise_signal(signal.SIGINT)
        ran = []

        @tool
        def danger(x: str) -> str:
            """Dangerous."""
            ran.append(x)
            return "done"
        model = Talker(script=[Say(calls=(("danger", {"x": "a"}, "c1"),)), Say("fine")])
        agent = graph(model, [danger], approve=["danger"])
        approver = Nobody()
        replies, said, _ = self.replies()
        self.stops(lambda: replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=approver, runners={},
                                             sink=Pressing()))
        self.assertLess(self.finish(replies), 1.0, "the worker got its answer and ended")
        self.assertEqual(approver.asked, [], "the main thread never ran the stopped reply's request")
        self.assertEqual(said, [STOPPED])
        replies.run_reply(turn_for(agent, "again"), CONFIG, approver=approver, runners={}, sink=Collect())
        self.assertEqual(ran, [])
        self.assertEqual(messages(agent)[-1].content, "fine")
        patched = [m for m in model.seen[-1] if m.type == "tool" and m.tool_call_id == "c1"]
        self.assertEqual(len(patched), 1, "the pending call shows as not completed")

    def test_a_plan_started_by_the_reply_pauses_then_stops_on_ctrl_c_as_today(self):
        running, paused, notes = threading.Event(), threading.Event(), {}

        class Plan:
            label = notice_label = "[plan]"
            pause_requested = False

            def request_pause(self):
                self.pause_requested = True
                paused.set()

            def stop(self):
                notes["stopped"] = True

            def run(self, request):
                notes["stop_event"] = turns.STOP.get()
                notes["main"] = threading.current_thread() is threading.main_thread()
                running.set()
                try:
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline:
                        time.sleep(0.01)
                except KeyboardInterrupt:  # what the runners do with the second press
                    return {"summary": "stopped by the user"}
                return {"summary": "ran out"}

        @tool
        def run_plan(goal: str) -> str:
            """Run a plan."""
            return json.dumps(interrupt({"type": "run_plan", "goal": goal}))
        model = Talker(script=[Say(calls=(("run_plan", {"goal": "g"}, "p1"),)), Say("plan done")])
        agent = graph(model, [run_plan])
        replies, said, _ = self.replies()
        self.press_when(running, paused)
        runner = runners.ctrl_c_runner(Plan(), True, notify=lambda message: None)
        replies.run_reply(turn_for(agent, "plan it"), CONFIG, approver=Nobody(), runners={"run_plan": runner},
                          sink=Collect())
        self.assertTrue(notes["main"], "the plan runs on the main thread")
        self.assertIsNone(notes["stop_event"], "the plan runs outside the reply's stop")
        self.assertTrue(notes.get("stopped"), "second press: stopped")
        self.assertEqual(said, [])
        self.assertEqual(messages(agent)[-1].content, "plan done")
        self.assertIsNone(turns.STOP.get(), "the main thread's context never holds a stop event")

    def test_a_provider_error_is_recorded_and_reaches_the_main_thread_with_its_traceback(self):
        agent = graph(Talker(script=[Say(fail=RuntimeError("provider down"))]))
        seen = Collect()
        recorder, store = self.recorder(seen)
        replies, said, _ = self.replies()
        try:  # not assertRaises: it drops the traceback
            with recorder.turn("c1", "hi"):
                replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Nobody(), runners={}, sink=recorder)
        except RuntimeError as error:
            caught = error
        else:
            self.fail("the provider error did not reach the main thread")
        self.assertEqual(str(caught), "provider down")
        frames = [frame.name for frame in traceback.extract_tb(caught.__traceback__)]
        self.assertIn("_begin", frames, "the original traceback")
        self.assertTrue(any(isinstance(e, RunError) for e in seen.events))
        self.assertEqual([run.status for run in store.recent("alice")], ["error"])
        self.assertEqual(said, [])

    def test_the_turn_counts_its_model_calls_and_tokens(self):
        agent = graph(Talker(script=[Say("hello there", usage=(10, 5))], callbacks=[usage_counter()]))
        recorder, store = self.recorder(Collect())
        replies, _, _ = self.replies()
        with recorder.turn("c1", "hi"):
            replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Nobody(), runners={}, sink=recorder)
        run = store.recent("alice")[0]
        self.assertEqual((run.model_calls, run.input_tokens, run.output_tokens, run.status), (1, 10, 5, "done"))

    def test_ctrl_c_while_a_task_subagent_runs_its_second_of_five_tools(self):
        from deep_agents_demo.core.assembly import build_agent
        second, listed = threading.Event(), []

        class SlowFiles(FilesystemBackend):
            def _slow(self):
                listed.append(time.monotonic())
                if len(listed) == 2:
                    second.set()
                time.sleep(0.5)

            def ls(self, *args, **kwargs):
                self._slow()
                return super().ls(*args, **kwargs)

            def ls_info(self, *args, **kwargs):
                self._slow()
                return super().ls_info(*args, **kwargs)
        task = Say(calls=(("task", {"description": "go", "subagent_type": "general-purpose"}, "t1"),))
        model = Quiet(script=[task, *(Say(calls=(("ls", {"path": "/"}, f"l{i}"),)) for i in range(5)),
                              Say("sub done"), Say("main done")])
        agent = build_agent(model, InMemorySaver(), SlowFiles(root_dir=tempfile.mkdtemp(), virtual_mode=True))
        replies, _, _ = self.replies()
        self.press_when(second)
        self.stops(lambda: replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Nobody(), runners={},
                                             sink=Collect()))
        self.finish(replies)
        self.assertEqual(len(listed), 2, "only the tool already running finished; tools 3 to 5 never ran")
        results = [m for m in messages(agent) if m.type == "tool" and m.tool_call_id == "t1"]
        self.assertEqual(len(results), 1, "the task result is in the parent's checkpoint")
        model.script[:] = [Say("next answer")]
        replies.run_reply(turn_for(agent, "again"), CONFIG, approver=Nobody(), runners={}, sink=Collect())
        self.assertEqual(messages(agent)[-1].content, "next answer")

    def test_a_decide_that_raises_ctrl_c_outside_its_prompt_stops_the_reply(self):
        ran = []

        @tool
        def danger(x: str) -> str:
            """Dangerous."""
            ran.append(x)
            return "done"

        class Breaks:
            def decide(self, request):
                raise KeyboardInterrupt  # a press in the preview, outside the prompt's own try
        agent = graph(Talker(script=[Say(calls=(("danger", {"x": "a"}, "c1"),)), Say("never")]), [danger],
                      approve=["danger"])
        replies, said, _ = self.replies()
        self.stops(lambda: replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Breaks(), runners={},
                                             sink=Collect()))
        self.assertEqual(said, [STOPPED])
        self.assertLess(self.finish(replies), 1.0, "the worker got 'stopped' and ended")
        self.assertEqual(ran, [])

    def test_approve_then_ctrl_c_runs_only_the_approved_tool(self):
        started, ran = threading.Event(), []

        @tool
        def act(x: str) -> str:
            """Act."""
            ran.append(x)
            started.set()
            time.sleep(0.5)
            return "acted"

        class Approve:
            def decide(self, request):
                return APPROVE
        model = Talker(script=[Say(calls=(("act", {"x": "first"}, "a1"),)), Say(calls=(("act", {"x": "second"}, "a2"),)),
                               Say("never")])
        agent = graph(model, [act], approve=["act"])
        replies, _, _ = self.replies()
        self.press_when(started)
        self.stops(lambda: replies.run_reply(turn_for(agent, "hi"), CONFIG, approver=Approve(), runners={},
                                             sink=Collect()))
        self.finish(replies)
        self.assertEqual(ran, ["first"])
        self.assertEqual(len(model.seen), 1, "no model call after the stop")

    def test_the_wrapper_drops_what_the_stopped_reply_sends_later(self):
        ready = threading.Event()

        def turn(config, *, sink, should_stop, **parts):
            sink.emit(RunStarted("r1", "main"))
            ready.set()
            deadline = time.monotonic() + 2
            while not should_stop() and time.monotonic() < deadline:
                time.sleep(0.01)
            for n in range(3):  # a reply that ignores the stop
                sink.emit(TextMessageContent("r1", "m1", f"late {n}"))
        seen = Collect()
        replies, _, _ = self.replies()
        self.press_when(ready)
        self.stops(lambda: replies.run_reply(turn, CONFIG, approver=Nobody(), runners={}, sink=seen))
        self.finish(replies)
        self.assertEqual([type(e).__name__ for e in seen.events], ["RunStarted"])

    def test_a_second_ctrl_c_while_the_stop_settles_the_view_is_absorbed(self):
        ready = threading.Event()

        class View:
            settled = 0

            def stop_hint(self):
                pass

            def stop_reply(self):
                View.settled += 1
                signal.raise_signal(signal.SIGINT)  # the second press, in the middle of settling

            def ready(self):
                pass

        def turn(config, *, should_stop, **parts):
            ready.set()
            deadline = time.monotonic() + 2
            while not should_stop() and time.monotonic() < deadline:
                time.sleep(0.01)
        replies, said, _ = self.replies(view=View())
        self.press_when(ready)
        self.stops(lambda: replies.run_reply(turn, CONFIG, approver=Nobody(), runners={}, sink=Collect()))
        self.assertEqual(said, [STOPPED])
        self.assertEqual(View.settled, 1)

    def test_the_stop_waits_for_an_emit_in_progress_before_settling(self):
        console = make_console(file=io.StringIO(), width=100, force_terminal=True)
        renderer = RichRenderer(console)
        self.addCleanup(renderer.close)
        in_emit, release, log = threading.Event(), threading.Event(), []

        class Blocking:
            def emit(self, event):
                if isinstance(event, RunStarted):
                    in_emit.set()
                    release.wait(2)
                renderer.emit(event)
                if isinstance(event, RunStarted):
                    log.append("emit returned")

        class View:
            def stop_hint(self):
                pass

            def stop_reply(self):
                log.append("settle")
                renderer.stop_reply()

            def ready(self):
                renderer.ready()

        def turn(config, *, sink, should_stop, **parts):
            sink.emit(RunStarted("r1", "main"))
            deadline = time.monotonic() + 2
            while not should_stop() and time.monotonic() < deadline:
                time.sleep(0.01)

        def let_go():
            time.sleep(0.3)  # the main thread is in the stop path by now, waiting for the emit
            release.set()
        replies, _, _ = self.replies(view=View())
        self.press_when(in_emit, then=let_go)
        self.stops(lambda: replies.run_reply(turn, CONFIG, approver=Nobody(), runners={}, sink=Blocking()))
        self.finish(replies)
        self.assertEqual(log, ["emit returned", "settle"])
        self.assertIsNone(renderer._live)
        self.assertIsNone(renderer._root)

    def test_a_proxy_called_on_the_main_thread_runs_directly(self):
        reply = reply_module()
        requests = reply._Requests()
        proxy = requests.proxy(lambda x: x + 1)
        watchdog = threading.Timer(1.0, requests.stop)  # ends a wait that must not happen
        watchdog.start()
        try:
            self.assertEqual(proxy(1), 2)
        except reply.ReplyStopped:
            self.fail("the proxy waited for the main thread on the main thread")
        finally:
            watchdog.cancel()

    def test_a_stop_answers_a_request_already_posted(self):
        reply = reply_module()
        requests = reply._Requests()
        ran, outcome = [], []
        proxy = requests.proxy(lambda: ran.append(1))

        def worker():
            try:
                proxy()
                outcome.append("answered")
            except reply.ReplyStopped:
                outcome.append("stopped")
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        posted = requests.inbox.get(timeout=1)  # the main thread took it off the queue, then a press came
        self.assertIsNotNone(posted)
        requests.stop()
        thread.join(1)
        self.assertEqual(outcome, ["stopped"])
        self.assertEqual(ran, [])
        later = []
        threading.Thread(target=lambda: later.append(self._call(proxy, reply)), daemon=True).start()
        deadline = time.monotonic() + 1
        while not later and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(later, ["stopped"], "a request of a stopped reply is answered at once")

    @staticmethod
    def _call(proxy, reply):
        try:
            proxy()
            return "answered"
        except reply.ReplyStopped:
            return "stopped"

    def test_a_worker_that_raises_system_exit_or_dies_without_a_result_never_hangs(self):
        reply = reply_module()
        replies, _, _ = self.replies()

        def exits(config, **parts):
            raise SystemExit(3)
        with self.assertRaises(SystemExit):
            replies.run_reply(exits, CONFIG, approver=Nobody(), runners={}, sink=Collect())
        began = time.monotonic()
        with patch.object(reply._Requests, "end", lambda self, outcome: None):
            with self.assertRaises(RuntimeError):
                replies.run_reply(lambda config, **parts: None, CONFIG, approver=Nobody(), runners={},
                                  sink=Collect())
        self.assertLess(time.monotonic() - began, 1.0)

    def test_the_guard_catches_a_stray_press(self):
        signal.raise_signal(signal.SIGINT)
        time.sleep(0.01)
        self.assertEqual(len(self.stray), 1)
        self.stray.clear()


# ---- the Rich view -----------------------------------------------------------------------------
def shown(renderer, height=40, width=60):
    console = make_console(file=io.StringIO(), width=width, force_terminal=False, record=True)
    console.height = height
    console.print(renderer)
    return console.export_text()


def answer(sink, run, text):
    sink.emit(RunStarted(run, "main"))
    sink.emit(TextMessageStart(run, f"{run}-m", "main"))
    sink.emit(TextMessageContent(run, f"{run}-m", text))
    sink.emit(TextMessageEnd(run, f"{run}-m", text, 1, 1, False))
    sink.emit(RunFinished(run, "main", 1, 1, 0.1, time.time()))


class RichStopTests(Guarded):
    def renderer(self):
        console = make_console(file=io.StringIO(), width=100, force_terminal=True)
        renderer = RichRenderer(console)
        self.addCleanup(renderer.close)
        return renderer, console

    def assert_settled(self, renderer, console):
        from rich.file_proxy import FileProxy
        from rich.live import _RefreshThread
        self.assertIsNone(renderer._live)
        self.assertEqual(console._live_stack, [])
        self.assertNotIsInstance(sys.stdout, FileProxy)
        deadline = time.monotonic() + 1  # Live.stop() tells its refresh thread to end, without a join
        while time.monotonic() < deadline and any(
                isinstance(t, _RefreshThread) and t.is_alive() for t in threading.enumerate()):
            time.sleep(0.01)
        self.assertFalse([t for t in threading.enumerate() if isinstance(t, _RefreshThread) and t.is_alive()])

    def test_ctrl_c_at_random_moments_never_leaves_a_live_view(self):
        renderer, console = self.renderer()
        rng = random.Random(9404)
        replies, said, _ = self.replies(view=renderer)
        for run in range(200):
            ready = threading.Event()

            def turn(config, *, sink, should_stop, run=run, ready=ready, **parts):
                n = 0
                deadline = time.monotonic() + 2
                while not should_stop() and time.monotonic() < deadline:
                    rid = f"r{run}-{n}"
                    sink.emit(RunStarted(rid, "main"))
                    ready.set()
                    sink.emit(TextMessageStart(rid, f"{rid}-m", "main"))
                    sink.emit(TextMessageContent(rid, f"{rid}-m", "some words"))
                    time.sleep(0.005)
                    sink.emit(TextMessageEnd(rid, f"{rid}-m", "some words", 1, 1, False))
                    sink.emit(RunFinished(rid, "main", 1, 1, 0.01, time.time()))
                    n += 1
            delay, moment = rng.uniform(0, 0.03), threading.Event()

            def at_random_moment(ready=ready, delay=delay, moment=moment):
                if ready.wait(2):  # the reply is drawing: press a random moment into it
                    time.sleep(delay)
                    moment.set()
            threading.Thread(target=at_random_moment, daemon=True).start()
            presser = self.press_when(moment)
            self.stops(lambda: replies.run_reply(turn, CONFIG, approver=Nobody(), runners={}, sink=renderer))
            presser.join(2)
            replies.finish()
            self.assert_settled(renderer, console)
        self.assertEqual(said, [STOPPED] * 200)
        self.assertEqual(test_slash_menu.read_with(["hello\r"], console=console), "hello")

    def test_after_a_stop_the_next_reply_is_drawn_again(self):
        renderer, console = self.renderer()
        replies, _, _ = self.replies(view=renderer)
        ready = threading.Event()

        def stopped_turn(config, *, sink, should_stop, **parts):
            sink.emit(RunStarted("r1", "main"))
            sink.emit(TextMessageStart("r1", "m1", "main"))
            sink.emit(TextMessageContent("r1", "m1", "half an answ"))
            ready.set()
            deadline = time.monotonic() + 2
            while not should_stop() and time.monotonic() < deadline:
                time.sleep(0.01)
        self.press_when(ready)
        self.stops(lambda: replies.run_reply(stopped_turn, CONFIG, approver=Nobody(), runners={}, sink=renderer))
        replies.finish()
        self.assert_settled(renderer, console)
        replies.run_reply(lambda config, *, sink, **parts: answer(sink, "r2", "second answer"), CONFIG,
                          approver=Nobody(), runners={}, sink=renderer)
        self.assert_settled(renderer, console)
        out = console.file.getvalue()
        self.assertIn("half an answ", out, "what was written stays on screen")
        self.assertIn("second answer", out, "the next reply is drawn")

    def test_the_hint_shows_while_a_reply_runs_and_is_gone_once_settled(self):
        renderer, _ = self.renderer()
        renderer.emit(RunStarted("r0", "main"))
        self.assertNotIn("Ctrl+C to stop", shown(renderer), "a room or plan turn: no hint")
        renderer.close()
        renderer.stop_hint()
        renderer.emit(RunStarted("r1", "main"))
        self.assertIn("Ctrl+C to stop", shown(renderer))
        renderer.emit(TextMessageStart("r1", "m1", "main"))
        renderer.emit(TextMessageContent("r1", "m1", "hi"))
        self.assertIn("Ctrl+C to stop", shown(renderer))
        renderer.emit(TextMessageEnd("r1", "m1", "hi", 1, 1, False))
        self.assertNotIn("Ctrl+C to stop", shown(renderer))
        renderer.emit(RunFinished("r1", "main", 1, 1, 1.0, 0.0))
        self.assertNotIn("Ctrl+C to stop", shown(renderer))

    def test_the_hint_shows_while_a_tool_runs_but_not_while_a_plan_runs(self):
        from deep_agents_demo.models.events import ToolCallEnd, ToolCallStart
        renderer, _ = self.renderer()
        renderer.stop_hint()
        renderer.emit(RunStarted("r1", "main"))
        renderer.emit(ToolCallStart("r1", "c1", "execute", {"command": "sleep 9"}))
        self.assertIn("Ctrl+C to stop", shown(renderer))
        renderer.emit(ToolCallEnd("r1", "c1", "execute", "ok", "done", 1.0, "done"))
        renderer.emit(ToolCallStart("r1", "p1", "run_plan", {"goal": "g"}))
        self.assertNotIn("Ctrl+C to stop", shown(renderer), "Ctrl+C pauses a plan")

    def test_the_plain_hint(self):
        lines = []
        CliRenderer(lines.append).stop_hint()
        self.assertEqual(lines, ["(Ctrl+C to stop)"])


# ---- the chat loop -----------------------------------------------------------------------------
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


def waiting_prompt(at_prompt):
    """An input that waits (up to 2 s) for Ctrl+C, as a real prompt does."""
    def read():
        at_prompt.set()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            time.sleep(0.01)
        return "exit"
    return read


class ChatLoopTests(Guarded):
    def run_chat(self, session, **kwargs):
        try:
            with self.raising():
                session.run(**kwargs)
        except KeyboardInterrupt:
            raise AssertionError("Ctrl+C escaped run_chat") from None

    def test_a_stopped_reply_keeps_the_chat_and_the_turn_is_interrupted(self):
        ready = threading.Event()
        agent = graph(Talker(script=[Say(words(50), gap=0.05, ready_at=5, ready=ready), Say("second")]))
        session = Chat(self, agent, ["hello", "again"])
        self.press_when(ready)
        self.run_chat(session)
        self.assertEqual(session.text().count(STOPPED), 1)
        self.assertEqual(sorted(session.statuses()), ["done", "interrupted"])
        from deep_agents_demo.persistence.chats import thread_id
        self.assertEqual(messages(agent, {"configurable": {"thread_id": thread_id("alice", "c1")}})[-1].content,
                         "second")

    def test_ctrl_c_during_finishing_quits(self):
        started = threading.Event()

        @tool
        def slow(x: str) -> str:
            """Sleep."""
            started.set()
            time.sleep(1.5)
            return "slow done"
        agent = graph(Talker(script=[Say(calls=(("slow", {"x": "a"}, "c1"),)), Say("never")]), [slow])
        finishing = threading.Event()
        session = Chat(self, agent, ["hello", "next", "never read"])
        original = session._print

        def printing(*args, **kwargs):
            original(*args, **kwargs)
            if any("Finishing the stopped reply" in str(a) for a in args):
                finishing.set()
        session._print = printing
        self.press_when(started, finishing)
        self.run_chat(session)
        self.assertEqual(session.lines, ["never read"], "the app quit")
        self.assertEqual(session.statuses(), ["interrupted"])

    def test_room_follow_up_stops_like_any_reply(self):
        ready = threading.Event()
        agent = graph(Talker(script=[Say(words(50), gap=0.05, ready_at=5, ready=ready)]))
        session = Chat(self, agent, ["/room critic general-purpose -- Ship?", "after"])
        room = MagicMock(return_value={"summary": "ship it", "transcript": ""})
        self.press_when(ready)
        agent_after = []

        def after():
            agent_after.append(True)
            return "exit"
        session.lines[1] = after
        self.run_chat(session, extra=[patch.object(chat, "runners_for", return_value={"start_room": room})])
        self.assertEqual(agent_after, [True], "the loop read the next line")
        self.assertEqual(session.text().count(STOPPED), 1)
        run = session.store.recent("alice")[0]
        self.assertEqual(run.status, "interrupted")
        parts = session.store.get("alice", run.id).parts
        self.assertEqual([(p.kind, p.status) for p in parts], [("room", "done")])

    def test_switch_waits_for_the_stopped_reply_whose_file_stays_in_its_chat(self):
        started = threading.Event()
        session = None

        @tool
        def write(x: str) -> str:
            """Write a file in the chat's folder."""
            started.set()
            time.sleep(1.0)
            folder = session.root / session.runtime.scope.chat
            folder.mkdir(exist_ok=True)
            (folder / "out.txt").write_text(x)
            return "written"
        agent = graph(Talker(script=[Say(calls=(("write", {"x": "a"}, "c1"),)), Say("never")]), [write])
        session = Chat(self, agent, ["hello", "/switch other"])
        self.press_when(started)
        self.run_chat(session)
        self.assertIn("Finishing the stopped reply…", session.text())
        self.assertTrue((session.root / "c1" / "out.txt").exists(), "written in the original chat")
        self.assertFalse((session.root / "other").exists())
        self.assertEqual(session.runtime.scope.chat, "other")

    def test_delete_waits_for_the_stopped_reply(self):
        started, done, when = threading.Event(), threading.Event(), []

        @tool
        def slow(x: str) -> str:
            """Sleep."""
            started.set()
            time.sleep(1.0)
            done.set()
            return "slow done"
        agent = graph(Talker(script=[Say(calls=(("slow", {"x": "a"}, "c1"),)), Say("never")]), [slow])
        session = Chat(self, agent, ["hello", "/delete c1", "y"])
        session.runtime.chats.delete.side_effect = lambda name: when.append(done.is_set())
        self.press_when(started)
        self.run_chat(session)
        self.assertEqual(when, [True], "deleted only once the worker ended")
        self.assertNotIn("Traceback", session.text())

    def test_a_double_press_stops_the_reply_then_quits_at_the_prompt(self):
        ready, at_prompt = threading.Event(), threading.Event()
        agent = graph(Talker(script=[Say(words(50), gap=0.05, ready_at=5, ready=ready)]))
        session = Chat(self, agent, ["hello", waiting_prompt(at_prompt), "never read"])
        self.press_when(ready, at_prompt)
        began = time.monotonic()
        self.run_chat(session)
        self.assertLess(time.monotonic() - began, 1.9, "quit at the second press")
        self.assertEqual(session.text().count(STOPPED), 1)
        self.assertEqual(session.lines, ["never read"])
        self.assertEqual(session.statuses(), ["interrupted"], "the chat is saved")

    def test_a_provider_error_keeps_the_chat_and_the_turn_is_an_error(self):
        agent = graph(Talker(script=[Say(fail=RuntimeError("provider down"))]))
        session = Chat(self, agent, ["hello"])
        self.run_chat(session)
        self.assertIn("Reply failed: provider down", session.text())
        self.assertEqual(session.statuses(), ["error"])

    def test_plain_mode_says_how_to_stop_once_per_reply_and_not_in_one_shot(self):
        agent = graph(Talker(script=[Say("one"), Say("two"), Say("three")]))
        session = Chat(self, agent, ["one", "two", "/help"])
        self.run_chat(session)
        self.assertEqual(session.text().count("(Ctrl+C to stop)"), 2)
        one_shot = Chat(self, agent, [])
        self.run_chat(one_shot, prompt="x")
        self.assertNotIn("(Ctrl+C to stop)", one_shot.text())

    def test_one_shot_does_not_use_run_reply_and_ctrl_c_still_exits(self):
        reply = reply_module()
        session = Chat(self, MagicMock(), [])
        with self.assertRaises(KeyboardInterrupt):
            session.run(prompt="x", extra=[
                patch.object(chat, "stream_turn", side_effect=KeyboardInterrupt),
                patch.object(reply.Replies, "run_reply", side_effect=AssertionError("run_reply in one-shot"))])
        self.assertEqual(session.statuses(), ["interrupted"])


if __name__ == "__main__":
    unittest.main()
