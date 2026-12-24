"""The engine's run, text, tool call and subagent events (alongside today's events)."""
import json
import tempfile
import time
import unittest
from pathlib import Path

from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from streaming_model import StreamingModel
from support.models import call
from support.orchestration import RoomBase, RunnerBase

from deep_agents_demo.core.assembly import build_agent
from deep_agents_demo.core.progress import _Progress
from deep_agents_demo.core.results import _failed, summarize_result
from deep_agents_demo.core.turns import run_turn
from deep_agents_demo.features.guardrails.feature import Guardrails
from deep_agents_demo.models.events import (
    ApprovalRequested,
    MessageEvent,
    NoticeEvent,
    RunError,
    RunFinished,
    RunStarted,
    StateSnapshot,
    StepFinished,
    StepStarted,
    SubagentFinished,
    SubagentStarted,
    TextMessageContent,
    TextMessageEnd,
    TextMessageStart,
    ToolCallEnd,
    ToolCallStart,
)


class RecordingSink:
    def __init__(self):
        self.events = []

    def emit(self, event) -> None:
        self.events.append(event)

    def of(self, kind):
        return [e for e in self.events if isinstance(e, kind)]


class EngineTest(unittest.TestCase):
    """A clean temporary workspace (with an empty skills folder, so nothing is reported missing)."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "skills").mkdir()
        self.backend = FilesystemBackend(root_dir=str(self.root), virtual_mode=True)

    def agent(self, *responses, features=()):
        return build_agent(StreamingModel(responses=list(responses)), InMemorySaver(), self.backend, list(features))

    def turn(self, *responses, **options) -> RecordingSink:
        sink = RecordingSink()
        run_turn(self.agent(*responses), "go", {"configurable": {"thread_id": "t"}}, sink, None, **options)
        return sink


def tasks(*call_ids):
    return AIMessage(content="", tool_calls=[
        {"name": "task", "id": i, "args": {"description": f"job {i}", "subagent_type": "general-purpose"}}
        for i in call_ids])


class TurnEventTests(EngineTest):
    def test_streamed_answer_arrives_in_pieces(self):
        sink = self.turn(AIMessage(content="The answer is here.", id="a1"))
        self.assertEqual(len(sink.of(TextMessageStart)), 1)
        pieces = sink.of(TextMessageContent)
        self.assertGreaterEqual(len(pieces), 3)
        self.assertEqual("".join(p.delta for p in pieces), "The answer is here.")
        [end] = sink.of(TextMessageEnd)
        self.assertEqual((end.text, end.input_tokens, end.output_tokens, end.has_tool_calls),
                         ("The answer is here.", 100, 10, False))
        self.assertEqual([e.text for e in sink.of(MessageEvent)], ["The answer is here."], "today's event still comes")

    def test_run_started_and_finished_around_the_turn(self):
        sink = self.turn(AIMessage(content="Done.", id="a1"))
        self.assertIsInstance(sink.events[0], RunStarted)
        self.assertIsInstance(sink.events[-1], RunFinished)
        started, finished = sink.events[0], sink.events[-1]
        self.assertEqual((started.run_id, started.label), (finished.run_id, "main"))
        self.assertEqual((finished.input_tokens, finished.output_tokens), (100, 10))
        self.assertGreaterEqual(finished.duration, 0)
        self.assertEqual({e.run_id for e in sink.of(TextMessageContent)}, {started.run_id})

    def test_tool_call_start_and_end(self):
        sink = self.turn(call("ls", {"path": "/skills/"}, "l"), AIMessage(content="Nothing there.", id="a2"))
        [start] = sink.of(ToolCallStart)
        self.assertEqual((start.tool_call_id, start.name, start.args), ("l", "ls", {"path": "/skills/"}))
        [end] = sink.of(ToolCallEnd)
        self.assertEqual((end.tool_call_id, end.name, end.status, end.summary, end.result),
                         ("l", "ls", "ok", "No files found", "No files found"))
        self.assertGreaterEqual(end.duration, 0)
        self.assertLess(sink.events.index(start), sink.events.index(end))
        tool_only = sink.of(TextMessageEnd)[0]
        self.assertTrue(tool_only.has_tool_calls)

    def test_failed_tool_is_an_error(self):
        sink = self.turn(call("read_file", {"file_path": "/missing.md"}, "r"), AIMessage(content="Gone.", id="a2"))
        [end] = sink.of(ToolCallEnd)
        self.assertEqual(end.status, "error", end.result)
        self.assertEqual(end.summary, end.result.splitlines()[0][:60])

    def test_subagent_run(self):
        sink = self.turn(tasks("t1"), AIMessage(content="Sub agent done."), AIMessage(content="All done.", id="a2"))
        [started] = sink.of(SubagentStarted)
        main = sink.of(RunStarted)[0].run_id
        self.assertEqual((started.name, started.tool_call_id, started.parent_run_id), ("general-purpose", "t1", main))
        self.assertTrue(started.run_id.startswith("tools:"))
        own = [e for e in sink.of(TextMessageContent) if e.run_id == started.run_id]
        self.assertEqual("".join(e.delta for e in own), "Sub agent done.")
        [finished] = sink.of(SubagentFinished)
        self.assertEqual((finished.run_id, finished.status), (started.run_id, "ok"))
        order = [sink.events.index(e) for e in (started, own[0], finished)]
        self.assertEqual(order, sorted(order))

    def test_subagent_finished_carries_its_totals(self):
        sink = self.turn(tasks("t1"), AIMessage(content="Sub agent done."), AIMessage(content="All done.", id="a2"))
        [finished] = sink.of(SubagentFinished)
        [turn] = sink.of(RunFinished)
        self.assertEqual((finished.input_tokens, finished.output_tokens), (100, 10))  # its one message
        self.assertEqual((turn.input_tokens, turn.output_tokens), (300, 30))          # the whole turn
        self.assertGreaterEqual(finished.duration, 0.0)
        self.assertGreater(finished.ended_at, 1_000_000_000)

    def test_parallel_subagents_have_separate_runs(self):
        sink = self.turn(tasks("t1", "t2"), AIMessage(content="First sub."), AIMessage(content="Second sub."),
                    AIMessage(content="Both done.", id="a2"))
        started = sink.of(SubagentStarted)
        self.assertEqual(len(started), 2)
        self.assertNotEqual(started[0].run_id, started[1].run_id)
        self.assertEqual({s.tool_call_id for s in started}, {"t1", "t2"})
        # each run is matched to its own call: the text it streamed is that call's result
        results = {e.tool_call_id: e.result for e in sink.of(ToolCallEnd)}
        for run in started:
            text = "".join(e.delta for e in sink.of(TextMessageContent) if e.run_id == run.run_id)
            self.assertEqual(text, results[run.tool_call_id])
        self.assertEqual({f.run_id for f in sink.of(SubagentFinished)}, {s.run_id for s in started})

    def test_run_totals_include_nested_runs(self):
        sink = self.turn(tasks("t1"), AIMessage(content="Sub done."), AIMessage(content="Main done.", id="a2"))
        [finished] = sink.of(RunFinished)
        main_own = sum(e.input_tokens for e in sink.of(TextMessageEnd) if e.run_id == finished.run_id)
        self.assertEqual(main_own, 200, "the main agent called the model twice")
        self.assertEqual(finished.input_tokens, 300, "main's 200 plus the subagent's 100")
        self.assertEqual(finished.output_tokens, 30)

    def test_todos_change_is_a_state_snapshot(self):
        todos = [{"content": "look", "status": "pending"}]
        sink = self.turn(call("write_todos", {"todos": todos}, "w"), AIMessage(content="Planned.", id="a2"))
        [snapshot] = sink.of(StateSnapshot)
        self.assertEqual(snapshot.todos, tuple(todos))

    def test_quiet_and_silent_turns_emit_no_new_events(self):
        for options in ({"quiet": True}, {"show": False}):
            with self.subTest(options=options):
                sink = self.turn(AIMessage(content="Done.", id="a1"), **options)
                self.assertFalse([e for e in sink.events if isinstance(e, (RunStarted, TextMessageContent))])

    def test_a_failing_stream_is_a_run_error(self):
        agent = self.agent(AIMessage(content="x"))
        sink = RecordingSink()
        broken = type("Broken", (), {"stream": lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
                                     "get_state": agent.get_state})()
        with self.assertRaises(RuntimeError):
            run_turn(broken, "go", {"configurable": {"thread_id": "t"}}, sink, None)
        [error] = sink.of(RunError)
        self.assertEqual((error.run_id, error.label, error.message), (sink.of(RunStarted)[0].run_id, "main", "boom"))
        self.assertFalse(sink.of(RunFinished))


REJECT = {"decisions": [{"type": "reject", "message": "no"}]}


class ApprovalEventTests(EngineTest):
    def gated(self, decision, call_args=None):
        (self.root / "notes.md").write_text("keep")
        agent = self.agent(call("delete", {"file_path": "/notes.md"}, "d"), AIMessage(content="Ok.", id="a2"),
                           features=[Guardrails.feature()])
        sink = RecordingSink()
        asked = []
        run_turn(agent, "go", {"configurable": {"thread_id": "t"}}, sink,
                 lambda request: asked.append(sink.events[:]) or decision)
        return sink, asked

    def test_approval_is_announced_then_rejected(self):
        sink, asked = self.gated(REJECT)
        [requested] = sink.of(ApprovalRequested)
        [start] = sink.of(ToolCallStart)
        self.assertEqual((requested.run_id, requested.tool_call_id, requested.name),
                         (start.run_id, "d", "delete"))
        self.assertIn(requested, asked[0], "announced before decide is called")
        [end] = sink.of(ToolCallEnd)
        self.assertEqual((end.tool_call_id, end.status), ("d", "rejected"))
        self.assertLess(sink.events.index(requested), sink.events.index(end))
        self.assertTrue((self.root / "notes.md").exists())

    def test_an_approved_call_is_not_rejected(self):
        sink, _ = self.gated({"decisions": [{"type": "approve"}]})
        self.assertEqual(len(sink.of(ApprovalRequested)), 1)
        [end] = sink.of(ToolCallEnd)
        self.assertEqual(end.status, "ok")

    def test_unmatched_approval_has_no_call_id(self):
        from deep_agents_demo.core.progress import _Progress
        sink = RecordingSink()
        progress = _Progress("main")
        ids = progress.approval_requested({"action_requests": [{"name": "delete", "args": {"a": 1}}]}, sink.emit)
        self.assertEqual(ids, [""])
        self.assertEqual(sink.of(ApprovalRequested)[0].tool_call_id, "")


class DelegatedApprovalEventTests(unittest.TestCase):
    """A pause of an agent made in the same message, delegated by a task call."""

    def setUp(self):
        from support.delegation import REMOVED
        REMOVED.clear()
        self.removed = REMOVED

    def run_with(self, responses, decide):
        from support.delegation import parent_for
        sink = RecordingSink()
        run_turn(parent_for(responses), "go", {"configurable": {"thread_id": "t"}}, sink, decide)
        return sink

    def test_a_delegated_pause_is_shown_on_the_task_call_with_the_agent_name(self):
        from support.delegation import APPROVE, ONE_PAUSE
        sink = self.run_with(ONE_PAUSE, lambda request: APPROVE)
        asked = sink.of(ApprovalRequested)
        self.assertEqual([(a.tool_call_id, a.name) for a in asked],
                         [("t1:0", "helper › remove_file"), ("t1:1", "helper › remove_file")])
        self.assertEqual(asked[0].run_id, sink.of(RunStarted)[0].run_id)

    def test_a_rejected_delegated_request_is_a_rejected_event(self):
        from support.delegation import ONE_PAUSE
        decisions = [{"type": "approve"}, {"type": "reject", "message": "no"}]
        sink = self.run_with(ONE_PAUSE, lambda request: {"decisions": decisions})
        self.assertEqual(self.removed, ["/d1"])
        [rejected] = [e for e in sink.of(ToolCallEnd) if e.status == "rejected"]
        self.assertEqual((rejected.tool_call_id, rejected.name, rejected.summary),
                         ("t1:1", "helper › remove_file", "no"))
        task_end = [e for e in sink.of(ToolCallEnd) if e.tool_call_id == "t1"]
        self.assertEqual([(e.name, e.status) for e in task_end], [("task", "ok")],
                         "the task call's own end is the only end with its id, and it is not rejected")
        self.assertLess(sink.events.index(rejected), sink.events.index(task_end[0]))

    def test_a_rejected_delegated_request_does_not_refuse_the_task_call_in_a_step(self):
        import threading

        from deep_agents_demo.features.orchestration.runner import _StepRun, _Tally
        from support.delegation import ONE_PAUSE, parent_for
        step = _StepRun("plan", 1, 1, "helper")
        decisions = [{"type": "approve"}, {"type": "reject", "message": "no"}]
        tally = _Tally(RecordingSink(), step, {"model_calls": 0, "input_tokens": 0, "output_tokens": 0},
                       threading.Lock())
        run_turn(parent_for(ONE_PAUSE), "go", {"configurable": {"thread_id": "t"}}, tally,
                 lambda request: {"decisions": decisions})
        self.assertEqual(step.refused, {"t1:1"}, "only the nested rejected request is refused")
        self.assertEqual(step.tools_used(), ["task"], "the task call still counts as a tool the step used")

    def test_a_task_that_pauses_twice_gets_distinct_ids_per_request(self):
        from support.delegation import APPROVE, TWO_PAUSES, reject
        answers = iter([APPROVE, reject()])
        sink = self.run_with(TWO_PAUSES, lambda request: next(answers))
        asked = sink.of(ApprovalRequested)
        self.assertEqual([a.tool_call_id for a in asked], ["t1:0", "t1:1"])
        rejected = [e for e in sink.of(ToolCallEnd) if e.status == "rejected"]
        self.assertEqual([(e.tool_call_id, e.name) for e in rejected], [("t1:1", "helper › remove_file")])
        self.assertEqual(self.removed, ["/d1"])

    def test_a_parent_and_a_delegated_request_in_one_turn_each_get_their_own_id(self):
        """Two pauses in a row: the parent's own approval pauses before any tool runs, so it
        can never share a pause with a delegated agent's request."""
        from langchain.agents import create_agent
        from langchain.agents.middleware import HumanInTheLoopMiddleware
        from langchain_core.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver

        from support.models import ToolFreeModel as Scripted
        from support.delegation import calls, reject, remove_file, task

        from deep_agents_demo.core.delegation import NewAgentDelegation

        @tool
        def drop(path: str) -> str:
            """Drop a thing."""
            return f"dropped {path}"

        model = Scripted(responses=[
            calls(("task", {"description": "go", "subagent_type": "helper"}, "t1"),
                  ("drop", {"path": "/p"}, "p1")),
            calls(("remove_file", {"path": "/d1"}, "r1")),
            AIMessage(content="sub done"), AIMessage(content="all done")])

        def make(name, extra_middleware=()):
            return create_agent(model=model, tools=[remove_file], system_prompt="", checkpointer=InMemorySaver(),
                                middleware=[HumanInTheLoopMiddleware(interrupt_on={"remove_file": True}),
                                            *extra_middleware])
        make.names = frozenset({"helper"})
        parent = create_agent(model=model, tools=[task, drop], middleware=[
            HumanInTheLoopMiddleware(interrupt_on={"drop": True}),
            NewAgentDelegation(set(), lambda: make)], checkpointer=InMemorySaver())
        sink = RecordingSink()
        run_turn(parent, "go", {"configurable": {"thread_id": "t"}}, sink,
                 lambda request: reject() if "task_call_id" in request else reject("parent no"))
        asked = sorted(a.tool_call_id for a in sink.of(ApprovalRequested))
        self.assertEqual(asked, ["p1", "t1:0"])
        ends = {e.tool_call_id: e.status for e in sink.of(ToolCallEnd)}
        self.assertEqual(ends["p1"], "rejected")
        self.assertEqual(ends["t1:0"], "rejected")
        self.assertEqual(ends["t1"], "ok", "the task call is not refused")
        self.assertEqual(self.removed, [])

    def test_two_task_calls_count_their_delegated_requests_apart(self):
        from deep_agents_demo.core.progress import _Progress
        progress = _Progress("main")
        for task_id, agent in (("t1", "alpha"), ("t2", "beta")):
            progress.calls[task_id] = (progress.main, "task", {"subagent_type": agent}, 0.0)

        def ask(task_id, *names):
            return progress.approval_requested(
                {"task_call_id": task_id, "action_requests": [{"name": n, "args": {}} for n in names]},
                lambda event: None)
        self.assertEqual(ask("t1", "a", "b"), ["t1:0", "t1:1"])
        self.assertEqual(ask("t2", "c"), ["t2:0"])
        self.assertEqual(ask("t1", "d"), ["t1:2"])

    def test_an_approved_delegated_request_is_not_rejected(self):
        from support.delegation import APPROVE, ONE_PAUSE
        sink = self.run_with(ONE_PAUSE, lambda request: APPROVE)
        self.assertFalse([e for e in sink.of(ToolCallEnd) if e.status == "rejected"])


def used(text):
    """A reply that reports token usage (the runner fixtures' models don't)."""
    return AIMessage(content=text, usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})


def step_events(sink):
    return [e for e in sink.events if isinstance(e, (StepStarted, StepFinished))]


class PlanStepEventTests(RunnerBase):
    def test_plan_steps_are_events(self):
        runner = self.runner(used("result one"), used("PASS\nok"), used("result two\nmore"), used("PASS\nfine"))
        sink = RecordingSink()
        runner.sink = sink
        self.plan(runner, ("write it", "general-purpose"), ("check it", "general-purpose"))
        events = step_events(sink)
        self.assertEqual([type(e) for e in events], [StepStarted, StepFinished, StepStarted, StepFinished])
        first, done, second, done2 = events
        self.assertEqual((first.kind, first.number, first.total, first.agent), ("plan", 1, 2, "general-purpose"))
        self.assertEqual((second.number, done2.number), (2, 2))
        self.assertEqual((done.kind, done.status, done.attempts, done.summary), ("plan", "passed", 1, "result one"))
        self.assertEqual(done2.summary, "result two")
        self.assertEqual(done.run_id, first.run_id)
        self.assertNotEqual(first.run_id, second.run_id)
        self.assertEqual((done.input_tokens, done.output_tokens), (200, 20), "worker plus reviewer")
        self.assertGreaterEqual(done.duration, 0)
        self.assertIn("[plan] step 1/2 - general-purpose", [e.text for e in sink.of(NoticeEvent)])

    def test_a_retried_step_counts_attempts_and_tokens(self):
        runner = self.runner(used("v1"), used("FAIL\nadd tests"), used("v2"), used("PASS\ngood"))
        sink = RecordingSink()
        runner.sink = sink
        self.plan(runner, ("do it", "general-purpose"))
        [done] = sink.of(StepFinished)
        self.assertEqual((done.status, done.attempts, done.input_tokens), ("passed", 2, 400))
        self.assertEqual(len(sink.of(StepStarted)), 1)

    def test_failed_skipped_and_stopped_steps(self):
        runner = self.runner(used("a"), used("FAIL\nno"), used("b"), used("FAIL\nstill no"), answers=["s"])
        sink = RecordingSink()
        runner.sink = sink
        self.plan(runner, ("one", "general-purpose"))
        self.assertEqual([e.status for e in sink.of(StepFinished)], ["skipped"])
        runner = self.runner(used("a"), used("FAIL\nno"), used("b"), used("FAIL\nno"), interactive=False)
        sink = RecordingSink()
        runner.sink = sink
        self.plan(runner, ("one", "general-purpose"), ("two", "general-purpose"))
        finished = sink.of(StepFinished)
        self.assertEqual([e.status for e in finished], ["failed review", "stopped"])
        self.assertEqual(len(sink.of(StepStarted)), 1, "a stopped step never started")
        self.assertEqual(finished[1].attempts, 0)


class RoomTurnEventTests(RoomBase):
    def test_room_turns_are_events(self):
        runner = self.runner(used("NEXT: critic\nWhat breaks?"), used("The cache breaks."),
                             used("NEXT: helper\nFix it?"), used("Yes, a TTL."), used("END\nAgreed."))
        sink = RecordingSink()
        runner.sink = sink
        self.room(runner)
        events = step_events(sink)
        self.assertEqual([type(e) for e in events], [StepStarted, StepFinished] * 2)
        first, done, second, done2 = events
        self.assertEqual((first.kind, first.number, first.total, first.agent), ("room", 1, 12, "critic"))
        self.assertEqual((second.number, second.agent), (2, "helper"))
        self.assertEqual((done.status, done.attempts, done.summary), ("done", 1, "The cache breaks."))
        self.assertEqual(done.input_tokens, 100)
        self.assertEqual(done.run_id, first.run_id)

    def test_a_failed_turn_is_failed(self):
        from support.orchestration import Boom
        runner = self.runner(used("NEXT: helper\nGo."), used("END\nDone."))
        real = runner.make
        runner.make = lambda name, extra=(): Boom() if name == "helper" else real(name, extra)
        sink = RecordingSink()
        runner.sink = sink
        self.room(runner)
        [done] = sink.of(StepFinished)
        self.assertEqual(done.status, "failed")

    def test_a_turn_cut_by_the_budget_is_cut(self):
        runner = self.runner(used("NEXT: critic\nGo."), *[call("ls", {"path": "/"}, f"l{i}") for i in range(6)],
                             used("Summary."), interactive=False)
        runner.budget_size = 3
        sink = RecordingSink()
        runner.sink = sink
        self.room(runner)
        self.assertEqual([e.status for e in sink.of(StepFinished)], ["cut"])


class Recorded:
    """An agent that records the stream modes it was asked for."""

    def __init__(self, agent):
        self.agent, self.modes = agent, []

    def stream(self, payload, **options):
        self.modes.append(options.get("stream_mode"))
        return self.agent.stream(payload, **options)

    def get_state(self, config):
        return self.agent.get_state(config)


class SilentTurnTests(EngineTest):
    def test_silent_turns_ask_for_updates_only(self):
        for options in ({"quiet": True}, {"show": False}):
            with self.subTest(options=options):
                agent = Recorded(self.agent(AIMessage(content="Done.", id="a1")))
                run_turn(agent, "go", {"configurable": {"thread_id": "t"}}, RecordingSink(), None, **options)
                self.assertEqual(agent.modes, [["updates"]])

    def test_a_quiet_turn_still_shows_the_file_and_answer(self):
        from recording_ui import RecordingUI

        from deep_agents_demo.features.files.feature import files_feature
        from deep_agents_demo.persistence.chats import thread_id
        from deep_agents_demo.persistence.outputs import OutputStore
        (self.root / "plan.md").write_bytes(b"# Plan")
        files = files_feature(self.backend, OutputStore(self.root / "outputs"), "alice", chat_of=lambda: "parks")
        agent = Recorded(self.agent(call("send_file", {"path": "/plan.md"}, "s1"),
                                    AIMessage(content="Here it is."), features=[files]))
        ui = RecordingUI()
        run_turn(agent, "go", {"configurable": {"thread_id": thread_id("alice", "parks")}}, ui, quiet=True)
        self.assertEqual(len(ui.lines), 2, ui.lines)
        self.assertTrue(ui.lines[0].startswith("[file] plan.md  v1"), ui.lines)
        self.assertEqual(ui.lines[1], "Here it is.")
        self.assertEqual(agent.modes, [["updates"]])

    def test_a_failed_send_file_is_an_error(self):
        from deep_agents_demo.features.files.feature import files_feature
        from deep_agents_demo.persistence.chats import thread_id
        from deep_agents_demo.persistence.outputs import OutputStore
        files = files_feature(self.backend, OutputStore(self.root / "outputs"), "alice", chat_of=lambda: "parks")
        agent = self.agent(call("send_file", {"path": "/missing.md"}, "s1"), AIMessage(content="Sorry."),
                           features=[files])
        sink = RecordingSink()
        run_turn(agent, "go", {"configurable": {"thread_id": thread_id("alice", "parks")}}, sink, None)
        [end] = sink.of(ToolCallEnd)
        self.assertEqual(end.status, "error", end.result)
        self.assertTrue(end.summary.startswith("Can't read /missing.md"), end.summary)


class ChatModelTests(unittest.TestCase):
    def test_streamed_answers_report_usage(self):
        from deep_agents_demo.config import ChatSettings, Settings
        from deep_agents_demo.providers.chat import chat_model
        model = chat_model(Settings(chat=ChatSettings(api_key="unused", model="unused",
                                                        base_url="https://example.invalid/v1")))
        self.assertIs(model.stream_usage, True)


class SummaryTests(unittest.TestCase):
    def test_known_shapes(self):
        self.assertEqual(summarize_result("read_file", "     1\ta\n     2\tb\n     3\tc"), "3 lines")
        self.assertEqual(summarize_result("ls", "['/a.md', '/b.md']"), "2 entries")
        self.assertEqual(summarize_result("glob", "['/a.md']"), "1 entries")
        self.assertEqual(summarize_result("search_assets", json.dumps([{"id": 1}, {"id": 2}])), "2 results")
        self.assertEqual(summarize_result("send_file", json.dumps({"name": "a.md", "version": 2, "bytes": 4300})),
                         "v2 · 4.2 KB")

    def test_a_plan_a_swarm_and_a_room_say_how_they_went_not_their_json(self):
        steps = [{"task": "a", "status": "passed"}, {"task": "b", "status": "failed"}]
        self.assertEqual(summarize_result("run_plan", json.dumps({"goal": "g", "steps": steps})), "1 of 2 steps passed")
        tasks = [{"task": "a", "status": "done"}, {"task": "b", "status": "done"}]
        self.assertEqual(summarize_result("run_swarm", json.dumps({"goal": "g", "tasks": tasks, "error": ""})),
                         "2 of 2 tasks done")
        for turns, said in ((1, "1 turn"), (4, "4 turns")):
            self.assertEqual(summarize_result("start_room", json.dumps({"question": "q", "turns": turns})), said)
        self.assertEqual(summarize_result("run_plan", "The user stopped it."), "The user stopped it.")

    def test_first_line_otherwise(self):
        self.assertEqual(summarize_result("ls", "No files found"), "No files found")
        self.assertEqual(summarize_result("read_file", "Error: File '/x' not found\nmore"), "Error: File '/x' not found")
        self.assertEqual(summarize_result("other", "x" * 80 + "\nsecond"), "x" * 60)
        self.assertEqual(summarize_result("search_docs", "no matches"), "no matches")

    def test_failed_send_file_is_its_first_line(self):
        for text in ("Not sent: a.exe: this kind of file can't be delivered.", "Can't read /x.md: file_not_found."):
            with self.subTest(text=text):
                self.assertEqual(summarize_result("send_file", text + "\nmore"), text)

    def test_a_json_error_is_a_failure_and_shows_the_error(self):
        text = json.dumps({"question": "q", "participants": ["a", "b"],
                           "error": "no agent named 'a'; see list_agents (or /agents)"})
        self.assertTrue(_failed("start_room", text))
        self.assertEqual(summarize_result("start_room", text), "no agent named 'a'; see list_agents (or /agents)")
        self.assertFalse(_failed("start_room", json.dumps({"summary": "agreed", "error": ""})))

    def test_a_failed_command_is_an_error_with_its_exit_code(self):
        text = "Traceback (most recent call last):\n  File \"x.py\"\n[Command failed with exit code 1]"
        self.assertTrue(_failed("execute", text))
        self.assertEqual(summarize_result("execute", text), "exit 1 · Traceback (most recent call last):")

    def test_a_command_without_output_shows_only_its_exit_code(self):
        self.assertEqual(summarize_result("execute", "[Command failed with exit code 127]"), "exit 127")

    def test_a_successful_command_keeps_its_summary(self):
        text = "3 packages installed\n[Command succeeded with exit code 0]"
        self.assertFalse(_failed("execute", text))
        self.assertEqual(summarize_result("execute", text), "3 packages installed")

    def test_the_artifact_exit_code_decides_a_command(self):
        self.assertTrue(_failed("execute", "boom", exit_code=2))
        self.assertEqual(summarize_result("execute", "boom", exit_code=2), "exit 2 · boom")
        self.assertFalse(_failed("execute", "[Command failed with exit code 1]", exit_code=0))

    def test_a_failed_command_result_is_an_error_event(self):
        from langchain_core.messages import ToolMessage
        progress = _Progress("main")
        progress.calls["e1"] = (progress.main, "execute", {"command": "x"}, time.monotonic())
        events = []
        message = ToolMessage(content="ModuleNotFoundError: no module\n[Command failed with exit code 1]",
                              tool_call_id="e1", name="execute", artifact={"exit_code": 1})
        progress.message((), message, "main", events.append)
        [end] = events
        self.assertEqual((end.status, end.summary), ("error", "exit 1 · ModuleNotFoundError: no module"))

    def test_an_image_read_is_summarized_by_its_size(self):
        from langchain_core.messages import ToolMessage
        block = {"type": "image", "source_type": "base64", "data": "A" * 177920, "mime_type": "image/png"}
        self.assertEqual(summarize_result("read_file", "", media=block), "image · 130.3 KB")
        progress = _Progress("main")
        progress.calls["r1"] = (progress.main, "read_file", {}, time.monotonic())
        events = []
        progress.message((), ToolMessage(content=[block], tool_call_id="r1", name="read_file"), "main", events.append)
        [end] = events
        self.assertEqual((end.status, end.summary), ("ok", "image · 130.3 KB"))

    def test_an_image_without_data_is_just_image(self):
        self.assertEqual(summarize_result("read_file", "", media={"type": "image_url", "image_url": {"url": "x"}}),
                         "image")

    def test_the_last_exit_marker_decides_a_command(self):
        text = "[Command failed with exit code 1]\nok\n[Command succeeded with exit code 0]"
        self.assertFalse(_failed("execute", text))
        self.assertFalse(summarize_result("execute", text).startswith("exit"))
        self.assertEqual(summarize_result("execute", text), "[Command failed with exit code 1]")

    def test_a_negative_exit_code_is_a_failure(self):
        self.assertTrue(_failed("execute", "[Command failed with exit code -9]"))
        self.assertEqual(summarize_result("execute", "[Command failed with exit code -9]"), "exit -9")

    def test_a_known_exit_code_decides_alone(self):
        text = "Error handling demo\n[Command succeeded with exit code 0]"
        self.assertFalse(_failed("execute", text))
        self.assertEqual(summarize_result("execute", text), "Error handling demo")
        self.assertFalse(_failed("execute", '{"error": "none"}', exit_code=0))
        self.assertTrue(_failed("execute", "Error: boom"), "no exit code: the error heuristic still applies")

    def test_a_successful_command_result_is_ok_even_if_it_starts_with_error(self):
        from langchain_core.messages import ToolMessage
        progress = _Progress("main")
        progress.calls["e2"] = (progress.main, "execute", {"command": "x"}, time.monotonic())
        events = []
        message = ToolMessage(content="Error handling demo\n[Command succeeded with exit code 0]",
                              tool_call_id="e2", name="execute", artifact={"exit_code": 0})
        progress.message((), message, "main", events.append)
        [end] = events
        self.assertEqual((end.status, end.summary), ("ok", "Error handling demo"))

    def test_a_pdf_read_is_summarized_as_a_file(self):
        from langchain_core.messages import ToolMessage
        block = {"type": "file", "base64": "A" * 177920, "mime_type": "application/pdf"}
        self.assertEqual(summarize_result("read_file", "", media=block), "file (pdf) · 130.3 KB")
        self.assertEqual(summarize_result("read_file", "", media={"type": "file", "mime_type": "application/pdf"}),
                         "file (pdf)")
        self.assertEqual(summarize_result("read_file", "", media={"type": "file"}), "file")
        progress = _Progress("main")
        progress.calls["p1"] = (progress.main, "read_file", {}, time.monotonic())
        events = []
        progress.message((), ToolMessage(content_blocks=[block], tool_call_id="p1", name="read_file"), "main",
                         events.append)
        [end] = events
        self.assertEqual((end.status, end.summary), ("ok", "file (pdf) · 130.3 KB"))

    def test_a_rejection_shows_its_reason(self):
        reason = "Not shown to the user because it is invalid: agent 'x' already exists. Fix it."
        text = f"User rejected the tool call for `create_agent` with reason: {reason}"
        self.assertEqual(summarize_result("create_agent", text), reason[:60])


if __name__ == "__main__":
    unittest.main()
