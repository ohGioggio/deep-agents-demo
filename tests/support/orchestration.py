"""The base cases of the worker, plan, room and swarm tests."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from recording_ui import Approver, RecordingUI
from streaming_model import SEEN as STREAMED, StreamingModel
from support.agents import ALL_AGENT, SEEN, ToolRecordingModel, agent_from
from support.models import reply

from deep_agents_demo.core.assembly import worker_factory
from deep_agents_demo.features.agents.builtins import BUILTIN_AGENTS
from deep_agents_demo.features.orchestration.swarms import SwarmRunner
from deep_agents_demo.startup.workspace import SEED_DIR
from deep_agents_demo.ui.cli.repl import stream_turn


class SeededWorkspace(unittest.TestCase):
    def setUp(self):
        SEEN.clear()
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        shutil.copytree(SEED_DIR / "skills", self.root / "skills")

    def backend(self):
        return FilesystemBackend(root_dir=str(self.root), virtual_mode=True)


BUILTINS = tuple(BUILTIN_AGENTS.values())  # what the composition root passes
CRITIC_FILE = "---\nname: critic\ndescription: Finds weaknesses.\ntools: Read, Grep, Glob\n---\nYou are a critic.\n"


class RunnerBase(SeededWorkspace):
    def runner(self, *responses, features=(), answers=(), approvals=(), interactive=True, agents=()):
        from deep_agents_demo.features.orchestration.plans import PlanRunner
        model = ToolRecordingModel(responses=[*responses, reply("UNEXPECTED EXTRA CALL")])
        make = worker_factory(model, InMemorySaver(), self.backend(), features, builtins=BUILTINS, agents=agents)
        approve = iter(approvals)
        ui = RecordingUI(answers)
        self.said = ui.lines
        approver = Approver(ask=lambda _: next(approve), say=lambda *_: None)
        return PlanRunner(make, approver, ui, ui, thread="t", max_attempts=2, interactive=interactive)

    def plan(self, runner, *tasks, goal="g"):
        return runner.run({"type": "run_plan", "goal": goal,
                           "steps": [{"task": t, "agent": a} for t, a in tasks]})

    def statuses(self, outcome):
        return [s["status"] for s in outcome["steps"]]

    def inputs(self):
        """The human message each model call started from (worker or reviewer)."""
        return [next(str(m.content) for m in msgs if m.type == "human")
                for kind, msgs in SEEN if kind == "messages"]


class Boom:
    """A graph whose run fails, like a provider error."""

    def stream(self, *args, **kwargs):
        raise RuntimeError("provider down")


CRITIC = "---\nname: critic\ndescription: Finds weaknesses.\ntools: Read, Grep, Glob\n---\nYou are a critic.\n"


class RoomBase(SeededWorkspace):
    def runner(self, *responses, answers=(), approvals=(), interactive=True, max_turns=12,
               features=(), transcripts=None, recent_turns=3, opening_round=False, room_format="moderated",
               extra_agents=(), model=None, max_parallel=1):
        from deep_agents_demo.features.orchestration.rooms import RoomRunner
        if model is None:
            model = ToolRecordingModel(responses=[*responses, reply("UNEXPECTED EXTRA CALL")])
        make = worker_factory(model, InMemorySaver(), self.backend(), features, builtins=BUILTINS,
                              agents=[agent_from(CRITIC), agent_from(ALL_AGENT),
                                      *(agent_from(text) for text in extra_agents)])
        approve = iter(approvals)
        ui = RecordingUI(answers)
        self.said, self.asked = ui.lines, ui.asked
        return RoomRunner(make, Approver(ask=lambda _: next(approve), say=lambda *_: None), ui, ui,
                          thread="t", max_turns=max_turns, interactive=interactive, transcripts=transcripts,
                          recent_turns=recent_turns, opening_round=opening_round, format=room_format,
                          describe=lambda name: {"critic": "Finds weaknesses.", "helper": "Helps."}.get(name, ""),
                          max_parallel=max_parallel)

    def room(self, runner, question="Ship it?", participants=("critic", "helper")):
        return runner.run({"type": "start_room", "question": question,
                           "participants": list(participants)})

    def inputs(self):
        """The newest human message of each model call (a participant's thread keeps its history)."""
        return [next(str(m.content) for m in reversed(msgs) if m.type == "human")
                for kind, msgs in SEEN if kind == "messages"]


class InterruptingGraph:
    """A graph whose run is stopped by a second Ctrl+C."""

    def stream(self, *args, **kwargs):
        raise KeyboardInterrupt


CONCURRENCY = {"running": 0, "peak": 0}


def request(*tasks, goal="g", merge_with=None):
    body = {"type": "run_swarm", "goal": goal, "tasks": [t if isinstance(t, dict) else {"task": t} for t in tasks]}
    if merge_with:
        body["merge_with"] = merge_with
    return body


class SwarmBase(unittest.TestCase):
    def setUp(self):
        STREAMED.clear()
        CONCURRENCY.update(running=0, peak=0)
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        shutil.copytree(SEED_DIR / "skills", self.root / "skills")

    def backend(self):
        return FilesystemBackend(root_dir=str(self.root), virtual_mode=True)

    def make(self, *responses, model=None, features=(), agents=(ALL_AGENT,)):
        model = model or StreamingModel(responses=list(responses) or [AIMessage(content="done")])
        return worker_factory(model, InMemorySaver(), self.backend(), features, builtins=BUILTINS,
                              agents=[agent_from(text) for text in agents])

    def swarm(self, make, *, answers=(), sink=None, **options):
        ui = RecordingUI(answers)
        options.setdefault("thread", "t")
        runner = SwarmRunner(make, Approver(), ui, sink or ui, **options)
        return runner, ui


class WorkerBase(SeededWorkspace):
    """What WorkerTests and the tests that borrow from it share."""

    def make(self, *responses, features=(), agents=(), **options):
        model = ToolRecordingModel(responses=[*responses, AIMessage(content="worker done")])
        return worker_factory(model, InMemorySaver(), self.backend(), features, builtins=BUILTINS, agents=agents, **options)

    def run_worker(self, graph, approver=None):
        with patch("builtins.print"):
            stream_turn(graph, "do the job", {"configurable": {"thread_id": "w"}},
                        approver=approver or Approver(interactive=False))
