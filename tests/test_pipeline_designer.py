"""The pipeline-designer built-in agent: its three specialist-only tools and the holder registry."""
import copy
import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from support.agents import SEEN, ToolRecordingModel as Model
from support.models import call

from deep_agents_demo.core.assembly import _assemble, build_agent, worker_factory
from deep_agents_demo.features.agents.registry import AgentRegistry
from deep_agents_demo.features.agents.builtins import BUILTIN_AGENTS
from deep_agents_demo.features.pipelines.designer import INTERNAL_AGENTS
from deep_agents_demo.features.pipelines.feature import pipelines_feature
from deep_agents_demo.features.pipelines.service import PipelineService
from deep_agents_demo.models.agents import AgentDefinition
from deep_agents_demo.persistence.versioned_store import PIPELINE_TABLES, VersionedStore
from deep_agents_demo.startup.workspace import SEED_DIR

TRIAGE = json.loads((Path(__file__).parent / "fixtures" / "pipelines" / "triage.json").read_text("utf-8"))
TOOLS = {"pipeline_submit", "pipeline_catalog", "pipeline_get"}


class DesignerTests(unittest.TestCase):
    def setUp(self):
        SEEN.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        shutil.copytree(SEED_DIR / "skills", self.root / "skills")
        self.store = VersionedStore(Path(self.tmp.name) / "p.sqlite", PIPELINE_TABLES)
        self.addCleanup(self.store.close)
        self.service = PipelineService(self.store, "alice", capabilities=frozenset({"model", "file_output"}))
        self.feature = pipelines_feature(self.service)

    def worker(self, responses, agents=()):
        model = Model(responses=[*responses, AIMessage(content="done")])
        make = worker_factory(model, InMemorySaver(), FilesystemBackend(root_dir=str(self.root), virtual_mode=True),
                              [self.feature], builtins=tuple(BUILTIN_AGENTS.values()), internal=tuple(INTERNAL_AGENTS.values()),
                              agents=agents)
        return make("pipeline-designer")

    def run_designer(self, responses, thread="t-1", agents=()):
        result = self.worker(responses, agents).invoke(
            {"messages": [("user", "design it")]}, config={"configurable": {"thread_id": thread}})
        return [m.content for m in result["messages"] if isinstance(m, ToolMessage)]

    def test_designer_has_only_its_tools(self):
        self.run_designer([])
        tools = next(names for kind, names in SEEN if kind == "tools")
        self.assertEqual(set(tools), TOOLS)

    def test_designer_not_in_task_list(self):
        from unittest.mock import patch
        main = Model(responses=[AIMessage(content="x")])
        backend = FilesystemBackend(root_dir=str(self.root), virtual_mode=True)
        mine = AgentDefinition("pipeline-designer", "mine", "p", source="agents/x.md")
        for agents in ([], [mine]):
            with patch("deep_agents_demo.core.assembly.create_deep_agent") as create:
                build_agent(main, InMemorySaver(), backend, [self.feature], agents=agents,
                            internal=tuple(INTERNAL_AGENTS.values()))
            names = [s["name"] for s in create.call_args.kwargs["subagents"]]
            self.assertEqual(names.count("pipeline-designer"), len(agents))  # only the user's own
        registry = AgentRegistry.load([], set())
        self.assertNotIn("pipeline-designer", [a.name for a in registry.agents()])

    def test_submit_outside_design_thread_is_refused(self):
        [reply] = self.run_designer([call("pipeline_submit", {"definition": TRIAGE}, "c1")])
        self.assertEqual(reply, "pipeline_submit works only inside /pipeline create or edit")

    def test_holders_are_per_thread(self):
        with self.service.open_design("a") as a, self.service.open_design("b") as b:
            self.run_designer([call("pipeline_submit", {"definition": TRIAGE}, "c1")], thread="a")
            self.assertEqual(a.candidate, TRIAGE)
            self.assertEqual(a.submissions, 1)
            self.assertIsNone(b.candidate)
            self.assertEqual(b.submissions, 0)
        with self.service.open_design("a") as again:
            self.assertIsNone(again.candidate)

    def test_holder_is_removed_on_exit_and_threadsafe_registry(self):
        with self.service.open_design("x"):
            pass
        [reply] = self.run_designer([call("pipeline_submit", {"definition": TRIAGE}, "c1")], thread="x")
        self.assertIn("works only inside", reply)
        errors = []

        def open_many(n):
            try:
                for i in range(50):
                    with self.service.open_design(f"{n}-{i}"):
                        pass
            except Exception as error:  # pragma: no cover
                errors.append(error)
        threads = [threading.Thread(target=open_many, args=(n,)) for n in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(errors, [])

    def test_submit_valid_and_invalid(self):
        bad = copy.deepcopy(TRIAGE)
        bad["control"]["start"] = "nope"
        with self.service.open_design("t-1") as holder:
            replies = self.run_designer([call("pipeline_submit", {"definition": bad}, "c1")])
            self.assertNotEqual(replies[0], "accepted")
            self.assertTrue(holder.diagnostics)
            self.assertIsNone(holder.candidate)
            self.assertIn("[", replies[0])
            self.run_designer([call("pipeline_submit", {"definition": TRIAGE}, "c2")])
            self.assertEqual(holder.candidate, TRIAGE)
            self.assertEqual(holder.diagnostics, [])
            self.assertEqual(holder.submissions, 2)
            self.run_designer([call("pipeline_submit", {"definition": bad}, "c3")])
            self.assertIsNone(holder.candidate)  # a refused submission clears the candidate

    def test_submit_accepts_a_json_string_and_refuses_other_types(self):
        from deep_agents_demo.features.pipelines.definition import Diagnostic
        with self.service.open_design("t-1") as holder:
            self.run_designer([call("pipeline_submit", {"definition": json.dumps(TRIAGE)}, "c1")])
            self.assertEqual(holder.candidate, TRIAGE)
            for n, bad in enumerate(("not json {", [1, 2])):
                [reply] = self.run_designer([call("pipeline_submit", {"definition": bad}, f"d{n}")])
                self.assertRegex(reply, r"\[(invalid_json|invalid_type)\]")
                self.assertIsNone(holder.candidate)
                self.assertTrue(all(isinstance(d, Diagnostic) for d in holder.diagnostics))

    def test_fourth_submission_is_refused_and_changes_nothing(self):
        bad = copy.deepcopy(TRIAGE)
        bad["control"]["start"] = "nope"
        with self.service.open_design("t-1") as holder:
            replies = self.run_designer([call("pipeline_submit", {"definition": bad}, "a1"),
                                         call("pipeline_submit", {"definition": bad}, "a2"),
                                         call("pipeline_submit", {"definition": TRIAGE}, "a3"),
                                         call("pipeline_submit", {"definition": bad}, "a4")])
            self.assertEqual(replies[2], "accepted")
            self.assertIn("Submission limit reached (3)", replies[3])
            self.assertEqual(holder.submissions, 3)
            self.assertEqual(holder.candidate, TRIAGE)

    def test_parallel_submissions_cannot_exceed_the_cap(self):
        with self.service.open_design("t-1") as holder:
            replies = self.run_designer([AIMessage(content="", tool_calls=[
                {"name": "pipeline_submit", "args": {"definition": TRIAGE}, "id": f"p{i}"} for i in range(8)])])
            self.assertEqual(holder.submissions, 3)
            self.assertEqual(sum(r == "accepted" for r in replies), 3)
            self.assertEqual(sum("limit reached" in r for r in replies), 5)

    def test_holder_removed_after_an_error_and_duplicate_thread_raises(self):
        with self.assertRaises(RuntimeError):
            with self.service.open_design("e"):
                raise RuntimeError("boom")
        with self.service.open_design("e"):
            with self.assertRaises(ValueError):
                with self.service.open_design("e"):
                    pass

    def test_catalog(self):
        full, one, bad = self.run_designer([call("pipeline_catalog", {}, "c1"),
                                            call("pipeline_catalog", {"op": "llm.classify@1"}, "c2"),
                                            call("pipeline_catalog", {"op": "nope@1"}, "c3")])
        self.assertIn("llm.classify@1", full)
        self.assertIn("file.read_text@1", full)
        self.assertIn("### llm.classify@1", one)
        self.assertNotIn("file.read_text@1", one)
        self.assertIn("nope@1", bad)
        self.assertIn("Unknown op", bad)

    def test_get(self):
        candidate = self.service.prepare("triage", TRIAGE, edit=False)
        self.service.save(candidate)
        got, missing = self.run_designer([call("pipeline_get", {"name": "triage"}, "c1"),
                                          call("pipeline_get", {"name": "nope"}, "c2")])
        self.assertEqual(json.loads(got), TRIAGE)
        self.assertIn("No pipeline named nope", missing)
        [bad_rev] = self.run_designer([call("pipeline_get", {"name": "triage", "revision": 9}, "c4")])
        self.assertIn("No revision 9 of triage", bad_rev)
        self.service.delete("triage")
        [gone] = self.run_designer([call("pipeline_get", {"name": "triage"}, "c3")])
        self.assertIn("deleted", gone)

    def test_chat_agent_and_runners_cannot_reach_the_designer(self):
        backend = FilesystemBackend(root_dir=str(self.root), virtual_mode=True)
        worker_model = Model(responses=[call("pipeline_get", {"name": "x"}, "w1"), AIMessage(content="WORKER RAN")])
        make = worker_factory(worker_model, InMemorySaver(), backend, [self.feature],
                              builtins=tuple(BUILTIN_AGENTS.values()), internal=tuple(INTERNAL_AGENTS.values()))
        self.assertNotIn("pipeline-designer", make.names)
        self.assertNotIn("pipeline-designer", make.read_only)
        self.assertIsNotNone(make("pipeline-designer"))  # the pipelines command can still build it
        main = Model(responses=[call("task", {"description": "go", "subagent_type": "pipeline-designer"}, "k1"),
                                AIMessage(content="ok")])
        agent = build_agent(main, InMemorySaver(), backend, [self.feature],
                            internal=tuple(INTERNAL_AGENTS.values()), newest_workers=lambda: make)
        result = agent.invoke({"messages": [("user", "x")]}, {"configurable": {"thread_id": "chat"}})
        reply = next(m.content for m in result["messages"] if isinstance(m, ToolMessage))
        self.assertNotIn("WORKER RAN", reply)
        self.assertIn("pipeline-designer", reply)  # Deep Agents' unknown-agent error
        from deep_agents_demo.features.orchestration.runner import Runner
        self.assertFalse(Runner._exists(type("R", (), {"make": make})(), "pipeline-designer"))

    def test_replaced_designer_gets_no_tools(self):
        mine = AgentDefinition("pipeline-designer", "mine", "You are mine.", source="agents/pipeline-designer.md")
        self.run_designer([], agents=[mine])
        tools = next(names for kind, names in SEEN if kind == "tools")
        self.assertFalse(TOOLS & set(tools))

    def test_prompt_swaps_the_json_contract_for_the_tool(self):
        prompt = INTERNAL_AGENTS["pipeline-designer"].prompt
        self.assertIn("pipeline_submit", prompt)
        self.assertNotIn("Reply with exactly one JSON object", prompt)
        self.assertNotIn("The reply is one JSON object", prompt)
        self.assertNotIn("/pipeline check --from FILE.json", prompt)
        self.assertIn("Never paste the JSON as text", prompt)
        self.assertIn("### llm.classify@1", prompt)  # the guide is in it
        self.assertEqual(INTERNAL_AGENTS["pipeline-designer"].source, "built-in")
        self.assertEqual(set(INTERNAL_AGENTS["pipeline-designer"].tools), TOOLS)


if __name__ == "__main__":
    unittest.main()
