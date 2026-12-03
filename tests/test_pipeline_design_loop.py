"""design(): runs the pipeline-designer for one request and returns a Candidate."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_agents import SEEN, Model, call

from deep_agents_demo.core.assembly import worker_factory
from deep_agents_demo.core.turns import run_turn
from deep_agents_demo.features.agents.builtins import BUILTIN_AGENTS
from deep_agents_demo.features.agents.registry import AgentRegistry
from deep_agents_demo.features.pipelines.design_loop import REFUSED_REPLACED, DesignRefused, design
from deep_agents_demo.features.pipelines.designer import INTERNAL_AGENTS
from deep_agents_demo.features.pipelines.feature import pipelines_feature
from deep_agents_demo.features.pipelines.service import PipelineService
from deep_agents_demo.models.agents import AgentDefinition
from deep_agents_demo.persistence.versioned_store import PIPELINE_TABLES, RevisionConflict, VersionedStore
from deep_agents_demo.startup.workspace import SEED_DIR

TRIAGE = json.loads((Path(__file__).parent / "fixtures" / "pipelines" / "triage.json").read_text("utf-8"))
BAD = copy.deepcopy(TRIAGE)
BAD["control"]["start"] = "nope"


def submit(definition, call_id):
    return call("pipeline_submit", {"definition": definition}, call_id)


def say(text):
    return AIMessage(content=text)


class DesignLoopTests(unittest.TestCase):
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

    def make(self, responses):
        self.model = Model(responses=list(responses))
        return worker_factory(self.model, InMemorySaver(),
                              FilesystemBackend(root_dir=str(self.root), virtual_mode=True), [self.feature],
                              builtins=tuple(BUILTIN_AGENTS.values()), internal=tuple(INTERNAL_AGENTS.values()))

    def design(self, responses, **kwargs):
        args = dict(chat_thread="chat-1", name="triage", request="triage my mail", base=None,
                    agents=AgentRegistry({}, []))
        args.update(kwargs)
        return design(self.service, self.make(responses), **args)

    def user_messages(self):
        return [str(m.content) for kind, ms in SEEN if kind == "messages" for m in ms if m.type == "human"]

    def test_valid_on_the_first_submission(self):
        result = self.design([submit(TRIAGE, "c1"), say("accepted")])
        self.assertEqual(result.rounds, 1)
        self.assertEqual(result.candidate.raw, TRIAGE)
        self.assertIsNone(result.candidate.base_revision)
        self.assertEqual(result.candidate.name, "triage")
        self.assertEqual(result.diagnostics, [])

    def test_invalid_then_valid_within_one_turn(self):
        result = self.design([submit(BAD, "c1"), submit(TRIAGE, "c2"), say("accepted")])
        self.assertEqual(result.rounds, 2)
        self.assertEqual(result.candidate.raw, TRIAGE)

    def test_three_invalid_then_the_cap(self):
        result = self.design([submit(BAD, "c1"), submit(BAD, "c2"), submit(BAD, "c3"), say("I give up")])
        self.assertIsNone(result.candidate)
        self.assertEqual(result.rounds, 3)
        self.assertTrue(result.diagnostics)

    def test_designer_without_submission_ends_cleanly(self):
        result = self.design([say("Here is my plan"), say("Still prose")])
        self.assertIsNone(result.candidate)
        self.assertEqual(result.rounds, 0)
        nudges = [m for m in self.user_messages() if "You did not call pipeline_submit" in m]
        self.assertTrue(nudges)

    def test_nudge_can_lead_to_a_submission(self):
        result = self.design([say("prose"), submit(TRIAGE, "c1"), say("accepted")])
        self.assertEqual(result.candidate.raw, TRIAGE)

    def test_first_message_for_a_create(self):
        self.design([submit(TRIAGE, "c1"), say("accepted")])
        first = self.user_messages()[0]
        self.assertIn("triage", first)
        self.assertIn("triage my mail", first)
        self.assertNotIn("You are editing", first)

    def test_edit_message_and_base_revision(self):
        revision = self.service.save(self.service.prepare("triage", TRIAGE, edit=False))
        base = self.service.get("triage")[:2]
        result = self.design([submit(TRIAGE, "c1"), say("accepted")], base=base)
        first = self.user_messages()[0]
        self.assertIn(f"You are editing revision {revision}; current definition:", first)
        self.assertEqual(result.candidate.base_revision, revision)

    def test_designer_edit_conflicts_if_changed_meanwhile(self):
        self.service.save(self.service.prepare("triage", TRIAGE, edit=False))
        base = self.service.get("triage")[:2]
        result = self.design([submit(TRIAGE, "c1"), say("accepted")], base=base)
        self.service.save(self.service.prepare("triage", TRIAGE, edit=True))  # someone else saves
        with self.assertRaises(RevisionConflict):
            self.service.save(result.candidate)

    def test_replaced_designer_is_refused(self):
        mine = AgentDefinition("pipeline-designer", "mine", "p", source="agents/x.md")
        registry = AgentRegistry({"pipeline-designer": mine}, [])
        with self.assertRaises(DesignRefused) as caught:
            self.design([say("x")], agents=registry)
        self.assertEqual(str(caught.exception), "your agent 'pipeline-designer' replaces the built-in one; "
                                                "rename it to use /pipeline create")
        self.assertEqual(REFUSED_REPLACED, str(caught.exception))

    def test_builtin_source_is_not_refused(self):
        registry = AgentRegistry({"pipeline-designer": INTERNAL_AGENTS["pipeline-designer"]}, [])
        result = self.design([submit(TRIAGE, "c1"), say("ok")], agents=registry)
        self.assertIsNotNone(result.candidate)

    def test_agents_are_required(self):
        with self.assertRaises(TypeError):
            design(self.service, self.make([say("x")]), chat_thread="c", name="triage", request="r", base=None)

    def test_a_candidate_survives_a_failing_turn(self):
        real = run_turn
        calls = []

        def flaky(worker, text, config, sink, **kw):
            real(worker, text, config, sink, **kw)
            calls.append(text)
            raise RuntimeError("recursion limit")
        with patch("deep_agents_demo.features.pipelines.design_loop.run_turn", side_effect=flaky):
            result = self.design([submit(TRIAGE, "c1"), say("accepted")])
        self.assertEqual(result.candidate.raw, TRIAGE)
        self.assertIn("recursion limit", result.note)
        self.assertEqual(len(calls), 1)

    def test_a_failing_turn_without_a_candidate_still_raises(self):
        with patch("deep_agents_demo.features.pipelines.design_loop.run_turn", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                self.design([say("x")])

    def test_a_keyboard_interrupt_is_not_swallowed(self):
        with patch("deep_agents_demo.features.pipelines.design_loop.run_turn", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.design([say("x")])

    def test_the_preview_says_when_the_pipeline_changed_meanwhile(self):
        self.service.save(self.service.prepare("triage", TRIAGE, edit=False))
        base = self.service.get("triage")[:2]
        real = run_turn

        def meanwhile(worker, text, config, sink, **kw):
            real(worker, text, config, sink, **kw)
            self.service.save(self.service.prepare("triage", TRIAGE, edit=True))
        with patch("deep_agents_demo.features.pipelines.design_loop.run_turn", side_effect=meanwhile):
            result = self.design([submit(TRIAGE, "c1"), say("accepted")], base=base)
        self.assertIn("Note: triage changed to revision 2 while the designer worked; saving will conflict.",
                      result.candidate.request.summary)
        self.assertEqual(result.candidate.base_revision, 1)
        with self.assertRaises(RevisionConflict):
            self.service.save(result.candidate)

    def test_events_reach_a_passed_sink(self):
        events = []
        self.design([submit(TRIAGE, "c1"), say("accepted")], sink=SimpleNamespace(emit=events.append))
        self.assertTrue(events)

    def test_thread_name_format(self):
        result = self.design([submit(TRIAGE, "c1"), say("ok")])
        self.assertRegex(result.thread, r"^chat-1:pipeline:design-[0-9a-f]{8}$")

    def test_holder_removed_afterwards_even_on_error(self):
        threads = []
        real = self.service.open_design

        def spy(thread_id):
            threads.append(thread_id)
            return real(thread_id)
        with patch.object(self.service, "open_design", side_effect=spy):
            result = self.design([submit(TRIAGE, "c1"), say("ok")])
            self.assertEqual(threads, [result.thread])
            self.assertIsNone(self.service.design_holder(result.thread))
            with patch("deep_agents_demo.features.pipelines.design_loop.run_turn", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    self.design([say("x")])
            self.assertEqual(len(threads), 2)
            self.assertIsNone(self.service.design_holder(threads[1]))


if __name__ == "__main__":
    unittest.main()
