"""The pipelines service, the readable view, and the runtime wiring."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import empty_checkpoint
from support.agents import ToolRecordingModel as Model

from deep_agents_demo.config import ChatSettings, MemorySettings, Paths, Settings
from deep_agents_demo.features.pipelines.runner import PipelineRunner
from deep_agents_demo.features.pipelines.service import PipelineService
from deep_agents_demo.features.pipelines.view import describe
from deep_agents_demo.persistence.chats import thread_id
from deep_agents_demo.persistence.versioned_store import PIPELINE_TABLES, RevisionConflict, VersionedStore
from deep_agents_demo.startup import runtime as runtime_module
from deep_agents_demo.startup.resources import Resources
from deep_agents_demo.startup.runtime import build_runtime
from deep_agents_demo.startup.workspace import prepare_workspace

TRIAGE = json.loads((Path(__file__).parent / "fixtures" / "pipelines" / "triage.json").read_text("utf-8"))


def edited(description):
    raw = copy.deepcopy(TRIAGE)
    raw["description"] = description
    return raw


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "pipelines.sqlite"
        self.store = VersionedStore(self.path, PIPELINE_TABLES)
        self.addCleanup(lambda: self.store.close())
        self.svc = PipelineService(self.store, "alice")

    def test_check_counts_and_never_saves(self):
        result = self.svc.check(TRIAGE)
        self.assertEqual((result.diagnostics, result.nodes, result.routes, result.model, result.effects),
                         ([], 12, 3, 5, 4))
        self.assertEqual(self.svc.list(), [])

    def test_check_uses_the_service_capabilities(self):
        svc = PipelineService(self.store, "alice", capabilities=frozenset({"model"}))
        self.assertIn("capability_unavailable", [d.code for d in svc.check(TRIAGE).diagnostics])

    def test_check_bad_definition_has_diagnostics_and_zero_counts(self):
        result = self.svc.check("{")
        self.assertEqual(result.diagnostics[0].code, "invalid_json")
        self.assertEqual((result.nodes, result.routes, result.model, result.effects), (0, 0, 0, 0))

    def test_create_list_get_history_across_reopen(self):
        c = self.svc.prepare("triage", TRIAGE, edit=False)
        self.assertEqual(c.diagnostics, [])
        self.assertEqual((c.request.title, c.request.diff, c.request.errors), ("pipeline create", "", ()))
        self.assertEqual(self.svc.save(c), 1)
        edit = self.svc.prepare("triage", edited("Second"), edit=True)
        self.assertEqual(edit.request.title, "pipeline edit")
        self.assertIn("--- revision 1", edit.request.diff)
        self.assertIn("+++ candidate", edit.request.diff)
        self.assertEqual(self.svc.save(edit), 2)
        self.store.close()
        self.store = VersionedStore(self.path, PIPELINE_TABLES)
        svc = PipelineService(self.store, "alice")
        self.assertEqual(svc.list(), [("triage", 2, "Second")])
        self.assertEqual(svc.get("triage")[:1] + (svc.get("triage")[2],), (2, False))
        revision, raw, retired = svc.get("triage", 1)
        self.assertEqual((revision, raw["description"], retired), (1, TRIAGE["description"], False))
        with self.assertRaises(KeyError):
            svc.get("nothing")

    def test_a_json_text_is_accepted(self):
        c = self.svc.prepare("triage", json.dumps(TRIAGE), edit=False)
        self.assertEqual(self.svc.save(c), 1)

    def test_approving_a_stale_edit_conflicts(self):
        self.svc.save(self.svc.prepare("triage", TRIAGE, edit=False))
        c1 = self.svc.prepare("triage", edited("A"), edit=True)
        self.svc.save(self.svc.prepare("triage", edited("B"), edit=True))
        with self.assertRaises(RevisionConflict):
            self.svc.save(c1)

    def test_creating_over_an_existing_name_conflicts(self):
        c = self.svc.prepare("triage", TRIAGE, edit=False)
        other = self.svc.prepare("triage", TRIAGE, edit=False)
        self.svc.save(other)
        with self.assertRaises(RevisionConflict):
            self.svc.save(c)

    def test_a_taken_name_is_refused_before_the_preview(self):
        self.svc.save(self.svc.prepare("triage", TRIAGE, edit=False))
        with self.assertRaisesRegex(ValueError, "a pipeline named triage already exists; use /pipeline edit"):
            self.svc.prepare("triage", TRIAGE, edit=False)
        self.svc.delete("triage")
        with self.assertRaisesRegex(ValueError, "triage was used by a deleted pipeline; pick another name"):
            self.svc.prepare("triage", TRIAGE, edit=False)

    def test_edit_errors_are_readable(self):
        with self.assertRaisesRegex(KeyError, r"No pipeline named nope \(see /pipeline list\)"):
            self.svc.prepare("nope", TRIAGE, edit=True)
        self.svc.save(self.svc.prepare("triage", TRIAGE, edit=False))
        self.svc.delete("triage")
        with self.assertRaisesRegex(KeyError, "triage was deleted; its history is kept but it can't be edited"):
            self.svc.prepare("triage", TRIAGE, edit=True)

    def test_invalid_candidate_has_errors_and_cannot_be_saved(self):
        bad = copy.deepcopy(TRIAGE)
        bad["nodes"][0]["op"] = "nope@1"
        c = self.svc.prepare("triage", bad, edit=False)
        self.assertTrue(c.diagnostics)
        self.assertTrue(c.request.errors)
        with self.assertRaises(ValueError):
            self.svc.save(c)
        text = self.svc.prepare("triage", "{not json", edit=False)
        self.assertTrue(text.request.errors)
        self.assertIn("not valid JSON", text.request.errors[0])
        self.assertTrue(text.request.errors[0].endswith("[invalid_json]"), text.request.errors[0])

        with self.assertRaises(ValueError):
            self.svc.save(text)
        self.assertEqual(self.svc.list(), [])

    def test_format_diagnostic_shows_hint_and_code(self):
        from deep_agents_demo.features.pipelines.definition import Diagnostic
        from deep_agents_demo.features.pipelines.service import format_diagnostic
        self.assertEqual(format_diagnostic(Diagnostic("cycle", "a.b", "bad", "fix it")), "a.b: bad (fix it) [cycle]")
        self.assertEqual(format_diagnostic(Diagnostic("cycle", "", "bad")), "$: bad [cycle]")

    def test_bad_name(self):
        for name in ("Triage", "a_b", "a" * 49, "", "-a", "abc\n", "abc\r"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, r"\[a-z0-9\]\[a-z0-9-\]\{0,47\}"):
                self.svc.prepare(name, TRIAGE, edit=False)
        self.svc.prepare("a" * 48, TRIAGE, edit=False)

    def test_delete_retires_and_lists_without_it(self):
        self.svc.save(self.svc.prepare("triage", TRIAGE, edit=False))
        self.assertEqual(self.svc.delete("triage"), 2)
        self.assertEqual(self.svc.list(), [])
        self.assertEqual(self.svc.get("triage")[0::2], (2, True))
        with self.assertRaises(KeyError):
            self.svc.delete("triage")
        with self.assertRaises(KeyError):
            self.svc.delete("unknown")
        with self.assertRaises(KeyError):
            self.svc.prepare("triage", TRIAGE, edit=True)

    def test_other_user_cannot_see(self):
        self.svc.save(self.svc.prepare("triage", TRIAGE, edit=False))
        other = PipelineService(self.store, "bob")
        self.assertEqual(other.list(), [])
        with self.assertRaises(KeyError):
            other.get("triage")
        with self.assertRaises(KeyError):
            other.prepare("triage", TRIAGE, edit=True)

    def test_describe_triage(self):
        text = describe(TRIAGE)
        self.assertIn("after all of summary, keywords, classify -> route", text)
        self.assertIn("classify  llm.classify@1  [model]", text)
        self.assertIn("deliver  file.deliver@1  [effect]", text)
        self.assertIn("read -> summary, keywords, classify", text)
        self.assertIn("file: file, required", text)
        self.assertIn("min_confidence: number, default 0.6", text)
        self.assertIn("otherwise -> normal_answer", text)
        self.assertLess(text.index("  read  "), text.index("  classify  "))
        self.assertLess(text.index("  classify  "), text.index("  route  "))
        self.assertLess(text.index("  route  "), text.index("  report  "))


class WiringTests(unittest.TestCase):
    def test_runtime_wiring(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        settings = Settings(
            chat=ChatSettings(api_key="unused", model="unused", base_url=None),
            memory=MemorySettings(enabled=False), rag_enabled=False,
            paths=Paths(data=root / "data", workspace=root / "ws", checkpoints=root / "data" / "checkpoints.sqlite"))
        prepare_workspace(settings)
        with patch.object(runtime_module, "chat_model", return_value=Model(responses=[AIMessage(content="hi")])), \
                Resources.open(settings) as resources:
            runtime = build_runtime(resources, "alice", chat="c1")
            self.assertIsInstance(runtime.pipelines, PipelineService)
            sink = object()
            runner = runtime.pipeline_runner(sink)
            self.assertIsInstance(runner, PipelineRunner)
            self.assertEqual((runner.user, runner.chat, runner.chat_thread, runner.sink),
                             ("alice", "c1", thread_id("alice", "c1"), sink))
            runtime.scope.chat = "c2"   # a /switch after the runner was made does not move it
            self.assertEqual(runner.chat, "c1")
            self.assertEqual(runtime.pipeline_runner(sink).chat, "c2")
            ctx = runner.context("r1", "n1")
            self.assertEqual((ctx.chat, ctx.run_id, ctx.node_id), ("c1", "r1", "n1"))
            runtime.scope.chat = "c1"

            resources.pipeline_runs.create("alice", "c1", "r1", "p", 1, "{}", {}, 1, "h")
            main = thread_id("alice", "c1")
            for thread in (main, f"{main}:pipeline:r1:node"):
                config = {"configurable": {"thread_id": thread, "checkpoint_ns": ""}}
                resources.checkpointer.put(config, empty_checkpoint(),
                                           {"source": "input", "step": -1, "parents": {}}, {})
            runtime.chats.rename("c1", "c3")
            self.assertEqual(resources.pipeline_runs.list("alice", "c1"), [])
            self.assertEqual([r.id for r in resources.pipeline_runs.list("alice", "c3")], ["r1"])
            threads = sorted(t for (t,) in resources.checkpointer.conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints").fetchall())
            new = thread_id("alice", "c3")
            self.assertEqual(threads, sorted([new, f"{new}:pipeline:r1:node"]))
            runtime.chats.delete("c3")
            self.assertEqual(resources.pipeline_runs.list("alice", "c3"), [])
            left = resources.checkpointer.conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
            self.assertEqual(left, [])


if __name__ == "__main__":
    unittest.main()
