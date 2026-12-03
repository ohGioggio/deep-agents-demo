"""/pipeline create|edit NAME -- ...: the designer through the real REPL, with a scripted model."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage
from test_agents import SEEN, Model, call

from deep_agents_demo.config import ChatSettings, MemorySettings, Paths, Settings
from deep_agents_demo.features.pipelines.design_loop import REFUSED_REPLACED
from deep_agents_demo.persistence.runs import RunStore
from deep_agents_demo.startup import runtime as runtime_module
from deep_agents_demo.startup.workspace import prepare_workspace
from deep_agents_demo.ui.cli import repl

TRIAGE = json.loads((Path(__file__).parent / "fixtures" / "pipelines" / "triage.json").read_text("utf-8"))
BAD = json.loads(json.dumps(TRIAGE))
BAD["control"]["start"] = "nope"


def submit(definition, call_id):
    return call("pipeline_submit", {"definition": definition}, call_id)


def say(text):
    return AIMessage(content=text)


class DesignCliTests(unittest.TestCase):
    def setUp(self):
        SEEN.clear()
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = Settings(
            chat=ChatSettings(api_key="unused", model="unused", base_url=None),
            memory=MemorySettings(enabled=False), rag_enabled=False,
            paths=Paths(data=self.root / "data", workspace=self.root / "ws",
                        checkpoints=self.root / "data" / "checkpoints.sqlite"))
        prepare_workspace(self.settings)
        self.addCleanup(patch.stopall)
        self.out = []

    def session(self, script, responses):
        self.model = Model(responses=list(responses))
        patch.object(runtime_module, "chat_model", return_value=self.model).start()
        return self.run_lines(script)

    def run_lines(self, script):
        steps, state = list(script), {"i": 0}

        def fake_input(prompt=""):
            i = state["i"]
            if i >= len(steps):
                raise EOFError
            state["i"] += 1
            line = steps[i]() if callable(steps[i]) else steps[i]
            self.out.append(f">> {line}")
            return line

        def fake_print(*args, **kwargs):
            self.out.append(" ".join(map(str, args)))
        with patch("builtins.input", fake_input), patch("builtins.print", fake_print):
            repl.run_chat(self.settings, "alice", "design-chat")
        return "\n".join(self.out)

    def test_create_from_a_description_saved_as_revision_1(self):
        text = self.session(["/pipeline create triage -- triage my mail", "y", "/pipeline list"],
                            [submit(TRIAGE, "c1"), say("accepted")])
        self.assertIn("Designing triage", text)
        self.assertIn("Saved triage revision 1.", text)
        self.assertIn("triage  revision 1", text)

    def test_reject_saves_nothing(self):
        text = self.session(["/pipeline create triage -- triage my mail", "n", "not now", "/pipeline list"],
                            [submit(TRIAGE, "c1"), say("accepted")])
        self.assertIn("Not saved: The user rejected this change: not now", text)
        self.assertIn("No pipelines yet", text)

    def test_no_candidate_says_why_and_saves_nothing(self):
        text = self.session(["/pipeline create triage -- triage my mail", "/pipeline list"],
                            [submit(BAD, "c1"), submit(BAD, "c2"), submit(BAD, "c3"), say("giving up")])
        self.assertIn("The designer did not produce a valid pipeline:", text)
        self.assertIn("No pipelines yet", text)

    def test_edit_shows_the_diff_and_saves_revision_2(self):
        changed = json.loads(json.dumps(TRIAGE))
        changed["description"] = "a changed description"
        text = self.session(
            ["/pipeline create triage -- triage my mail", "y",
             "/pipeline edit triage -- change the description", "d", "y", "/pipeline list"],
            [submit(TRIAGE, "c1"), say("accepted"), submit(changed, "c2"), say("accepted")])
        after = text.split(">> /pipeline edit triage")[1]
        self.assertRegex(after, r'(?m)^\+\s+"description": "a changed description"')
        self.assertIn("Saved triage revision 2.", text)
        self.assertIn("triage  revision 2", text)

    def test_an_edit_conflicts_when_the_pipeline_changes_before_saving(self):
        changed = json.loads(json.dumps(TRIAGE))
        changed["description"] = "a changed description"
        other = json.loads(json.dumps(TRIAGE))
        other["description"] = "someone else's change"

        def meanwhile():
            from deep_agents_demo.features.pipelines.service import PipelineService
            from deep_agents_demo.persistence.versioned_store import PIPELINE_TABLES, VersionedStore
            store = VersionedStore(self.settings.paths.data / "pipelines.sqlite", PIPELINE_TABLES)
            try:
                service = PipelineService(store, "alice")
                service.save(service.prepare("triage", other, edit=True))
            finally:
                store.close()
            return "y"
        text = self.session(
            ["/pipeline create triage -- triage my mail", "y",
             "/pipeline edit triage -- change the description", meanwhile, "/pipeline list"],
            [submit(TRIAGE, "c1"), say("accepted"), submit(changed, "c2"), say("accepted")])
        self.assertIn("triage changed since this preview (now revision 2); run the edit again.", text)
        self.assertNotIn("Saved triage revision 3", text)

    def test_the_rounds_are_shown(self):
        text = self.session(["/pipeline create triage -- triage my mail", "n", ""],
                            [submit(BAD, "c1"), submit(TRIAGE, "c2"), say("accepted")])
        self.assertRegex(text, r"round 1: fixing \d+ problems?")
        self.assertIn("round 2: accepted", text)
        self.assertLess(text.index("round 1: fixing"), text.index("round 2: accepted"))

    def test_the_round_lines_go_to_the_sink_as_notices_in_order(self):
        from deep_agents_demo.models.events import NoticeEvent
        from deep_agents_demo.ui.cli.pipeline_command import PipelineCommands
        events = []
        commands = PipelineCommands(None, None, interaction=object(), sink=SimpleNamespace(emit=events.append))
        commands._round(1, False, ["a", "b"])
        commands._round(2, True, [])
        self.assertEqual([type(e) for e in events], [NoticeEvent, NoticeEvent])
        self.assertEqual([e.text for e in events], ["  round 1: fixing 2 problems", "  round 2: accepted"])

    def test_the_limit_is_shown(self):
        text = self.session(["/pipeline create triage -- triage my mail"],
                            [submit(BAD, "c1"), submit(BAD, "c2"), submit(BAD, "c3"), submit(BAD, "c4"),
                             say("giving up"), say("giving up")])
        self.assertIn("round 3: fixing", text)

    def test_a_taken_name_is_refused_before_the_designer_runs(self):
        self.session(["/pipeline create triage -- triage my mail", "y"], [submit(TRIAGE, "c1"), say("accepted")])
        calls = len(SEEN)
        text = self.session(["/pipeline create triage -- again"], [])
        self.assertIn("already exists", text)
        self.assertNotIn("Designing", text.split(">> /pipeline create triage -- again")[-1])
        self.assertEqual(len(SEEN), calls)

    def test_ctrl_c_stops_the_design_and_saves_nothing(self):
        class Interrupted(Model):
            def _generate(self, messages, *args, **kwargs):
                raise KeyboardInterrupt
        model = Interrupted(responses=[say("x")])
        patch.object(runtime_module, "chat_model", return_value=model).start()
        text = self.run_lines(["/pipeline create triage -- triage my mail", "/pipeline list"])
        self.assertIn("Design stopped; nothing saved.", text)
        self.assertIn("No pipelines yet", text)
        store = RunStore(self.settings.paths.data / "runs.sqlite")
        self.addCleanup(store.close)
        record = store.get("alice", store.recent("alice")[0].id)
        self.assertEqual(record.status, "interrupted")

    def test_edit_of_an_unknown_pipeline_says_so_without_a_model_call(self):
        text = self.session(["/pipeline edit nosuch -- change it"], [])
        self.assertIn("No pipeline named nosuch (see /pipeline list)", text)
        self.assertEqual(len(SEEN), 0)

    def test_no_submission_says_so_plainly(self):
        text = self.session(["/pipeline create triage -- triage my mail", "/pipeline list"],
                            [say("hmm"), say("still nothing")])
        self.assertIn("The designer did not submit a pipeline; nothing saved.", text)
        self.assertNotIn("did not produce a valid pipeline", text)
        self.assertIn("No pipelines yet", text)

    def test_a_provider_error_keeps_the_session_running(self):
        class Broken(Model):
            def _generate(self, messages, *args, **kwargs):
                raise RuntimeError("rate limited")
        patch.object(runtime_module, "chat_model", return_value=Broken(responses=[say("x")])).start()
        text = self.run_lines(["/pipeline create triage -- triage my mail", "/pipeline list"])
        self.assertIn("The designer stopped: rate limited; nothing saved.", text)
        self.assertIn("No pipelines yet", text)

    def test_a_pipeline_deleted_while_designing_gets_the_normal_message(self):
        def delete_meanwhile():
            from deep_agents_demo.features.pipelines.service import PipelineService
            from deep_agents_demo.persistence.versioned_store import PIPELINE_TABLES, VersionedStore
            store = VersionedStore(self.settings.paths.data / "pipelines.sqlite", PIPELINE_TABLES)
            try:
                PipelineService(store, "alice").delete("triage")
            finally:
                store.close()
        changed = json.loads(json.dumps(TRIAGE))
        changed["description"] = "changed"

        hooks = []

        class Deleting(Model):
            def _generate(self, messages, *args, **kwargs):
                while hooks:
                    hooks.pop()()
                return super()._generate(messages, *args, **kwargs)
        text = self.session(["/pipeline create triage -- triage my mail", "y"],
                            [submit(TRIAGE, "c1"), say("accepted")])
        self.assertIn("Saved triage revision 1.", text)
        self.out.clear()
        hooks.append(delete_meanwhile)
        model = Deleting(responses=[submit(changed, "c2"), say("accepted")])
        patch.object(runtime_module, "chat_model", return_value=model).start()
        text = self.run_lines(["/pipeline edit triage -- change it", "/pipeline list"])
        self.assertIn("triage was deleted", text)
        self.assertNotIn("The designer stopped", text)
        self.assertNotIn("'triage was", text)

    def test_runs_has_a_pipeline_part_for_the_design(self):
        self.session(["/pipeline create triage -- triage my mail", "y"], [submit(TRIAGE, "c1"), say("accepted")])
        store = RunStore(self.settings.paths.data / "runs.sqlite")
        self.addCleanup(store.close)
        record = store.get("alice", store.recent("alice")[0].id)
        self.assertTrue(record.prompt.startswith("/pipeline create triage -- triage my mail"))
        parts = [p for p in record.parts if p.kind == "pipeline"]
        self.assertEqual([p.label for p in parts], ["design triage"])

    def test_a_replaced_designer_is_refused_with_its_message(self):
        agents = self.settings.paths.workspace / "agents"
        agents.mkdir(parents=True, exist_ok=True)
        (agents / "mine.md").write_text(
            "---" + chr(10) + "name: pipeline-designer" + chr(10) + "description: Mine." + chr(10) + "---" + chr(10) + "I design pipelines.", encoding="utf-8")
        text = self.session(["/pipeline create triage -- triage my mail", "/pipeline list"], [])
        self.assertIn(REFUSED_REPLACED, text)
        self.assertNotIn("Designing", text)
        self.assertEqual(len(SEEN), 0)
        self.assertIn("No pipelines yet", text)


if __name__ == "__main__":
    unittest.main()
