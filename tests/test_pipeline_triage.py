"""The triage pipeline end to end: the real run_chat session wiring, a scripted model, local mode."""
import re
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from support.agents import ToolRecordingModel as Model

from deep_agents_demo.config import ChatSettings, MemorySettings, Paths, Settings
from deep_agents_demo.features.sandbox.chat_files import local_chat_folder
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore
from deep_agents_demo.startup import runtime as runtime_module
from deep_agents_demo.startup.workspace import prepare_workspace
from deep_agents_demo.ui.cli import repl

TRIAGE = Path(__file__).parent / "fixtures" / "pipelines" / "triage.json"
URGENT = "URGENT: you charged my card twice for invoice 17"
UNCLEAR = "hmm, maybe something about the thing, not sure"


class TriageModel(Model):
    """The agent's model (never asked here) that also answers structured calls by schema and document."""

    def with_structured_output(self, schema):
        fields = set(schema.model_fields)

        def respond(messages):
            urgent = "URGENT" in str(messages)
            if "category" in fields:
                if urgent:
                    return {"category": "billing", "urgency": "high", "confidence": 0.9, "reason": "r"}
                return {"category": None, "urgency": None, "confidence": 0.2, "reason": "r"}
            if "keywords" in fields:
                return {"keywords": ["invoice", "card"] if urgent else ["thing"]}
            if "subject" in fields:
                return {"subject": "Re: invoice", "body": "We are on it."}
            return {"text": "short summary"}
        return RunnableLambda(respond)


class TriageAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = Settings(
            chat=ChatSettings(api_key="unused", model="unused", base_url=None),
            memory=MemorySettings(enabled=False), rag_enabled=False,
            paths=Paths(data=self.root / "data", workspace=self.root / "ws",
                        checkpoints=self.root / "data" / "checkpoints.sqlite"))
        prepare_workspace(self.settings)
        self.folder = local_chat_folder(self.settings.paths.workspace, "alice", "triage-chat")
        (self.folder / "inbox").mkdir(parents=True)
        (self.folder / "inbox" / "urgent.txt").write_text(URGENT)
        (self.folder / "inbox" / "unclear.txt").write_text(UNCLEAR)
        self.out, self.snapshots = [], {}
        patch.object(runtime_module, "chat_model",
                     return_value=TriageModel(responses=[AIMessage(content="hi")])).start()
        self.addCleanup(patch.stopall)

    def text(self):
        return "\n".join(self.out)

    def before(self, check, line):
        """A script step: run ``check`` against the session so far, then type ``line``."""
        def step():
            check()
            return line() if callable(line) else line
        return step

    def run_session(self):
        script = [
            "hello",  # an ordinary turn: the chat exists, as it does once the agent wrote the inbox files
            f"/pipeline create triage --from {TRIAGE.as_posix()}", "y",
            "/pipeline run triage file=inbox/urgent.txt",
            "/pipeline run triage file=inbox/unclear.txt",
            "/pipeline runs",
            lambda: f"/pipeline trace {self.run_id('urgent')}",
            "/files",
            self.before(self.check_delivered, "/rename renamed-chat"),
            "/pipeline runs",
            self.before(self.check_renamed, "/delete renamed-chat"), "y",
        ]
        state = {"i": 0}

        def fake_input(prompt=""):
            i = state["i"]
            self.out.append(f"<<{prompt.strip()}")
            if i >= len(script):
                raise EOFError
            state["i"] += 1
            line = script[i]
            line = line() if callable(line) else line
            self.out.append(f">> {line}")
            return line

        def say(*args, **kwargs):
            self.out.append(" ".join(map(str, args)))
        self.runs_db = self.settings.paths.data / "pipeline_runs.sqlite"
        with patch("builtins.input", fake_input), patch("builtins.print", say):
            repl.run_chat(self.settings, "alice", "triage-chat")

    def run_id(self, which):
        """The id of the run on this document, from the run store."""
        store = PipelineRunStore(self.runs_db)
        try:
            for row in store.list("alice", "triage-chat"):
                if which in str(row.inputs):
                    return row.id
        finally:
            store.close()
        raise AssertionError(f"no {which} run: {self.text()}")

    def check_delivered(self):
        inbox = self.folder / "inbox"
        self.assertEqual((self.folder / "billing" / "urgent" / "urgent.txt").read_text(), URGENT)
        self.assertEqual((self.folder / "review" / "unclear.txt").read_text(), UNCLEAR)
        self.assertFalse((inbox / "urgent.txt").exists())
        self.assertFalse((inbox / "unclear.txt").exists())
        store = OutputStore(self.settings.paths.data / "outputs")
        names = {item["name"] if isinstance(item, dict) else getattr(item, "name", item)
                 for item in store.list("alice", "triage-chat")}
        self.assertEqual(names, {"triage-urgent.md", "triage-unclear.md"})
        text = self.text()
        self.assertEqual(len(re.findall(r"^Run \w{8}: completed$", text, re.M)), 2)
        self.assertRegex(text, r"normal_answer\s+llm\.write@1\s+skipped")
        self.assertRegex(text, r"triage-urgent\.md\s+v1")
        self.assertRegex(text, r"triage-unclear\.md\s+v1")
        runs = text[text.index(">> /pipeline runs"):text.index(">> /pipeline trace")]
        self.assertEqual(len(re.findall(r"\btriage\s+1\s+completed", runs)), 2, runs)

    def check_renamed(self):
        text = self.text()
        after = text[text.index(">> /rename"):]
        self.assertIn("Renamed to 'renamed-chat'.", after)
        self.assertEqual(len(re.findall(r"\btriage\s+1\s+completed", after)), 2)
        self.assertTrue(self.pipeline_threads(), "the runs left checkpoint threads to clean up")
        store = PipelineRunStore(self.runs_db)
        try:
            self.assertEqual(len(store.list("alice", "renamed-chat")), 2)
            self.assertEqual(store.list("alice", "triage-chat"), [])
        finally:
            store.close()

    def pipeline_threads(self):
        db = sqlite3.connect(str(self.settings.paths.checkpoints))
        try:
            return db.execute("SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id LIKE ?",
                              ("%:pipeline:%",)).fetchall()
        finally:
            db.close()

    def test_triage_end_to_end(self):
        self.run_session()
        self.assertIn("Saved triage revision 1.", self.text())
        self.assertIn("Deleted 'renamed-chat'.", self.text())
        store = PipelineRunStore(self.runs_db)
        try:
            self.assertEqual(store.list("alice", "renamed-chat"), [])
            self.assertEqual(store.list("alice", "triage-chat"), [])
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0], 0)
            self.assertEqual(store.db.execute("SELECT COUNT(*) FROM pipeline_nodes").fetchone()[0], 0)
        finally:
            store.close()
        self.assertEqual(self.pipeline_threads(), [])


if __name__ == "__main__":
    unittest.main()
