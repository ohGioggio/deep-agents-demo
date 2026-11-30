"""The /pipeline command: parsing, list, show, create/edit --from, delete."""
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from deep_agents_demo.features.pipelines.service import PipelineService
from deep_agents_demo.models.approvals import Decision
from deep_agents_demo.persistence.versioned_store import PIPELINE_TABLES, VersionedStore
from deep_agents_demo.ui.cli.pipeline_command import (
    NEXT_RELEASE, PipelineCommand, PipelineCommands, parse_pipeline_command, parse_values)
from deep_agents_demo.ui.cli.repl import ChatSession

TRIAGE_PATH = Path(__file__).parent / "fixtures" / "pipelines" / "triage.json"


class FakeInteraction:
    def __init__(self, approve=True):
        self.approve, self.requests = approve, []

    def decide(self, request):
        self.requests.append(request)
        return Decision(self.approve, "" if self.approve else "no")


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = VersionedStore(Path(self.tmp.name) / "p.sqlite", PIPELINE_TABLES)
        self.addCleanup(self.store.close)
        self.service = PipelineService(self.store, "alice")
        self.out, self.answers = [], []
        self.session = SimpleNamespace(say=lambda *a, **k: self.out.append(" ".join(map(str, a))),
                                       ask=lambda prompt: self.answers.pop(0))

    def commands(self, approve=True):
        self.interaction = FakeInteraction(approve)
        return PipelineCommands(SimpleNamespace(pipelines=self.service), self.session, self.interaction)

    def run_cmd(self, text, approve=True):
        parsed = parse_pipeline_command(text)
        self.assertNotIsInstance(parsed, str, parsed)
        self.commands(approve).handle(parsed)

    def text(self):
        return "\n".join(self.out)

    def test_parse_subcommands(self):
        self.assertEqual(parse_pipeline_command("list"), PipelineCommand("list"))
        self.assertEqual(parse_pipeline_command("show a --revision 2 --json"),
                         PipelineCommand("show", "a", revision=2, json=True))
        self.assertEqual(parse_pipeline_command("create a --from x.json"),
                         PipelineCommand("create", "a", from_path="x.json"))
        self.assertEqual(parse_pipeline_command("create a -- do the thing"),
                         PipelineCommand("create", "a", description="do the thing"))
        self.assertEqual(parse_pipeline_command("delete a"), PipelineCommand("delete", "a"))
        self.assertEqual(parse_pipeline_command("run a n=3 s=x"),
                         PipelineCommand("run", "a", values={"n": 3, "s": "x"}))
        self.assertEqual(parse_pipeline_command("runs"), PipelineCommand("runs"))
        self.assertEqual(parse_pipeline_command("trace r1 n1"), PipelineCommand("trace", run_id="r1", node="n1"))
        self.assertEqual(parse_pipeline_command("resume r1"), PipelineCommand("resume", run_id="r1"))
        self.assertEqual(parse_pipeline_command("stop r1"), PipelineCommand("stop", run_id="r1"))
        for bad in ["", "bogus", "show", "create a", "list x", "show a --revision x", 'run a x="oops']:
            result = parse_pipeline_command(bad)
            self.assertIsInstance(result, str, bad)
            self.assertIn("/pipeline list", result)

    def test_values_keep_equals_quotes_and_unicode(self):
        self.assertEqual(parse_values(shlex.split('x="a=b c" n=3 l=\'["a"]\' s="3" u=città q=\'{"k": 1}\'')),
                         {"x": "a=b c", "n": 3, "l": ["a"], "s": 3, "u": "città", "q": {"k": 1}})

    def test_create_from_file_preview_approve_save(self):
        self.run_cmd(f"create triage --from {shlex.quote(str(TRIAGE_PATH))}")
        self.assertEqual(self.service.list()[0][:2], ("triage", 1))
        self.assertIn("Saved triage revision 1.", self.text())
        self.assertEqual(len(self.interaction.requests), 1)
        self.run_cmd(f"create other --from {shlex.quote(str(TRIAGE_PATH))}", approve=False)
        self.assertEqual([n for n, *_ in self.service.list()], ["triage"])
        self.assertIn("Not saved", self.text())

    def test_create_from_invalid_file_shows_errors_and_does_not_ask(self):
        bad = Path(self.tmp.name) / "bad.json"
        bad.write_text("{}", encoding="utf-8")
        self.run_cmd(f"create bad --from {shlex.quote(str(bad))}")
        self.assertEqual(self.interaction.requests, [])
        self.assertIn("not valid", self.text())
        self.assertEqual(self.service.list(), [])

    def test_create_with_description_says_next_release(self):
        self.run_cmd("create a -- make me one")
        self.assertEqual(self.out, [NEXT_RELEASE])

    def test_from_file_too_large_or_not_utf8(self):
        big = Path(self.tmp.name) / "big.json"
        big.write_bytes(b" " * 1_000_001)
        latin = Path(self.tmp.name) / "latin.json"
        latin.write_bytes(b"\xff\xfe\x00")
        for path in (big, latin, Path(self.tmp.name), Path(self.tmp.name) / "nope.json"):
            self.run_cmd(f"create a --from {shlex.quote(str(path))}")
        self.assertEqual(self.interaction.requests, [])
        text = self.text()
        for fragment in ("larger than 1 MB", "not UTF-8", "is a folder", "No file"):
            self.assertIn(fragment, text)

    def test_delete_asks_and_retires(self):
        self.run_cmd(f"create triage --from {shlex.quote(str(TRIAGE_PATH))}")
        self.answers[:] = ["n"]
        self.run_cmd("delete triage")
        self.assertEqual(len(self.service.list()), 1)
        self.answers[:] = ["y"]
        self.run_cmd("delete triage")
        self.assertEqual(self.service.list(), [])
        self.run_cmd("delete triage")
        self.assertIn("triage", self.out[-1])

    def test_show_json_and_revision(self):
        self.run_cmd(f"create triage --from {shlex.quote(str(TRIAGE_PATH))}")
        self.out.clear()
        self.run_cmd("show triage --json")
        body = self.text().split("\n", 1)[1]
        self.assertEqual(json.loads(body)["description"], json.loads(TRIAGE_PATH.read_text("utf-8"))["description"])
        self.out.clear()
        self.run_cmd("show triage --revision 9")
        self.assertIn("9", self.text())
        self.out.clear()
        self.answers[:] = ["y"]
        self.run_cmd("delete triage")
        self.out.clear()
        self.run_cmd("show triage")
        self.assertIn("(deleted)", self.text())

    def test_list_and_later_subcommands(self):
        self.run_cmd("list")
        self.assertIn("No pipelines", self.text())
        self.run_cmd(f"create triage --from {shlex.quote(str(TRIAGE_PATH))}")
        self.out.clear()
        self.run_cmd("list")
        self.assertIn("triage  revision 1", self.text())
        self.out.clear()
        self.run_cmd("run triage")
        self.assertEqual(self.out, ["coming in the next step"])

    def test_registered_in_repl(self):
        calls = []
        session = ChatSession(SimpleNamespace(user="u"), "c", say=lambda *a, **k: None)
        session.pipeline = calls.append
        session.pipeline_command("list")
        self.assertEqual(calls, ["list"])


if __name__ == "__main__":
    unittest.main()
