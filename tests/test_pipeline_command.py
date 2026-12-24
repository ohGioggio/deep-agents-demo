"""The /pipeline command: parsing, list, show, create/edit --from, delete."""
import json
import os
import shlex
import socket
import stat
import tempfile
import threading
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from deepagents.backends import FilesystemBackend
from langgraph.checkpoint.memory import InMemorySaver

from deep_agents_demo.core.runs import RunRecorder
from deep_agents_demo.features.files.feature import deliver_file
from deep_agents_demo.features.pipelines.folder import ChatFolder
from deep_agents_demo.features.pipelines.ops import CATALOG, OpContext
from deep_agents_demo.features.pipelines.runner import PipelineRunner
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore
from deep_agents_demo.persistence.runs import RunStore
from deep_agents_demo.persistence.versioned_store import RevisionConflict
from deep_agents_demo.providers.chat import UsageCounter
from deep_agents_demo.ui.cli.runners import pipeline_executor
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableLambda
from test_pipeline_engine import StubModel

from deep_agents_demo.features.pipelines.service import PipelineService
from deep_agents_demo.models.approvals import Decision
from deep_agents_demo.persistence.versioned_store import PIPELINE_TABLES, VersionedStore
from deep_agents_demo.ui.cli.pipeline_command import (
    PipelineCommand, PipelineCommands, parse_pipeline_command, parse_values)
from deep_agents_demo.ui.cli.session import ChatSession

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

    def test_a_description_is_kept_as_typed(self):
        for text in ["read the customer's message and file it", 'write "Urgent:" first', "two  spaces   kept",
                     "  padded  "]:
            with self.subTest(text=text):
                self.assertEqual(parse_pipeline_command(f"create a -- {text}"),
                                 PipelineCommand("create", "a", description=text.strip()))
        self.assertEqual(parse_pipeline_command("edit a -- x -- y"),
                         PipelineCommand("edit", "a", description="x -- y"))

    def test_from_and_a_description_together_are_refused(self):
        for text in ["create a --from f.json -- do it", "edit a --from f.json -- x"]:
            result = parse_pipeline_command(text)
            self.assertIsInstance(result, str, text)
            self.assertIn("Use either --from FILE.json or -- DESCRIPTION, not both.", result)

    def test_only_create_and_edit_split_at_a_dash_dash(self):
        self.assertEqual(parse_pipeline_command('run x note="a -- b"'),
                         PipelineCommand("run", "x", values={"note": "a -- b"}))
        self.assertEqual(parse_pipeline_command("check --from 'my -- file.json'"),
                         PipelineCommand("check", from_path="my -- file.json"))

    def test_check_parses(self):
        self.assertEqual(parse_pipeline_command("check --from x.json"),
                         PipelineCommand("check", from_path="x.json"))
        for bad in ["check", "check a --from x.json", "check --from", "check --from x.json -- hi"]:
            self.assertIsInstance(parse_pipeline_command(bad), str, bad)

    def test_check_valid_file_prints_ok_counts(self):
        self.run_cmd(f"check --from {shlex.quote(str(TRIAGE_PATH))}")
        self.assertEqual(self.text(), "OK: 12 nodes, 3 routes, model in 5 nodes, changes files in 4")

    def test_check_invalid_file_prints_diagnostics(self):
        bad = Path(self.tmp.name) / "bad.json"
        bad.write_text("{}", encoding="utf-8")
        self.run_cmd(f"check --from {shlex.quote(str(bad))}")
        self.assertNotIn("OK", self.text())
        for line in self.out[0].splitlines():
            self.assertRegex(line, r"^\S+: .+ \[[a-z_]+\]$")
        notjson = Path(self.tmp.name) / "nj.json"
        notjson.write_text("{nope", encoding="utf-8")
        self.out.clear()
        self.run_cmd(f"check --from {shlex.quote(str(notjson))}")
        self.assertEqual(len(self.out[0].splitlines()), 1)
        self.assertIn("not valid JSON", self.text())
        self.assertTrue(self.text().endswith("[invalid_json]"), self.text())

    def test_ok_line_pluralises(self):
        from deep_agents_demo.features.pipelines.service import CheckResult, format_ok
        self.assertEqual(format_ok(CheckResult([], 1, 1, 1, 1)),
                         "OK: 1 node, 1 route, model in 1 node, changes files in 1")
        self.assertEqual(format_ok(CheckResult([], 2, 0, 0, 2)),
                         "OK: 2 nodes, 0 routes, model in 0 nodes, changes files in 2")

    def test_check_reports_capabilities(self):
        self.service = PipelineService(self.store, "alice", capabilities=frozenset({"model"}))
        self.run_cmd(f"check --from {shlex.quote(str(TRIAGE_PATH))}")
        self.assertIn("file_output", self.text())
        self.assertIn("[capability_unavailable]", self.text())
        self.assertNotIn("OK", self.text())

    def test_check_saves_nothing_and_asks_nothing(self):
        self.run_cmd(f"check --from {shlex.quote(str(TRIAGE_PATH))}")
        self.assertEqual(self.service.list(), [])
        self.assertEqual(self.interaction.requests, [])

    def test_check_file_errors_match_create(self):
        big = Path(self.tmp.name) / "big.json"
        big.write_bytes(b" " * 1_000_001)
        latin = Path(self.tmp.name) / "latin.json"
        latin.write_bytes(b"\xff\xfe\x00")
        for path in (big, latin, Path(self.tmp.name), Path(self.tmp.name) / "nope.json"):
            self.out.clear()
            self.run_cmd(f"create a --from {shlex.quote(str(path))}")
            created = self.text()
            self.out.clear()
            self.run_cmd(f"check --from {shlex.quote(str(path))}")
            self.assertEqual(self.text(), created)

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

    def test_the_description_forms_parse(self):
        self.assertEqual(parse_pipeline_command("create a -- make me one"),
                         PipelineCommand("create", "a", description="make me one"))
        self.assertEqual(parse_pipeline_command("edit a -- add a step"),
                         PipelineCommand("edit", "a", description="add a step"))
        self.assertIn("create NAME -- DESCRIPTION", parse_pipeline_command("create"))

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

    def test_registered_in_repl(self):
        calls = []
        session = ChatSession(SimpleNamespace(user="u"), "c", say=lambda *a, **k: None)
        session.pipeline = calls.append
        session.pipeline_command("list")
        self.assertEqual(calls, ["list"])

    def test_delete_conflict_is_reported(self):
        self.run_cmd(f"create triage --from {shlex.quote(str(TRIAGE_PATH))}")
        self.answers[:] = ["y"]
        with patch.object(PipelineService, "delete", side_effect=RevisionConflict(2)):
            self.run_cmd("delete triage")
        self.assertEqual(self.out[-1], "triage changed meanwhile; run the delete again.")

    def test_from_refuses_a_fifo_without_blocking(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("no FIFOs here")
        fifo = Path(self.tmp.name) / "pipe.json"
        os.mkfifo(fifo)
        done = []
        thread = threading.Thread(target=lambda: (self.run_cmd(f"create a --from {shlex.quote(str(fifo))}"),
                                                  done.append(1)), daemon=True)
        thread.start()
        thread.join(5)
        self.assertTrue(done, "blocked on the FIFO")
        self.assertIn("not a regular file", self.text())

    def test_from_refuses_a_device_before_opening(self):
        with patch("deep_agents_demo.ui.cli.pipeline_command.os.stat",
                   return_value=SimpleNamespace(st_mode=stat.S_IFCHR)):
            self.run_cmd("create a --from /dev/zero")
        self.assertIn("not a regular file", self.text())

    def test_from_accepts_a_utf8_bom(self):
        bom = Path(self.tmp.name) / "bom.json"
        bom.write_bytes(b"\xef\xbb\xbf" + TRIAGE_PATH.read_bytes())
        self.run_cmd(f"create triage --from {shlex.quote(str(bom))}")
        self.assertIn("Saved triage revision 1.", self.text())


class UsageModel(StubModel):
    """Reports 10 tokens in and 2 out per call through the real UsageCounter callback."""

    def __init__(self, counter):
        super().__init__()
        self.counter = counter

    def with_structured_output(self, schema):
        inner = super().with_structured_output(schema)

        def respond(messages):
            reply = inner.invoke(messages)
            message = AIMessage(content="x", usage_metadata={"input_tokens": 10, "output_tokens": 2,
                                                             "total_tokens": 12})
            self.counter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))
            return reply
        return RunnableLambda(respond)


class RunCommandTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = self.root / "files"
        (self.files / "inbox").mkdir(parents=True)
        (self.files / "inbox" / "m.txt").write_text("my invoice is wrong")
        self.folder = ChatFolder(FilesystemBackend(root_dir=self.files, virtual_mode=True), "", "local", self.files)
        self.outputs = OutputStore(self.root / "out")
        self.runs = PipelineRunStore(self.root / "runs.db")
        self.addCleanup(self.runs.close)
        pstore = VersionedStore(self.root / "p.sqlite", PIPELINE_TABLES)
        self.addCleanup(pstore.close)
        self.service = PipelineService(pstore, "alice")
        self.saver = InMemorySaver()
        self.model = StubModel()
        self.chat = "c1"
        self.out, self.events = [], []
        self.sink = SimpleNamespace(emit=self.events.append)
        self.session = SimpleNamespace(say=lambda *a, **k: self.out.append(" ".join(map(str, a))),
                                       ask=lambda prompt: "y", current="c1")
        self.runtime = SimpleNamespace(pipelines=self.service, pipeline_runs=self.runs,
                                       chats=SimpleNamespace(user="alice"), pipeline_runner=self.make_runner)
        self.commands = PipelineCommands(self.runtime, self.session, FakeInteraction())
        self.service.save(self.service.prepare("triage", TRIAGE_PATH.read_text("utf-8"), edit=False))

    def make_runner(self, sink):
        def context(run_id, node_id):
            return OpContext(run_id=run_id, node_id=node_id, model=self.model, folder=self.folder,
                             deliver=partial(deliver_file, self.outputs, "alice", self.chat), attachments=None,
                             chat=self.chat)
        return PipelineRunner(store=self.runs, catalog=CATALOG, checkpointer=self.saver, context=context,
                              chat_thread=f"alice:{self.chat}", user="alice", chat=self.chat, sink=sink,
                              capabilities=frozenset({"model", "file_output"}), pid=4242, host="h")

    def cmd(self, text):
        self.out.clear()
        parsed = parse_pipeline_command(text)
        self.assertNotIsInstance(parsed, str, parsed)
        self.commands.handle(parsed)
        return "\n".join(self.out)

    def last_run(self):
        return self.runs.list("alice", self.chat)[0]

    def test_run_prints_nodes_and_result_and_records_in_runs(self):
        store = RunStore(self.root / "history.sqlite")
        self.addCleanup(store.close)
        recorder = RunRecorder(self.sink, store, UsageCounter(), user="alice", model="m")
        self.commands.execute = pipeline_executor(self.runtime, recorder, recorder, False, None)
        text = self.cmd("run triage file=inbox/m.txt")
        run = self.last_run()
        self.assertIn(f"Run {run.id}: completed", text)
        self.assertIn("  summary: short summary", text)
        self.assertIn("  report: triage-m.md v1 (see /files)", text)
        saved = store.get("alice", store.recent("alice")[0].id)
        self.assertTrue(saved.prompt.startswith("/pipeline run triage"))
        part = next(p for p in saved.parts if p.kind == "pipeline")
        self.assertEqual(part.label, "triage")
        self.assertTrue([p for p in saved.parts if p.kind == "step"])

    def test_a_runs_model_calls_and_tokens_reach_its_pipeline_part(self):
        counter = UsageCounter()
        self.model = UsageModel(counter)
        store = RunStore(self.root / "history.sqlite")
        self.addCleanup(store.close)
        recorder = RunRecorder(self.sink, store, counter, user="alice", model="m")
        self.commands.execute = pipeline_executor(self.runtime, recorder, recorder, False, None)
        shown = self.cmd("run triage file=inbox/m.txt")
        self.assertIn("completed", shown)
        saved = store.get("alice", store.recent("alice")[0].id)
        part = next(p for p in saved.parts if p.kind == "pipeline")
        # summary, keywords, classify (in parallel) and the normal answer
        self.assertEqual((part.model_calls, part.input_tokens, part.output_tokens), (4, 40, 8))

    def test_ctrl_c_message_names_the_run_the_runner_returns(self):
        from deep_agents_demo.features.pipelines.runner import RunResult

        def interrupted(chat, text, name, request):  # the runner ended the run and answers with it
            self.runs.create("alice", self.chat, "r6", name, 1, "{}", {}, 1, "h")  # an older run, as a decoy
            return RunResult("r7", "stopped")
        self.commands.execute = interrupted
        text = self.cmd("run triage file=inbox/m.txt")
        self.assertEqual(text, "Run r7: stopped\n  /pipeline resume r7 continues it.")

    def test_a_ctrl_c_outside_the_runner_gets_a_generic_message(self):
        def interrupted(chat, text, name, request):
            raise KeyboardInterrupt
        self.commands.execute = interrupted
        self.assertIn("Stopped.", self.cmd("run triage file=inbox/m.txt"))

    def test_the_usage_teaches_a_list_value_that_works(self):
        from deep_agents_demo.ui.cli.pipeline_command import USAGE, parse_values
        import shlex
        self.assertIn("""l='["a"]'""", USAGE)
        self.assertEqual(parse_values(shlex.split("""l='["a"]'""")), {"l": ["a"]})

    def test_run_missing_required_input(self):
        text = self.cmd("run triage")
        self.assertIn("file", text)
        self.assertIn("required", text)
        self.assertEqual(self.runs.list("alice", self.chat), [])

    def test_run_unknown_or_deleted_pipeline(self):
        self.assertIn("No pipeline named nope", self.cmd("run nope"))
        self.service.delete("triage")
        self.assertIn("deleted", self.cmd("run triage file=inbox/m.txt"))
        self.assertEqual(self.runs.list("alice", self.chat), [])

    def test_runs_trace_and_node_detail(self):
        self.model.urgency = "high"
        self.cmd("run triage file=inbox/m.txt")
        run = self.last_run()
        table = self.cmd("runs")
        self.assertRegex(table.splitlines()[0], r"RUN\s+PIPELINE\s+REV\s+STATUS\s+STARTED\s+TIME")
        self.assertIn(run.id, table)
        self.assertIn("completed", table)
        self.assertIn(run.id, self.cmd("runs triage"))
        self.assertNotIn(run.id, self.cmd("runs other"))
        trace = self.cmd(f"trace {run.id}")
        self.assertRegex(trace, r"NODE\s+OP\s+STATUS\s+TIME")
        self.assertRegex(trace, r"urgent_answer\s+llm.write@1\s+ok")
        self.assertRegex(trace, r"normal_answer\s+llm.write@1\s+skipped")
        self.assertIn("route: urgent_answer", trace)
        detail = self.cmd(f"trace {run.id} classify")
        self.assertIn('"category": "billing"', detail)
        self.assertIn("input", detail)
        self.assertIn("No node nope", self.cmd(f"trace {run.id} nope"))

    def test_node_detail_is_cut_for_display(self):
        self.cmd("run triage file=inbox/m.txt")
        run = self.last_run()
        row = SimpleNamespace(node="read", status="ok", started=1.0, finished=2.0, input={},
                              output={"blob": "x" * 9000}, error=None, truncated=False)
        with patch.object(PipelineRunStore, "nodes", return_value=[row]):
            detail = self.cmd(f"trace {run.id} read")
        self.assertLess(len(detail), 5000)
        self.assertIn("cut", detail)

    def test_stop_and_resume_commands(self):
        self.cmd("run triage file=inbox/m.txt")
        run = self.last_run()
        self.assertEqual(self.cmd(f"stop {run.id}"), f"{run.id} has already finished.")
        self.assertEqual(self.cmd("stop nope"), "No run nope in this chat.")
        self.assertIn("has already finished", self.cmd(f"resume {run.id}"))
        self.assertEqual(self.cmd("resume nope"), "No run nope in this chat.")
        self.runs.create("alice", self.chat, "r9", "triage", 1, "{}", {}, 1, "h")
        self.runs.finish("r9", "stopped", pid=1, host="h")
        self.assertEqual(self.cmd("stop r9"), "r9 cancelled; it can't be resumed.")
        self.assertIn("cancelled", self.cmd("resume r9"))
        self.runs.create("alice", self.chat, "r8", "triage", 1, "{}", {}, os.getpid(), socket.gethostname())
        self.assertEqual(self.cmd("stop r8"), "Stopping r8 after its running nodes.")
        self.assertTrue(self.runs.stop_requested("r8"))

    def test_resume_a_stopped_run(self):
        self.cmd("run triage file=inbox/m.txt")
        run = self.last_run()
        self.runs.db.execute("UPDATE pipeline_runs SET status = 'stopped' WHERE id = ?", (run.id,))
        text = self.cmd(f"resume {run.id}")
        self.assertIn(f"Run {run.id}: completed", text)

    def test_run_in_another_chat_is_not_found(self):
        self.cmd("run triage file=inbox/m.txt")
        run = self.last_run()
        self.session.current = "other"
        for sub in ("trace", "stop", "resume"):
            self.assertEqual(self.cmd(f"{sub} {run.id}"), f"No run {run.id} in this chat.", sub)
        self.assertEqual(self.cmd(f"trace {run.id} read"), f"No run {run.id} in this chat.")
        self.assertIn("No runs", self.cmd("runs"))


if __name__ == "__main__":
    unittest.main()
