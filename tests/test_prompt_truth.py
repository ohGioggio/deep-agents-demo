"""--prompt tells the truth (A4): stdout carries the answer or the command's output, errors and
"Attached …" go to stderr, and a failure exits 1."""
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import support.chat_harness as harness

from deep_agents_demo.ui.cli import repl as chat, session as chat_session


class Streams(harness.Chat):
    """harness.Chat that keeps stdout and stderr apart."""

    def __init__(self, test, script=()):
        super().__init__(test, harness.graph(harness.Talker(script=list(script))), [])
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        self.runtime.pipelines.get.return_value = (1, {}, False)

    def _print(self, *args, **kwargs):
        stream = self.stderr if kwargs.get("file") is sys.stderr else self.stdout
        stream.write(" ".join(map(str, args)) + kwargs.get("end", "\n"))

    def code(self, prompt, extra=()):
        try:
            self.run(prompt=prompt, extra=extra)
        except SystemExit as exit_:
            return exit_.code
        return 0


def pipeline_result(status, **error):
    result = SimpleNamespace(status=status, run_id="r1", error=error or None, outputs={})
    return patch.object(chat, "pipeline_executor", lambda *a, **k: lambda *args: result)


class PromptTruthTests(harness.Guarded):
    def refused(self, prompt, message, extra=()):
        with self.subTest(prompt=prompt):
            session = Streams(self)
            self.assertEqual(session.code(prompt, extra), 1)
            self.assertIn(message, session.stderr.getvalue())
            self.assertEqual(session.stdout.getvalue(), "")
            return session

    def test_unknown_and_refused_commands(self):
        self.refused("/nope", "Unknown command /nope")
        self.refused("/switch", "Usage: /switch")
        self.refused("/new bad name!", "Invalid name")
        self.refused("/image", "Usage: /image")
        self.refused("/attach x", "can't be attached here")
        self.refused("/pipeline runn x", "/pipeline list")
        self.refused("/room a b", "Usage: /room")

    def test_a_room_that_does_not_start(self):
        self.refused("/room general-purpose researcher -- q?", "Room not started: no such agent",
                     extra=[patch.object(chat, "runners_for",
                                         return_value={"start_room": lambda request: {"error": "no such agent"}})])

    def test_a_missing_pipeline_or_run(self):
        session = Streams(self)
        session.runtime.pipelines.get.side_effect = KeyError("x")
        self.assertEqual(session.code("/pipeline run x"), 1)
        self.assertIn("No pipeline named x", session.stderr.getvalue())
        session = Streams(self)
        session.runtime.pipeline_runs.get.return_value = None
        self.assertEqual(session.code("/pipeline trace r9"), 1)
        self.assertIn("No run r9", session.stderr.getvalue())

    def test_a_pipeline_run_that_does_not_complete(self):
        for status in ("failed", "refused", "stopped"):
            with self.subTest(status=status):
                session = Streams(self)
                self.assertEqual(session.code("/pipeline run x", [pipeline_result(status, message="boom")]), 1)
                self.assertIn("boom", session.stderr.getvalue())
                self.assertEqual(session.stdout.getvalue(), "")

    def test_a_run_that_ends_well_exits_0_on_stdout(self):
        for status in ("completed", "needs_input"):
            with self.subTest(status=status):
                session = Streams(self)
                self.assertEqual(session.code("/pipeline run x", [pipeline_result(status)]), 0)
                self.assertIn(f"Run r1: {status}", session.stdout.getvalue())
                self.assertEqual(session.stderr.getvalue(), "")

    def test_a_good_command_and_an_answer_stay_on_stdout(self):
        session = Streams(self)
        self.assertEqual(session.code("/help"), 0)
        self.assertEqual(session.stdout.getvalue(), chat_session.HELP + "\n")
        session = Streams(self, [harness.Say("the answer")])
        self.assertEqual(session.code("hello"), 0)
        self.assertEqual(session.stdout.getvalue().strip(), "the answer")
        self.assertEqual(session.stderr.getvalue(), "")

    def test_a_failed_reply_fails_and_prints_nothing_on_stdout(self):
        session = Streams(self, [harness.Say(fail=RuntimeError("provider down"))])
        with self.assertRaisesRegex(RuntimeError, "provider down"):  # leaves the app: exit 1, on stderr
            session.run(prompt="hello")
        self.assertEqual(session.stdout.getvalue(), "")

    def test_attached_lines_go_to_stderr(self):
        session = Streams(self, [harness.Say("a summary")])
        path = session.root / "a.pdf"
        path.write_bytes(b"%PDF-1.4")
        session.runtime.attachments = SimpleNamespace(
            mode="sandbox",
            attach=lambda p, on_convert=None: (on_convert("a.pdf"), {
                "name": "a.pdf", "kind": "pdf", "bytes": 8, "id": "a1"})[1],
            note=lambda record: "[Attached file a1]")
        self.assertEqual(session.code(f'sum "{path}"'), 0)
        self.assertEqual(session.stdout.getvalue().strip(), "a summary")
        self.assertIn("Attached a.pdf", session.stderr.getvalue())
        self.assertIn("Converting a.pdf", session.stderr.getvalue())

    def test_a_file_that_cannot_be_attached_is_said_on_stderr_and_the_reply_still_succeeds(self):
        session = Streams(self, [harness.Say("answer anyway")])
        path = session.root / "a.pdf"
        path.write_bytes(b"%PDF-1.4")

        def refuse(p, on_convert=None):
            raise ValueError("too big")
        session.runtime.attachments = SimpleNamespace(mode="sandbox", attach=refuse, note=None)
        self.assertEqual(session.code(f'sum "{path}"'), 0)
        self.assertIn("Not attached: too big", session.stderr.getvalue())
        self.assertEqual(session.stdout.getvalue().strip(), "answer anyway")

    def test_the_interactive_chat_still_prints_refusals_and_goes_on(self):
        session = Streams(self)
        session.lines = ["/nope", "/help"]
        session.run()
        self.assertIn("Unknown command /nope", session.stdout.getvalue())
        self.assertIn(chat_session.HELP, session.stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
