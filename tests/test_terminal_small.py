"""The small terminal fixes (A6)."""
import contextlib
import io
import logging
import re
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.console import Console

from deep_agents_demo.persistence.chats import ChatInfo
from deep_agents_demo.ui.cli.pipeline_command import PipelineCommand, PipelineCommands
from deep_agents_demo.ui.cli.render import format_table, local_time
from deep_agents_demo.ui.cli.session import COMMANDS, ChatSession
from deep_agents_demo.ui.cli.richui.input_box import InputBox, input_prefix_width
from deep_agents_demo.ui.cli.richui.tables import RichTables, chats_table


def rendered(renderable):
    console = Console(file=io.StringIO(), width=160)
    console.print(renderable)
    return console.file.getvalue()


class DeleteDropsAttachmentsTests(unittest.TestCase):
    def session(self):
        chats = MagicMock()
        chats.info.return_value = SimpleNamespace(turns=1)
        said = []
        session = ChatSession(chats, "c", ask=lambda _p: "y", say=lambda text: said.append(text))
        session.pending = [(None, {"name": "a.pdf"})]
        return session, said

    def test_deleting_the_current_chat_drops_what_was_attached_in_it(self):
        session, said = self.session()
        session.handle("/delete c")
        self.assertEqual(session.pending, [])
        self.assertEqual(session.content("hello"), "hello")
        self.assertIn("Dropped 1 attachment(s) not yet sent: their chat was deleted.", said)

    def test_deleting_another_chat_or_saying_no_keeps_them(self):
        session, _ = self.session()
        session.handle("/delete other")
        self.assertEqual(len(session.pending), 1)
        session.ask = lambda _p: "n"
        session.handle("/delete c")
        self.assertEqual(len(session.pending), 1)


class LocalTimeTests(unittest.TestCase):
    longMessage = False
    chats = [ChatInfo("a", 1, "2026-12-23T23:30:00+00:00", "", ""), ChatInfo("b", 1, "", "", "")]

    def test_threads_show_local_time_in_both_tables(self):
        for module, make in (("render", format_table), ("tables", lambda c: rendered(chats_table(c)))):
            name = f"deep_agents_demo.ui.cli.{'richui.' if module == 'tables' else ''}{module}.local_time"
            with self.subTest(module=module), patch(name, return_value="LOCAL-TIME") as local:
                text = make(self.chats)
                local.assert_called_once_with("2026-12-23T23:30:00+00:00")
                self.assertTrue("LOCAL-TIME" in text, "not the local time")
                self.assertTrue(re.search(r"b\s+1\s+-", text), "an empty stamp stays a dash")
        self.assertTrue(local_time(self.chats[0].updated) in format_table(self.chats), "plain table")


class DecisionLabelTests(unittest.TestCase):
    def test_a_label_is_shown_as_logged(self):
        rows = [SimpleNamespace(at=0.0, source="s", question="q", state="t", latency_ms=1,
                                answer_json='{"answer": {"choice": "%s"}}' % label)
                for label in ("[/bug]", "[bug] crash", "plain")]
        console = Console(file=io.StringIO(), width=160)
        RichTables(console).decisions(rows)
        for label in ("[/bug]", "[bug] crash", "plain"):
            self.assertTrue(label in console.file.getvalue(), label)


class LongChatNameTests(unittest.TestCase):
    longMessage = False  # a failure must not dump the whole drawn screen
    def read(self, label, columns, typed="hello"):
        out = io.StringIO()
        output = Vt100_Output(out, lambda: Size(rows=24, columns=columns), term="xterm", enable_cpr=False)
        console = Console(file=io.StringIO(), width=120)
        with tempfile.TemporaryDirectory() as tmp, create_pipe_input() as pipe, \
                create_app_session(input=pipe, output=output):
            box = InputBox(COMMANDS, list, list, Path(tmp) / "history", label, console=console)
            # Enter comes later, so that what was typed is drawn first.
            timers = [threading.Timer(0.6, pipe.send_text, [typed]), threading.Timer(1.2, pipe.send_text, ["\r"])]
            for timer in timers:
                timer.start()
            try:
                line = box.read()
            finally:
                for timer in timers:
                    timer.cancel()
        screen = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", out.getvalue())
        return line, screen, console.file.getvalue()

    def test_a_64_character_name_leaves_room_to_type_at_40_columns(self):
        name = "quarterly-park-planning-and-budget-" + "x" * 29
        line, screen, echoed = self.read(name, 40)
        self.assertEqual(line, "hello")
        self.assertFalse("too small" in screen, "the input row did not fit")
        self.assertTrue("hello" in screen, "what was typed is not shown")
        self.assertTrue("…" in screen, "the name is not cut")
        self.assertTrue(name in echoed, "the sent line keeps the whole name")

    def test_a_short_name_is_not_cut(self):
        _, screen, _ = self.read("parks", 40)
        self.assertTrue("parks › " in screen, "short name")
        self.assertFalse("…" in screen, "short name was cut")
        self.assertEqual(input_prefix_width("parks"), 10)


class NoTracebackTests(unittest.TestCase):
    def test_a_failed_design_says_one_line_and_logs_no_traceback(self):
        runtime, said = MagicMock(), []
        session = SimpleNamespace(say=said.append, current="c")

        def record(*_args):
            raise RuntimeError("429 rate limit")
        commands = PipelineCommands(runtime, session, MagicMock(), record_design=record)
        runtime.agents.get.return_value = None
        err = io.StringIO()
        handlers = logging.getLogger().handlers[:]
        logging.getLogger().handlers = []  # as the app: nothing configured, the last resort prints
        self.addCleanup(setattr, logging.getLogger(), "handlers", handlers)
        with patch("deep_agents_demo.startup.runtime.newest_worker_factory"), contextlib.redirect_stderr(err):
            commands.handle(PipelineCommand("create", "triage", description="triage my mail"))
        self.assertIn("The designer stopped: 429 rate limit; nothing saved.", said)
        self.assertEqual(err.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
