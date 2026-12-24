"""An error or Ctrl+C in a slash command or a reply doesn't end the interactive chat (A3)."""
import contextlib
import dataclasses
import io
import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import support.chat_harness as harness

from deep_agents_demo.config import Settings
from deep_agents_demo.ui.cli import repl as chat, session as chat_session
from deep_agents_demo.ui.cli.richui.renderer import RichRenderer
from deep_agents_demo.ui.cli.richui.theme import make_console


class ErrorsKeepTheChatTests(harness.Guarded):
    def session(self, lines, script=()):
        agent = harness.graph(harness.Talker(script=list(script)))
        return harness.Chat(self, agent, lines)

    def run_chat(self, session, **kwargs):
        try:
            with self.raising():
                session.run(**kwargs)
        except KeyboardInterrupt:
            raise AssertionError("Ctrl+C escaped run_chat") from None

    def test_a_failing_command_prints_one_line_and_the_next_one_runs(self):
        session = self.session(["/threads", "/help", "exit", "never read"])
        session.runtime.chats.list.side_effect = sqlite3.OperationalError("database is locked")
        self.run_chat(session)
        self.assertIn("/threads failed: database is locked\n", session.text())
        self.assertIn(chat_session.HELP, session.text())
        self.assertNotIn("Traceback", session.text())
        self.assertEqual(session.lines, ["never read"], "exit still quits")

    def test_a_long_or_empty_message_is_still_one_line(self):
        for error, expected in ((RuntimeError("first\nsecond"), "/threads failed: first\n"),
                                (RuntimeError("\n\n  later  \nmore"), "/threads failed: later\n"),
                                (ValueError(), "/threads failed: ValueError\n"),
                                (RuntimeError("x" * 900), "/threads failed: " + "x" * 299 + "…\n")):
            with self.subTest(error=error):
                session = self.session(["/threads"])
                session.runtime.chats.list.side_effect = error
                self.run_chat(session)
                self.assertIn(expected, session.text())
                self.assertNotIn("second", session.text())

    def test_ctrl_c_in_a_command_stops_that_command_only(self):
        session = self.session(["/threads", "/help"])
        session.runtime.chats.list.side_effect = KeyboardInterrupt
        self.run_chat(session)
        self.assertIn("Stopped.\n", session.text())
        self.assertIn(chat_session.HELP, session.text())

    def test_a_failed_reply_is_recorded_and_the_next_message_is_answered(self):
        session = self.session(["hello", "again"], [harness.Say(fail=RuntimeError("provider down")),
                                                    harness.Say("back now")])
        self.run_chat(session)
        self.assertIn("Reply failed: provider down\n", session.text())
        self.assertIn("back now", session.text())
        self.assertEqual(sorted(session.statuses()), ["done", "error"])

    def test_a_failing_room_follow_up_keeps_the_chat(self):
        session = self.session(["/room a b -- q?", "/help"])
        session.runtime.agents.get.return_value = SimpleNamespace(description="d")
        with patch.object(chat, "runners_for", side_effect=RuntimeError("no workers")):
            self.run_chat(session)
        self.assertIn("/room failed: no workers\n", session.text())
        self.assertIn(chat_session.HELP, session.text())

    def test_the_rich_view_is_settled_after_a_failed_reply(self):
        buffer = io.StringIO()
        console = make_console(file=buffer, width=80, force_terminal=True)
        renderer = RichRenderer(console)
        session = self.session([], [harness.Say(fail=RuntimeError("provider down")), harness.Say("back now")])
        box = MagicMock()
        box.read.side_effect = ["hello", "again", EOFError]
        from deep_agents_demo.ui.cli.richui import input_box
        session.lines = []
        live = []
        ready = renderer.ready

        def ready_and_note():
            live.append(renderer._live)
            ready()
        with patch.object(renderer, "ready", ready_and_note), \
                patch.object(chat, "_rich_parts", return_value=(renderer, MagicMock(), None)), \
                patch.object(input_box, "InputBox", return_value=box):
            self.rich_run(session)
        self.assertEqual(live, [None], "no live view is left drawing")
        self.assertIsNone(renderer._live)
        self.assertEqual(buffer.getvalue().count("provider down"), 1, "the renderer's line is the only one")
        self.assertNotIn("Reply failed", session.text())
        self.assertIn("back now", buffer.getvalue())

    def rich_run(self, session):
        from deep_agents_demo.ui.cli.richui import mode
        resources = MagicMock()
        resources.runs = session.store
        opened = MagicMock()
        opened.__enter__.return_value = resources
        opened.__exit__.return_value = False
        with self.raising(), patch.object(chat, "build_runtime", return_value=session.runtime), \
                patch.object(chat.Resources, "open", return_value=opened), \
                patch.object(chat, "prepare_workspace"), patch.object(mode, "use_rich", return_value=True), \
                patch("builtins.print", session._print):
            base = Settings.from_env({})
            chat.run_chat(dataclasses.replace(base, chat=dataclasses.replace(base.chat, model="m")), "alice", "c1")

    def test_a_load_that_fails_still_ends_the_chat(self):
        session = self.session(["hello"])
        with self.assertRaisesRegex(RuntimeError, "cannot load"), contextlib.redirect_stdout(io.StringIO()):
            self.run_chat(session, extra=[patch.object(chat, "build_runtime",
                                                       side_effect=RuntimeError("cannot load"))])


if __name__ == "__main__":
    unittest.main()
