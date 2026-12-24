"""Small fixes from the review of lane A."""
import io
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import support.chat_harness as harness

from deep_agents_demo.models.events import RunError
from deep_agents_demo.persistence.chats import ChatInfo
from deep_agents_demo.persistence.outputs import OutputFile
from deep_agents_demo.ui.cli.pipeline_command import parse_pipeline_command
from deep_agents_demo.ui.cli.render import (
    format_decisions, format_files, format_run, format_runs, format_table, format_transcript)
from deep_agents_demo.ui.cli.richui.renderer import RichRenderer
from deep_agents_demo.ui.cli.richui.theme import make_console


class OneErrorLineTests(harness.Guarded):
    rich_chat = harness.rich_chat

    def test_rich_shows_a_failed_reply_once_on_one_line(self):
        screen = self.rich_chat([harness.Say(fail=RuntimeError("provider down\nsecond line of detail"))], ["hi"])
        self.assertEqual(screen.count("provider down"), 1, screen)
        self.assertNotIn("second line", screen)
        self.assertNotIn("Reply failed", screen)

    def test_two_failed_replies_are_shown_once_each(self):
        fail = harness.Say(fail=RuntimeError("provider down"))
        screen = self.rich_chat([fail, fail], ["hi", "again"])
        self.assertEqual(screen.count("provider down"), 2, screen)

    def test_an_error_the_renderer_did_not_print_still_gets_its_line(self):
        screen = self.rich_chat([], ["hi"], runners_for=MagicMock(side_effect=RuntimeError("no workers")))
        self.assertEqual(screen.count("Reply failed: no workers"), 1, screen)

    def test_an_error_with_only_blank_text_says_something_once(self):
        for text in ("", "  \n\t "):
            with self.subTest(text=text):
                screen = self.rich_chat([harness.Say(fail=RuntimeError(text))], ["hi"])
                self.assertEqual(screen.count("\u2717 the reply failed (no message)"), 1, ascii(screen))
                self.assertNotIn("Reply failed", screen)

    def test_a_command_still_prints_its_own_line(self):
        def failing_room(*_args, **_kwargs):
            raise RuntimeError("no workers")
        screen = self.rich_chat([], ["/room general-purpose researcher -- q?"], runners_for=failing_room)
        self.assertEqual(screen.count("/room failed: no workers"), 1, screen)


class UncTests(unittest.TestCase):
    def path(self, text):
        return parse_pipeline_command("check --from " + text).from_path

    def test_a_quoted_unc_path_keeps_both_backslashes(self):
        self.assertEqual(self.path(r'"\\server\share\t.json"'), r"\\server\share\t.json")
        self.assertEqual(self.path(r'"\\server\my share\t.json"'), r"\\server\my share\t.json")

    def test_the_rest_of_a_double_quoted_part_reads_as_before(self):
        self.assertEqual(self.path(r'"a\\b"'), "a\\b")
        self.assertEqual(self.path(r'"a\"b"'), 'a"b')
        self.assertEqual(self.path(r'"\"x\""'), '"x"')
        self.assertEqual(self.path(r'"C:\my dir\\"'), "C:\\my dir\\")


class OneRowTests(unittest.TestCase):
    value = "first\nfake  row\tx"

    def rows(self, text, expected):
        self.assertEqual(len(text.splitlines()), expected, text)
        self.assertIn("first fake  row x", text)

    def test_a_value_cannot_add_rows_to_a_plain_listing(self):
        value = self.value
        self.rows(format_transcript([("You", value)]), 1)
        self.rows(format_table([ChatInfo("c", 1, "", "", value)]), 2)
        self.rows(format_files([OutputFile(name="f", version=1, bytes=1, kind="md", caption=value,
                                           saved_at="2026-01-01T00:00:00+00:00", path=None)]), 2)
        run = SimpleNamespace(id="r", status="done", started_at=0.0, chat="c", model="m", prompt=value,
                              model_calls=1, input_tokens=1, output_tokens=1, seconds=1.0, parts=[])
        totals = {"model_calls": 1, "input_tokens": 1, "output_tokens": 1}
        self.rows(format_runs([run], totals), 3)
        self.rows(format_run(run), 4)
        for field in ("question", "state"):
            row = dict(at=0.0, source="s", question="q", state="t", latency_ms=1,
                       answer_json='{"answer": {"noul": 0.5}}')
            row[field] = value
            self.rows(format_decisions([SimpleNamespace(**row)]), 2)


class LiveNoticeTests(unittest.TestCase):
    def test_a_notice_drawn_inside_the_live_region_is_cleaned(self):
        console = make_console(file=io.StringIO(), width=80, force_terminal=True)
        renderer = RichRenderer(console)
        renderer._notices.append("note\x1b[1G\u202e")  # as notify() does while Live draws
        drawn = "".join(part.plain for part in renderer._parts(console, console.options))
        self.assertEqual(drawn, r"note\x1b[1G\u202e")


if __name__ == "__main__":
    unittest.main()
