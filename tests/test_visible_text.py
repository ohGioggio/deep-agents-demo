"""Text from the model, tools and files can't hide or rewrite what is on screen (A1): control and
bidi characters are shown as escapes, in the plain and in the Rich UI."""
import contextlib
import io
import logging
import re
import sys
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
from prompt_toolkit.utils import get_cwidth

from deep_agents_demo.config import Settings
from deep_agents_demo.core.approvals import Approvals
from deep_agents_demo.features.guardrails.feature import Guardrails
from deep_agents_demo.models import events as E
from deep_agents_demo.models.approvals import ApprovalRequest
from deep_agents_demo.persistence.chats import ChatInfo
from deep_agents_demo.persistence.outputs import OutputFile
from deep_agents_demo.ui.cli import commands, prompts, repl, session as chat_session
from deep_agents_demo.ui.cli import main as cli
from deep_agents_demo.ui.cli.loading import Notices
from deep_agents_demo.ui.cli.prompts import CliInteraction
from deep_agents_demo.ui.cli.render import CliRenderer, format_files, format_table, format_transcript
from deep_agents_demo.ui.cli.richui.input_box import InputBox
from deep_agents_demo.ui.cli.richui.interaction import RichInteraction
from deep_agents_demo.ui.cli.richui.menu import MenuItem
from deep_agents_demo.ui.cli.richui.renderer import RichRenderer
from deep_agents_demo.ui.cli.richui.tables import RichTables
from deep_agents_demo.ui.cli.richui.theme import make_console

BIDI = [chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))]
# Sequences Rich never writes itself: cursor column, clipboard write, a C1 CSI, a bidi override.
HOSTILE = "\x1b[1G\x1b]52;c;aGk=\x07\x9b2K\u202e"
RAW = ("\x1b[1G", "\x1b]52", "\x9b", "\u202e", "\x07")


def visible(text):
    from deep_agents_demo.ui.cli.visible import visible as function
    return function(text)


class VisibleTests(unittest.TestCase):
    longMessage = False

    def test_every_hidden_character_becomes_an_escape(self):
        hidden = [chr(c) for c in (*range(0x00, 0x09), *range(0x0B, 0x20), *range(0x7F, 0xA0))] + BIDI
        for char in hidden:
            code = ord(char)
            expected = f"a\\x{code:02x}b" if code < 256 else f"a\\u{code:04x}b"
            self.assertEqual(visible(f"a{char}b"), expected, hex(code))

    def test_everything_else_is_unchanged(self):
        kept = ("plain\n\ttext città naïve 公园 👩‍👩‍👧 ✔️ ┌─┐│ … \\x1b "
                "\xa0\u200d\u2029\u202f\u2065\u206a")
        self.assertEqual(visible(kept), kept, "changed text it should keep")

    def test_crlf_becomes_lf_and_a_lone_cr_is_shown(self):
        self.assertEqual(visible("a\r\nb"), "a\nb")
        self.assertEqual(visible("a\rb\r"), "a\\x0db\\x0d")
        self.assertEqual(visible("a\r\r\nb"), "a\\x0d\nb")
        self.assertEqual(visible(visible("a\r\r\n\x1b")), visible("a\r\r\n\x1b"))


class Check(unittest.TestCase):
    longMessage = False

    def assertSafe(self, out, where="", shown=r"\x1b[1G"):
        for raw in RAW:
            self.assertFalse(raw in out, f"{where}: {raw!a} reached the screen")
        # The console's backstop is not the way out: a place that forgot to clean shows it.
        self.assertFalse("\ufffd" in out, f"{where}: a character was masked instead of shown as an escape")
        if shown:
            self.assertTrue(shown in out, f"{where}: the escape is not shown")


def rich(width=200):
    out = io.StringIO()
    return make_console(file=out, width=width, force_terminal=True), out


class ApprovalTests(Check):
    command = "rm -rf /work \x1b[1G\x1b[2K  Command: rm build/tmp.log"
    request = {"action_requests": [{"name": "execute", "args": {"command": command}}]}

    def test_a_command_cannot_hide_itself_in_either_ui(self):
        said = []
        plain = CliInteraction(ask=lambda _p: "r", say=said.append)
        console, out = rich(100)
        for where, ui, text in (("plain", plain, lambda: "".join(said)),
                                ("rich", RichInteraction(console, ask=lambda _p: "r"), out.getvalue)):
            Approvals(Guardrails().preview, ui).decide(self.request)
            self.assertFalse("\x1b[2K" in text(), where)
            self.assertFalse("\x1b[1G" in text(), where)
            self.assertTrue("rm -rf /work" in text(), where)
            self.assertTrue(r"\x1b[2K" in text(), where)

    def test_the_call_that_runs_is_untouched(self):
        args = {"command": self.command}
        request = {"action_requests": [{"name": "execute", "args": args}]}
        answer = Approvals(Guardrails().preview, CliInteraction(ask=lambda _p: "a", say=lambda _t: None)).decide(request)
        self.assertEqual(answer["decisions"][0]["type"], "approve")
        self.assertEqual(args, {"command": self.command})

    def test_summary_title_diff_full_and_prompts(self):
        def request():
            return ApprovalRequest(title="t" + HOSTILE, summary="s" + HOSTILE, diff="+d" + HOSTILE,
                                   full="f" + HOSTILE)
        for where in ("plain", "rich"):
            answers = iter(["d", "f", "a"])
            prompts = []

            def ask(prompt):
                prompts.append(prompt)
                return next(answers, "")
            if where == "plain":
                said = []
                ui = CliInteraction(ask=ask, say=said.append)
                text = lambda: "\n".join(said)
            else:
                console, out = rich()
                ui = RichInteraction(console, ask=ask)
                text = out.getvalue
            ui.decide(request())
            for marker in "tsdf" if where == "rich" else "sdf":
                self.assertTrue(marker in text(), where + marker)
            self.assertSafe(text(), where)
            self.assertEqual(text().count("]52"), 4 if where == "rich" else 3, where)
            ui.choose("c" + HOSTILE, ())
            ui.ask("q" + HOSTILE)
            self.assertSafe("".join(prompts), where + " prompts")


def every_event():
    """Each event with the hostile payload in every text it carries."""
    h = HOSTILE
    return [
        E.RunStarted("root", "main" + h), E.RunStarted("sub", "sub" + h, "root"),
        E.MessageEvent("l" + h, "n" + h, "ai", "t", pretty="pretty" + h),
        E.NoticeEvent("notice" + h), E.FinalAnswerEvent("final" + h),
        E.FileEvent("pipeline", "file" + h, 1, "md", 3, "cap" + h, "path" + h),
        E.TodosEvent(({"content": "todo" + h, "status": "pending"},)),
        E.StateSnapshot(({"content": "snap" + h, "status": "pending"},)),
        E.ToolCallStart("root", "c1", "tool" + h, {"arg": "value" + h}),
        E.ApprovalRequested("root", "c1", "tool" + h),
        E.ToolCallEnd("root", "c1", "tool" + h, "error", "summary" + h, 1.0, "result" + h),
        E.ToolCallStart("root", "c2", "send_file", {"name": "n" + h}),
        E.FileEvent("main", "sent" + h, 1, "md", 3, "cap" + h, "path" + h),
        E.ToolCallEnd("root", "c2", "send_file", "ok", "s" + h, 1.0, "r"),
        E.ToolCallStart("root", "c3", "task", {"description": "d" + h}),
        E.SubagentStarted("child", "root", "agent" + h, "c3"),
        E.TextMessageStart("child", "m0", "agent" + h),
        E.TextMessageEnd("child", "m0", "subanswer" + h, 1, 1, False),
        E.SubagentFinished("child", "ok"),
        E.ToolCallEnd("root", "c3", "task", "ok", "done", 1.0),
        E.TextMessageStart("root", "m1", "title" + h),
        E.TextMessageContent("root", "m1", "stream" + h),
        E.TextMessageEnd("root", "m1", "", 1, 1, True),
        E.ToolCallStart("root", "c4", "run_swarm", {}),
        E.StepStarted("step", "swarm", 1, 2, "worker" + h),
        E.StepFinished("step", "swarm", 1, "failed", 1, 1.0, 1, 1, "reason" + h),
        E.ToolCallEnd("root", "c4", "run_swarm", "ok", "done", 1.0),
        E.StepStarted("node:a", "pipeline", 1, 1, "node" + h + " (op)"),
        E.StepFinished("node:a", "pipeline", 1, "ok", 1, 1.0, 0, 0),
        E.StepStarted("turn", "room", 1, 2, "speaker" + h),
        E.TextMessageStart("turn", "m2", "room"), E.TextMessageContent("turn", "m2", "said" + h),
        E.TextMessageEnd("turn", "m2", "said" + h, 1, 1, False),
        E.StepFinished("turn", "room", 1, "done", 1, 1.0, 1, 1),
        E.TextMessageStart("root", "m3", "answer" + h),
        E.TextMessageContent("root", "m3", "half\x1b"), E.TextMessageContent("root", "m3", "[1G\r"),
        E.TextMessageContent("root", "m3", "\nnext\u202e"),
        E.TextMessageEnd("root", "m3", "", 1, 1, False),
        E.RunError("root", "main", "error" + h),
    ]


class RendererTests(Check):
    def test_no_event_text_reaches_the_plain_screen_raw(self):
        lines = []
        renderer = CliRenderer(write=lines.append)
        for event in every_event():
            renderer.emit(event)
        out = "\n".join(lines)
        self.assertSafe(out, "plain")
        for marker in ("pretty", "notice", "final", "file", "todo", "node"):
            self.assertTrue(marker in out, marker)

    def test_no_event_text_reaches_the_rich_screen_raw(self):
        console, out = rich()
        renderer = RichRenderer(console, verbose=True)
        for event in every_event():
            renderer.emit(event)
        renderer.close()
        text = out.getvalue()
        self.assertSafe(text, "rich")
        for marker in ("notice", "value", "result", "summary", "sent", "subanswer", "answer", "worker",
                       "reason", "node", "speaker", "said", "half", "next", "error", "snap"):
            self.assertTrue(marker in text, marker)

    def test_a_sequence_split_between_pieces_is_shown(self):
        console, out = rich()
        renderer = RichRenderer(console)
        renderer.emit(E.RunStarted("r", "main"))
        renderer.emit(E.TextMessageStart("r", "m", "main"))
        for piece in ("before\x1b", "[1G after\r", "\nline\u202e"):
            renderer.emit(E.TextMessageContent("r", "m", piece))
        renderer.emit(E.TextMessageEnd("r", "m", "", 1, 1, False))
        renderer.close()
        text = out.getvalue()
        self.assertSafe(text, "split", shown=r"before\x1b[1G after")
        self.assertFalse(r"\x0d" in text, "a CRLF split in two is a line break")

    def test_entities_that_markdown_decodes_are_not_shown_raw(self):
        console, out = rich()
        renderer = RichRenderer(console)
        renderer.emit(E.RunStarted("r", "main"))
        renderer.emit(E.TextMessageStart("r", "m", "main"))
        renderer.emit(E.TextMessageEnd("r", "m", "evil&#x202E;txt &#x2066;x", 1, 1, False))
        renderer.close()
        self.assertFalse(any(c in out.getvalue() for c in BIDI), "bidi decoded from an entity")
        self.assertTrue("evil" in out.getvalue())

    def test_link_and_image_targets_carry_no_hidden_character(self):
        console, out = rich()
        console.legacy_windows = False  # else Rich draws no hyperlinks on Windows
        renderer = RichRenderer(console)
        renderer.emit(E.RunStarted("r", "main"))
        renderer.emit(E.TextMessageStart("r", "m", "main"))
        text = " ".join(f"[link{i}](http://x/a{ref}b) ![img{i}](http://x/c{ref}d) <http://x/e{ref}f>"
                        for i, ref in enumerate(("&#x0D;", "&#x1B;", "&#x07;", "&#x9B;", "&#x202E;", "&#x2066;",
                                                 "\x1b\\", "\x07", "\u202e")))
        renderer.emit(E.TextMessageEnd("r", "m", text, 1, 1, False))
        renderer.close()
        screen = out.getvalue()
        targets = re.findall(r"\x1b\]8;[^;]*;(.*?)\x1b\\", screen, re.S)
        self.assertTrue(any(targets), "no link was drawn")
        for target in targets:
            self.assertFalse(re.search("[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", target),
                             f"a link target carries {target!a}")
        for raw in ("\x07", "\x9b", "\u202e", "\u2066"):
            self.assertFalse(raw in screen, f"{raw!a} reached the screen")

    def test_notices(self):
        console, out = rich()
        renderer = RichRenderer(console)
        written = []
        with patch("os.write", lambda _fd, data: written.append(data.decode())), \
                patch.object(sys, "stderr", MagicMock()):
            renderer.notify("n" + HOSTILE)
        self.assertSafe("".join(written), "notify")
        for where, call in (("say", lambda: Notices.say), ("warn", lambda: Notices.warn)):
            notices = Notices()
            call()(notices, "queued" + HOSTILE)
            screen = io.StringIO()
            with contextlib.redirect_stdout(screen), contextlib.redirect_stderr(screen):
                notices.release()
                call()(notices, "passed" + HOSTILE)
            self.assertSafe(screen.getvalue(), where)

    def test_the_apps_colours_and_a_table_stay(self):
        console, out = rich()
        ui = RichInteraction(console, ask=lambda _p: "a")
        ui.decide(ApprovalRequest("t", "s", "-a\n+b", "full"))
        console.print("é 公园 👍 ┌─┐")
        self.assertTrue("\x1b[" in out.getvalue())
        self.assertTrue("é 公园 👍 ┌─┐" in out.getvalue())


class ListingTests(Check):
    chats = [ChatInfo("c" , 1, "2026-01-01T00:00:00+00:00", "first" + HOSTILE, "last" + HOSTILE)]
    files = [OutputFile(name="f" + HOSTILE, version=1, bytes=1, kind="md", caption="cap" + HOSTILE,
                        saved_at="2026-01-01T00:00:00+00:00", path=None)]
    agents = [{"name": "a" + HOSTILE, "tools": "t" + HOSTILE, "model": "m" + HOSTILE, "source": "s" + HOSTILE,
               "overrides": "o" + HOSTILE, "description": "d" + HOSTILE}]
    a_run = SimpleNamespace(id="r", status="done", started_at=0.0, chat="c" + HOSTILE, model="m" + HOSTILE,
                          prompt="p" + HOSTILE, model_calls=1, input_tokens=1, output_tokens=1, seconds=1.0,
                          parts=[SimpleNamespace(part="1", parent=None, kind="k", label="l" + HOSTILE,
                                                 model_calls=1, input_tokens=1, output_tokens=1, seconds=1.0,
                                                 status="done")])
    decisions = [SimpleNamespace(at=0.0, source="s" + HOSTILE, question="q" + HOSTILE, state="st" + HOSTILE,
                                 latency_ms=1, answer_json='{"answer": {"choice": "\\u001b[1G\\u202e"}}')]

    def test_plain_listings_and_transcripts(self):
        for where, text in (("threads", format_table(self.chats)), ("files", format_files(self.files)),
                            ("history", format_transcript([("You", "x" + HOSTILE)]))):
            self.assertSafe(text, where)

    def test_rich_listings(self):
        for name, args in (("threads", (self.chats, "c")), ("files", (self.files, Path("in" + HOSTILE))),
                           ("agents", (self.agents,)), ("runs", ([self.a_run], {
                               "model_calls": 1, "input_tokens": 1, "output_tokens": 1})),
                           ("run", (self.a_run,)), ("decisions", (self.decisions,)),
                           ("diff", ("+x" + HOSTILE,))):
            out = io.StringIO()
            tables = RichTables(make_console(file=out, width=400, force_terminal=True))
            getattr(tables, name)(*args)
            self.assertSafe(out.getvalue(), name)

    def test_one_shot_commands(self):
        for name, patches, call in (
                ("show-thread", {"history_runtime": MagicMock()},
                 lambda: commands.show_thread(Settings.from_env({}), "al", "c")),
                ("list-decisions", {"DecisionLog": MagicMock()},
                 lambda: commands.list_decisions(SimpleNamespace(paths=SimpleNamespace(data=Path(__file__).parent)),
                                                 "al"))):
            if name == "show-thread":
                chats = patches["history_runtime"].return_value.chats
                chats.transcript.return_value = [("You", "x" + HOSTILE)]
            else:
                patches["DecisionLog"].return_value.recent.return_value = self.decisions
            out = io.StringIO()
            with patch.multiple(commands, **patches), patch.object(Path, "exists", return_value=True), \
                    contextlib.redirect_stdout(out):
                call()
            self.assertSafe(out.getvalue(), name)

    def test_tidy_lines_and_errors_from_the_sandbox(self):
        said = []
        setup = MagicMock()
        settings = Settings.from_env({"SANDBOX_PROVIDER": "openshell"})
        with patch("deep_agents_demo.features.sandbox.tidy.make_plan"), \
                patch("deep_agents_demo.features.sandbox.tidy.describe", return_value=["mv " + HOSTILE]):
            commands.tidy_openshell_sandbox(settings, "al", dry_run=True, say=said.append, setup=setup)
        self.assertSafe("\n".join(said), "tidy")
        err = io.StringIO()
        with patch.object(cli, "load_dotenv"), patch.object(cli.Settings, "from_env", return_value=settings), \
                patch.object(cli, "dispatch", side_effect=commands.UsageError("bad " + HOSTILE)), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            cli.main([])
        self.assertSafe(err.getvalue(), "usage error")


class SessionTests(Check):
    def test_everything_a_command_says(self):
        said, warned = [], []
        chats = MagicMock()
        chats.exists.return_value = True
        chats.transcript.return_value = [("You", "x" + HOSTILE)]
        session = chat_session.ChatSession(chats, "c", say=said.append, fail=warned.append)
        session.handle("/history")
        session.handle("/nope" + HOSTILE)
        session.say("s" + HOSTILE)
        session.note("n" + HOSTILE)
        session.fail("f" + HOSTILE)
        self.assertSafe("\n".join(said), "say")
        self.assertSafe("\n".join(warned), "fail", shown=r"\x1b")

    def test_warnings_questions_and_failures(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            repl._warn("w" + HOSTILE)
        self.assertSafe(err.getvalue(), "warn")
        asked = []
        prompts.confirm("delete " + HOSTILE, ask=lambda q: asked.append(q) or "n")
        self.assertSafe(asked[0], "confirm")

    def test_the_menu_and_the_echoed_line(self):
        row = "".join(text for _s, text in InputBox._row(
            MenuItem("v", "name\u202e", "first\x1b[1G\nsecond\u2066"), False, "", 80))
        self.assertFalse(any(c in row for c in ("\x1b", "\u202e", "\u2066")), "menu row")
        self.assertEqual(row.count("\n"), 1, "one row")
        self.assertEqual(get_cwidth(row.rstrip("\n")), 82)
        console, out = rich()
        InputBox.echo(SimpleNamespace(console=console), "c", "typed" + HOSTILE)
        self.assertSafe(out.getvalue(), "echo")

    def test_what_sits_in_the_input_box(self):
        out = io.StringIO()
        output = Vt100_Output(out, lambda: Size(rows=24, columns=80), term="xterm", enable_cpr=False)
        with tempfile.TemporaryDirectory() as tmp, create_pipe_input() as pipe, \
                create_app_session(input=pipe, output=output):
            box = InputBox(chat_session.COMMANDS, list, list, Path(tmp) / "history", "c")
            timers = [threading.Timer(0.5, pipe.send_text, ["inv\u202efdp.exe"]),
                      threading.Timer(1.1, pipe.send_text, ["\r"])]
            for timer in timers:
                timer.start()
            try:
                line = box.read()
            finally:
                for timer in timers:
                    timer.cancel()
        self.assertTrue(line == "inv\u202efdp.exe", "what is sent is untouched")
        self.assertFalse("\u202e" in out.getvalue(), "bidi drawn in the box")
        self.assertTrue("\ufffd" in out.getvalue())

    def test_tracebacks_and_log_lines(self):
        err = io.StringIO()
        hook, last = sys.excepthook, logging.lastResort
        formatter = last.formatter
        self.addCleanup(setattr, sys, "excepthook", hook)
        self.addCleanup(last.setFormatter, formatter)
        settings = Settings.from_env({})
        with patch.object(cli, "load_dotenv"), patch.object(cli.Settings, "from_env", return_value=settings), \
                patch.object(cli, "dispatch"):
            cli.main([])
        with contextlib.redirect_stderr(err):
            try:
                raise RuntimeError("provider said " + HOSTILE)
            except RuntimeError as error:
                sys.excepthook(type(error), error, error.__traceback__)
            logger = logging.getLogger("deep_agents_demo.test_visible")
            handlers, logging.getLogger().handlers = logging.getLogger().handlers, []
            try:
                logger.warning("skipped %s", HOSTILE)
            finally:
                logging.getLogger().handlers = handlers
        self.assertTrue("Traceback" in err.getvalue() and "skipped" in err.getvalue())
        self.assertSafe(err.getvalue(), "stderr")


if __name__ == "__main__":
    unittest.main()
