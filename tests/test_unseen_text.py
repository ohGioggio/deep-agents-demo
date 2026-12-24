"""Characters nobody can see, in approvals and in file names, are shown as escapes (A7)."""
import contextlib
import dataclasses
import io
import logging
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

from deep_agents_demo.models import events as E
from deep_agents_demo.models.approvals import ApprovalRequest
from deep_agents_demo.persistence.outputs import OutputFile
from deep_agents_demo.ui.cli import commands as one_shot
from deep_agents_demo.ui.cli.loading import Notices
from deep_agents_demo.ui.cli.pipeline_command import PipelineCommands, _show_value
from deep_agents_demo.ui.cli.prompts import CliInteraction
from deep_agents_demo.ui.cli.render import CliRenderer, format_files, format_table
from deep_agents_demo.ui.cli.repl import _warn
from deep_agents_demo.ui.cli.session import COMMANDS, ChatSession
from deep_agents_demo.ui.cli.richui.input_box import InputBox
from deep_agents_demo.ui.cli.richui.interaction import RichInteraction
from deep_agents_demo.ui.cli.richui.menu import argument_items
from deep_agents_demo.ui.cli.richui.renderer import RichRenderer
from deep_agents_demo.ui.cli.richui.tables import RichTables
from deep_agents_demo.ui.cli.richui.theme import make_console

UNSEEN = [chr(c) for c in (0x200B, *range(0x2060, 0x2065), *range(0x206A, 0x2070), 0xFEFF, 0x00AD, 0x180E,
                           *range(0xFFF9, 0xFFFC), 0x2028, 0x2029, 0x200E, 0x200F, 0x061C,
                           0xE0000, 0xE0001, 0xE0020, 0xE0041, 0xE007F)]
FLAG = "\U0001F3F4\U000E0067\U000E0062\U000E0073\U000E0063\U000E0074\U000E007F"  # Scotland
KEPT = ("می\u200cروم 👨\u200d👩\u200d👧 ✔\ufe0f " + FLAG + " città Ångström 公園の地図 "
        "עברית العربية")
ALL = "x".join(UNSEEN)


def escape(char):
    code = ord(char)
    return f"\\x{code:02x}" if code < 256 else f"\\u{code:04x}" if code < 0x10000 else f"\\U{code:08x}"


def strict(text):
    from deep_agents_demo.ui.cli.visible import visible
    return visible(text, strict=True)


class Check(unittest.TestCase):
    longMessage = False

    def assertShown(self, out, where, flat=False):
        for char in UNSEEN:
            self.assertFalse(char in out.replace(FLAG, ""), f"{where}: {char!a} is not shown")
            self.assertTrue(escape(char) in out, f"{where}: no escape for {char!a}")
        self.assertFalse("\ufffd" in out, f"{where}: masked, not escaped")


class RuleTests(Check):
    def test_the_strict_mode(self):
        for char in UNSEEN:
            self.assertEqual(strict(f"a{char}b"), f"a{escape(char)}b", ascii(char))
        self.assertEqual(strict(KEPT), KEPT, "changed text it should keep")
        self.assertEqual(strict("a\x1b\r\nb\u202e"), "a\\x1b\nb\\u202e", "the A1 rule too")

    def test_tags_are_kept_only_inside_a_flag(self):
        for text in ("\U0001F3F4\U000E0067\U000E0062", "\U000E0067\U000E007F",
                     "\U0001F3F4\U000E007F",
                     # words smuggled inside something shaped like a flag
                     "\U0001F3F4" + "".join(chr(0xE0000 + ord(c)) for c in "delete everything") + "\U000E007F"):
            self.assertFalse(any("\U000E0000" <= c <= "\U000E007F" for c in strict(text)), ascii(text))
        self.assertEqual(strict(FLAG + FLAG), FLAG + FLAG)

    def test_prose_keeps_them(self):
        from deep_agents_demo.ui.cli.visible import visible
        self.assertEqual(visible(ALL + KEPT), ALL + KEPT)


def rich(width=4000):
    out = io.StringIO()
    return make_console(file=out, width=width, force_terminal=False), out


class ApprovalTests(Check):
    def test_every_part_of_an_approval_in_both_interfaces(self):
        for field in ("summary", "diff", "full", "title"):
            for where in ("plain", "rich"):
                if where == "plain" and field == "title":
                    continue  # the plain interface shows no title
                fields = dict(title="t", summary="s", diff="+d", full="f")
                fields[field] = ALL + " " + KEPT if field != "diff" else "+" + ALL + " " + KEPT
                answers = iter(["d", "f", "a"])
                if where == "plain":
                    said = []
                    ui = CliInteraction(ask=lambda _p: next(answers), say=said.append)
                    text = lambda: "\n".join(said)
                else:
                    console, out = rich()
                    ui = RichInteraction(console, ask=lambda _p: next(answers))
                    text = out.getvalue
                ui.decide(ApprovalRequest(**fields))
                self.assertShown(text(), f"{where} {field}")
                if field != "title":
                    for kept in ("می\u200cروم", FLAG, "公園の地図"):
                        self.assertTrue(kept in text(), f"{where} {field}: {kept!a}")

    def test_the_choices_in_both_interfaces(self):
        for where in ("plain", "rich"):
            asked = []

            def ask(prompt):
                asked.append(prompt)
                return ""
            ui = CliInteraction(ask=ask) if where == "plain" else RichInteraction(rich()[0], ask=ask)
            ui.choose(ALL, ())
            ui.ask(ALL)
            for prompt in asked:
                self.assertShown(prompt, where)


def a_file(name):
    return OutputFile(name=name, version=1, bytes=1, kind="md", caption="c",
                      saved_at="2026-01-01T00:00:00+00:00", path=None)


class FileNameTests(Check):
    name = ALL + " " + KEPT + ".md"

    def both(self, out, where):
        self.assertShown(out, where)
        for kept in ("می\u200cروم", "👨\u200d👩\u200d👧", FLAG, "Ångström", "公園の地図"):
            self.assertTrue(kept in out, f"{where}: {kept!a} changed")

    def test_the_file_listings(self):
        self.both(format_files([a_file(self.name)], Path("dir" + ALL)), "plain list")
        console, out = rich()
        RichTables(console).files([a_file(self.name)], Path("dir" + ALL))
        self.both(out.getvalue(), "rich list")
        for where, folder in (("plain folder", True), ("rich folder", False)):
            if folder:
                self.assertShown(format_files([a_file("f")], Path("dir" + ALL)), where)
            else:
                console, out = rich()
                RichTables(console).files([a_file("f")], Path("dir" + ALL))
                self.assertShown(out.getvalue(), where)

    def test_delivered_file_lines(self):
        event = E.FileEvent("pipeline", self.name, 1, "md", 1, "", "p/" + ALL)
        lines = []
        CliRenderer(write=lines.append).emit(event)
        self.both(lines[0], "plain event")
        console, out = rich()
        renderer = RichRenderer(console)
        renderer.emit(event)
        renderer.close()
        self.both(out.getvalue(), "rich pipeline file")
        console, out = rich()
        renderer = RichRenderer(console)
        renderer.emit(E.RunStarted("r", "main"))
        renderer.emit(E.ToolCallStart("r", "c", "send_file", {}))
        renderer.emit(dataclasses.replace(event, label="main"))
        renderer.emit(E.ToolCallEnd("r", "c", "send_file", "ok", "sent", 1.0))
        renderer.close()
        self.both(out.getvalue(), "rich timeline")
        self.both(_show_value({"name": self.name, "version": 1}), "pipeline output")

    def test_attachment_notices_and_the_listing(self):
        name = "".join(UNSEEN) + " می\u200cروم.md"  # under the 80 characters a notice shows
        said = []
        record = {"id": "a1", "name": name, "kind": "md", "bytes": 1, "markdown": None}

        def attach(path, on_convert=None):
            on_convert(name)
            return record
        service = SimpleNamespace(attach=attach, list=lambda: [record], note=None)
        session = ChatSession(MagicMock(), "c", say=said.append, attachments=service)
        session.attach("C:/dir" + ALL + "/f.md")
        session.handle("/attachments")
        for line, where in zip(said, ("converting", "attached", "/attachments")):
            self.assertShown(line, where)
            self.assertTrue("می\u200cروم" in line, where)

        def refuse(path, on_convert=None):
            raise ValueError("No file " + self.name)
        service.attach = refuse
        said.clear()
        session.attach("f.md")
        self.both(said[0], "not attached")

    def test_an_image_path_a_missing_file_and_a_warning(self):
        said = []
        outputs = MagicMock()
        outputs.diff.side_effect = ValueError("No file named " + ALL)
        session = ChatSession(MagicMock(), "c", say=said.append, outputs=outputs)
        session.handle("/files diff x")
        self.assertShown(said[0], "diff error")
        outputs.diff.side_effect = None
        outputs.diff.return_value = f"--- {ALL} v1\n+++ {ALL} v2\n@@ -1 +1 @@\n-a\n+b"
        said.clear()
        session.handle("/files diff x")
        self.assertShown(said[0], "diff header")
        commands = PipelineCommands(MagicMock(), session, MagicMock())
        said.clear()
        with self.assertRaises(ValueError) as caught:
            commands._read("missing" + ALL)
        self.assertShown(str(caught.exception), "missing pipeline file")
        screen = io.StringIO()
        with contextlib.redirect_stdout(screen), contextlib.redirect_stderr(screen):
            notices = Notices()
            notices.warn("skipped " + ALL)
            notices.release()
            notices.say("skipped " + ALL)
        self.assertShown(screen.getvalue(), "notices")

    def test_the_input_box_shows_them_in_file_menus_and_the_sent_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = "a\u200bb\u00ad.png"
            (Path(tmp) / name).write_bytes(b"x")
            for command in ("/attach", "/image"):
                _title, items = argument_items(command, "", [], [], tmp)
                self.assertEqual(items[0].label, "a\\u200bb\\xad.png")
                self.assertEqual(items[0].value, name, "what is put in the box is the real name")
        console, out = rich()
        InputBox.echo(SimpleNamespace(console=console), "c", "/attach " + ALL)
        self.assertShown(out.getvalue(), "echo")
        console, out = rich()
        InputBox.echo(SimpleNamespace(console=console), "c", "say " + ALL[:1] + "x")
        self.assertTrue(UNSEEN[0] in out.getvalue(), "an ordinary message is prose")


    def test_an_agents_source_is_a_path(self):
        rows = [{"name": "critic", "tools": "all", "model": "m", "source": "dir" + ALL, "overrides": "o" + ALL,
                 "description": "d"}]
        said = []
        ChatSession(MagicMock(), "c", say=said.append, agents=SimpleNamespace(overview=lambda: rows)).handle(
            "/agents")
        self.assertShown(said[0], "plain agents")
        console, out = rich(20000)
        RichTables(console).agents(rows)
        self.assertShown(out.getvalue(), "rich agents")

    def test_chat_folder_problems(self):
        chats, folders = MagicMock(), MagicMock()
        chats.info.return_value = SimpleNamespace(turns=1)
        folders.delete.return_value = ["could not remove " + ALL]
        said = []
        ChatSession(chats, "c", ask=lambda _p: "y", say=said.append, folders=folders).handle("/delete other")
        self.assertShown(said[-1], "folder problem")

    def test_the_grey_rest_of_a_file_name_in_the_box(self):
        out = io.StringIO()
        output = Vt100_Output(out, lambda: Size(rows=24, columns=80), term="xterm", enable_cpr=False)
        with tempfile.TemporaryDirectory() as tmp, create_pipe_input() as pipe, \
                create_app_session(input=pipe, output=output):
            (Path(tmp) / "a\u200bb.png").write_bytes(b"x")
            box = InputBox(COMMANDS, list, list, Path(tmp) / "history", "c", cwd=tmp)
            timers = [threading.Timer(0.5, pipe.send_text, ["/attach a"]),
                      threading.Timer(1.1, pipe.send_text, ["\x1b"]), threading.Timer(1.6, pipe.send_text, ["\r"])]
            for timer in timers:
                timer.start()
            try:
                box.read()
            finally:
                for timer in timers:
                    timer.cancel()
        self.assertFalse("\u200b" in out.getvalue(), "drawn unseen")

    def test_a_removed_diff_line_that_looks_like_a_header_is_text(self):
        outputs = MagicMock()
        outputs.diff.return_value = "--- n v1\n+++ n v2\n@@ -1 +1 @@\n--- a\u200f\n+b"
        said = []
        ChatSession(MagicMock(), "c", say=said.append, outputs=outputs).handle("/files diff n")
        self.assertTrue("--- a\u200f" in said[0], "a body line was treated as a header")

    def test_one_shot_paths(self):
        settings = MagicMock()
        folder = MagicMock()
        folder.resolve.return_value.__str__ = lambda _self: "docs" + ALL
        screen = io.StringIO()
        with patch.object(one_shot, "prepare_workspace"), patch.object(one_shot, "document_index") as index, \
                contextlib.redirect_stdout(screen):
            index.return_value.index.return_value = 1
            one_shot.index_docs(settings, folder)
        self.assertShown(screen.getvalue(), "index")
        said = []
        settings = SimpleNamespace(sandbox=SimpleNamespace(provider="openshell", isolation="chat"))
        with patch("deep_agents_demo.features.sandbox.tidy.make_plan"), \
                patch("deep_agents_demo.features.sandbox.tidy.describe", return_value=["mv " + ALL]):
            one_shot.tidy_openshell_sandbox(settings, "al", dry_run=True, say=said.append, setup=MagicMock())
        self.assertShown(said[0], "tidy")

    def test_a_path_in_the_box_after_attach_is_not_drawn_unseen(self):
        out = io.StringIO()
        output = Vt100_Output(out, lambda: Size(rows=24, columns=80), term="xterm", enable_cpr=False)
        typed = "/attach no\u200bsuch"
        with tempfile.TemporaryDirectory() as tmp, create_pipe_input() as pipe, \
                create_app_session(input=pipe, output=output):
            box = InputBox(COMMANDS, list, list, Path(tmp) / "history", "c", cwd=tmp)
            timers = [threading.Timer(0.5, pipe.send_text, [typed]), threading.Timer(1.1, pipe.send_text, ["\r"])]
            for timer in timers:
                timer.start()
            try:
                line = box.read()
            finally:
                for timer in timers:
                    timer.cancel()
        self.assertTrue(line == typed, "what is sent is untouched")
        self.assertFalse("\u200b" in out.getvalue(), "drawn unseen in the box")
        self.assertTrue("\ufffd" in out.getvalue())


# ---- every strict place, one invisible character through each ---------------------------------
ZW, SHOWN = "a\u200bb", "a\\u200bb"


def streams(call):
    """What ``call`` prints on stdout and stderr (a usage error's exit included)."""
    screen = io.StringIO()
    with contextlib.redirect_stdout(screen), contextlib.redirect_stderr(screen), contextlib.suppress(SystemExit):
        call()
    return screen.getvalue()


def session_says(act, **parts):
    said = []
    chats = parts.pop("chats", None) or MagicMock()
    session = ChatSession(chats, "c", ask=lambda _p: "y", say=said.append, **parts)
    act(session)
    return "\n".join(said)


def image_attached():
    uploads = MagicMock()
    uploads.attach.return_value.describe.return_value = ZW
    return session_says(lambda s: s.attach("x.png"), uploads=uploads)


def image_refused():
    from deep_agents_demo.features.images.uploads import ImageError
    uploads = MagicMock()
    uploads.attach.side_effect = ImageError(ZW)
    return session_says(lambda s: s.attach("x.png"), uploads=uploads)


def not_stored():
    uploads, service = MagicMock(), MagicMock()
    uploads.attach.return_value = SimpleNamespace(describe=lambda: "i")
    service.attach.side_effect = ValueError(ZW)
    return session_says(lambda s: s.attach("x.png"), uploads=uploads, attachments=service)


def renamed():
    folders = MagicMock()
    folders.blocked.return_value = None
    folders.rename.return_value = [ZW]
    return session_says(lambda s: s.handle("/rename d"), folders=folders)


def rename_blocked():
    folders = MagicMock()
    folders.blocked.return_value = ZW
    return session_says(lambda s: s.handle("/rename d"), folders=folders)


def one_shot_folders(command, *args, broken=False, **kwargs):
    folders = MagicMock()
    folders.blocked.return_value = None
    folders.delete.return_value = folders.rename.return_value = [ZW]
    history = MagicMock()
    history.return_value.chats.info.return_value = SimpleNamespace(turns=1)
    settings = SimpleNamespace(sandbox=SimpleNamespace(provider="local", isolation="chat"))
    reach = MagicMock(side_effect=OSError(ZW)) if broken else MagicMock(return_value=folders)
    with patch.object(one_shot, "history_runtime", history), patch.object(one_shot, "chat_folders", reach):
        return streams(lambda: command(settings, "al", *args, **kwargs))


def index_warning():
    def index(_settings, warn):
        warn(ZW)
        return MagicMock()
    folder = MagicMock()
    with patch.object(one_shot, "prepare_workspace"), patch.object(one_shot, "document_index", index):
        return streams(lambda: one_shot.index_docs(MagicMock(), folder))


def usage_error(settings_fail):
    from deep_agents_demo.ui.cli import main as cli
    failing = {"side_effect": ValueError(ZW)} if settings_fail else {"return_value": MagicMock()}
    hook, formatter = sys.excepthook, logging.lastResort.formatter
    try:
        with patch.object(cli, "load_dotenv"), patch.object(cli.Settings, "from_env", **failing), \
                patch.object(cli, "dispatch", side_effect=cli.UsageError(ZW)):
            return streams(lambda: cli.main([]))
    finally:
        sys.excepthook = hook
        logging.lastResort.setFormatter(formatter)


def run_error_line():
    result = SimpleNamespace(run_id="r", status="failed", error={"message": ZW}, outputs={})
    return "\n".join(PipelineCommands._summary(result))


def load_notice(method, released):
    notices = Notices()

    def call():
        if released:
            notices.release()
        getattr(notices, method)(ZW)
        notices.release()
    return streams(call)


def plain_tool_call():
    event = E.MessageEvent("main", "model", "ai", "", ({"name": "rm", "args": {}, "id": "1"},),
                           pretty="== Ai ==\nTool Calls:\n  delete (1)\n  Args:\n    path: " + ZW)
    lines = []
    CliRenderer(write=lines.append).emit(event)
    return "\n".join(lines)


def rich_tool_line(verbose):
    console, out = rich()
    renderer = RichRenderer(console, verbose)
    renderer.emit(E.RunStarted("r", "main"))
    args = {"path": "x" if verbose else ZW, "other": ZW if verbose else "x"}
    renderer.emit(E.ToolCallStart("r", "c", "delete", args))
    renderer.emit(E.ToolCallEnd("r", "c", "delete", "ok", "done", 1.0))
    renderer.close()
    return out.getvalue()


PLACES = (
    ("warnings", lambda: streams(lambda: _warn(ZW))),
    ("image attached", image_attached),
    ("image refused", image_refused),
    ("not stored as a file", not_stored),
    ("folder problem after /rename", renamed),
    ("/rename blocked", rename_blocked),
    ("--delete-thread folders", lambda: one_shot_folders(one_shot.delete_thread, "c", yes=True)),
    ("--rename-thread folders", lambda: one_shot_folders(one_shot.rename_thread, "c", "d")),
    ("folders unreachable", lambda: one_shot_folders(one_shot.delete_thread, "c", yes=True, broken=True)),
    ("index warning", index_warning),
    ("usage error", lambda: usage_error(False)),
    ("settings error", lambda: usage_error(True)),
    ("pipeline run error", run_error_line),
    ("load say, queued", lambda: load_notice("say", False)),
    ("load say, passing", lambda: load_notice("say", True)),
    ("load warn, queued", lambda: load_notice("warn", False)),
    ("load warn, passing", lambda: load_notice("warn", True)),
    ("plain tool call", plain_tool_call),
    ("rich tool line", lambda: rich_tool_line(False)),
    ("rich verbose arguments", lambda: rich_tool_line(True)),
)


class StrictPlaceTests(unittest.TestCase):
    longMessage = False

    def test_every_strict_place(self):
        loose = []  # all in one message: a failing run shows only its last lines
        for place, render in PLACES:
            out = render()
            if SHOWN not in out or ZW in out:
                loose.append(place)
        self.assertTrue(not loose, "NOT STRICT: " + "; ".join(loose))

    def test_an_answer_in_a_message_that_calls_a_tool_stays_prose(self):
        event = E.MessageEvent("main", "model", "ai", ZW, ({"name": "ls", "args": {}, "id": "1"},),
                               pretty=f"== Ai ==\n{ZW}\nTool Calls:\n  ls (1)")
        lines = []
        CliRenderer(write=lines.append).emit(event)
        self.assertTrue(ZW in "\n".join(lines))


class ProseTests(Check):
    def test_an_answer_keeps_hebrew_and_arabic_marks(self):
        text = "שלום\u200f (1) العربية\u061c 2\u200e"
        lines = []
        CliRenderer(write=lines.append).emit(E.FinalAnswerEvent(text))
        self.assertEqual(lines, [text])
        console, out = rich()
        renderer = RichRenderer(console)
        renderer.emit(E.RunStarted("r", "main"))
        renderer.emit(E.TextMessageStart("r", "m", "main"))
        renderer.emit(E.TextMessageEnd("r", "m", text, 1, 1, False))
        renderer.close()
        for mark in ("\u200f", "\u061c", "\u200e"):
            self.assertTrue(mark in out.getvalue(), ascii(mark))
        self.assertFalse("\\u" in out.getvalue())


if __name__ == "__main__":
    unittest.main()
