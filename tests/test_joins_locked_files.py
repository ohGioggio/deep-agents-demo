"""J3: /files and --list-files with an outputs index another program holds."""
import contextlib
import io
import unittest
from unittest.mock import MagicMock, patch

from deep_agents_demo.config import Settings
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.ui.cli import commands, session as chat_session

LINE = "The file list can't be read right now ("
LOCKED = PermissionError(13, "Permission denied", "C:\\data\\a\u200bb\\.index.json")


class LockedFilesTests(unittest.TestCase):
    def chat(self, **broken):
        outputs = MagicMock()
        for method, error in broken.items():
            getattr(outputs, method).side_effect = error
        said = []
        chats = MagicMock()
        chats.user = "al"
        session = chat_session.ChatSession(chats, "c1", outputs=outputs,
                                   say=lambda *a, **k: said.append(" ".join(map(str, a))))
        return session, said

    def check(self, command, **broken):
        session, said = self.chat(**broken)
        try:
            handled = session.handle(command)
        except OSError:
            self.fail(f"{command}: the OSError escaped")
        text = "\n".join(said)
        self.assertEqual((handled, session.failed, len(text.splitlines())), (True, True, 1), text)
        self.assertTrue(text.startswith(LINE) and text.endswith("; try again."), text)
        self.assertIn("Permission denied", text)
        self.assertNotIn("\u200b", text)

    def test_the_listing_says_so_and_the_chat_goes_on(self):
        self.check("/files", list=LOCKED)
        self.check("/files", folder=OSError("Permission denied: in use"))

    def test_a_diff_says_so_too(self):
        self.check("/files diff notes.md", diff=LOCKED)

    def test_the_one_shot_command_exits_1(self):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(OutputStore, "list", side_effect=LOCKED), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                commands.list_files(Settings.from_env({}), "al", "c1")
            except SystemExit as stop:
                code = stop.code
            except OSError:
                code = "the OSError escaped"
        self.assertEqual((code, out.getvalue()), (1, ""))
        self.assertEqual(len(err.getvalue().splitlines()), 1, err.getvalue())
        self.assertTrue(err.getvalue().startswith(LINE), err.getvalue())


if __name__ == "__main__":
    unittest.main()
