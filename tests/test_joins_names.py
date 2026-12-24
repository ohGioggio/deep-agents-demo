"""J1: a new chat can't be given a name that can't be a folder; an old one still opens."""
import contextlib
import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from deep_agents_demo.config import Paths, Settings
from deep_agents_demo.ui.cli import commands
from deep_agents_demo.ui.cli import main as cli
from deep_agents_demo.ui.cli import session as chat_session

BAD = ("nul", "NUL.txt", "com1", "a.")


def session(exists):
    chats = MagicMock()
    chats.user = "al"
    chats.exists.return_value = exists
    chats.info.return_value.turns = 1
    said = []
    built = chat_session.ChatSession(chats, "c1", say=lambda *a, **k: said.append(" ".join(map(str, a))))
    return built, said


class NewCommandTests(unittest.TestCase):
    def test_new_refuses_and_says_why(self):
        wrong = []
        for name in BAD:
            chat, said = session(exists=False)
            chat.handle(f"/new {name}")
            text = "\n".join(said)
            if chat.current != "c1" or "Windows" not in text and "dot" not in text or "project-notes" not in text:
                wrong.append((name, chat.current, text))
        self.assertEqual(wrong, [])

    def test_an_old_chat_with_such_a_name_still_opens(self):
        chat, said = session(exists=True)
        chat.handle("/new nul")
        self.assertIn("already exists", "\n".join(said))
        chat.handle("/switch nul")
        self.assertEqual(chat.current, "nul")


class ThreadFlagTests(unittest.TestCase):
    def dispatch(self, name, *patches):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        base = Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"})
        settings = dataclasses.replace(base, paths=Paths(data=root / "data", workspace=root / "ws",
                                                         checkpoints=root / "data" / "c.sqlite"))
        _parser, args = cli.parse_args(["--thread", name])
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            run = stack.enter_context(patch.object(cli, "run_chat"))
            cli.dispatch(settings, args)
        return run

    def test_a_new_one_is_refused_and_says_why(self):
        wrong = []
        for name in BAD:
            try:
                self.dispatch(name)
                wrong.append((name, "accepted"))
            except commands.UsageError as error:
                if "project-notes" not in str(error):
                    wrong.append((name, str(error)))
        self.assertEqual(wrong, [])

    def test_an_old_chat_with_such_a_name_still_opens(self):
        runtime = MagicMock()
        runtime.chats.exists.return_value = True
        run = self.dispatch("nul", patch.object(commands, "history_runtime", return_value=runtime))
        run.assert_called_once()

    def test_an_ordinary_name_opens_no_history_first(self):
        with patch.object(commands, "history_runtime") as history:
            self.dispatch("notes")
        history.assert_not_called()


if __name__ == "__main__":
    unittest.main()
