"""J2: a settings or key error (SettingsError) from opening a feature ends a one-shot command with one line."""
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

from deep_agents_demo.config import Settings, SettingsError
from deep_agents_demo.ui.cli import commands, repl

KEY = "Set EMBEDDING_API_KEY: the embeddings have no key."


def settings():
    return Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"})


def outcome(run):
    """(exit code or the exception's type, stderr, stdout)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            run()
            code = None
        except SystemExit as stop:
            code = stop.code
        except Exception as error:
            code = type(error)
    return code, err.getvalue(), out.getvalue()


def prompt(opened=None, built=None):
    with patch.object(repl.Resources, "open", side_effect=opened), \
            patch.object(repl, "build_runtime", side_effect=built), patch.object(repl, "prepare_workspace"):
        return outcome(lambda: repl.run_chat(settings(), "al", "c1", prompt="hi"))


def index_docs(error):
    with patch.object(commands, "document_index", side_effect=error), patch.object(commands, "prepare_workspace"):
        return outcome(lambda: commands.index_docs(settings(), Path(".")))


class StartErrorTests(unittest.TestCase):
    def test_prompt_ends_with_one_line_on_stderr(self):
        self.assertEqual(prompt(opened=SettingsError(KEY)), (1, KEY + "\n", ""))

    def test_index_docs_ends_with_one_line_on_stderr(self):
        self.assertEqual(index_docs(SettingsError(KEY)), (1, KEY + "\n", ""))

    def test_the_line_cannot_add_rows_or_hide_characters(self):
        code, err, _out = prompt(opened=SettingsError("bad\nfake\u200bline"))
        self.assertEqual((code, err), (1, "bad fake\\u200bline\n"))

    def test_a_bug_keeps_its_traceback(self):
        bad_bytes = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")
        self.assertIs(prompt(opened=bad_bytes)[0], UnicodeDecodeError)
        self.assertIs(index_docs(bad_bytes)[0], UnicodeDecodeError)
        # Past opening: nothing here is a message for the user.
        self.assertIs(prompt(built=ValueError("a bug"))[0], ValueError)
        self.assertIs(prompt(opened=KeyError("a bug"))[0], KeyError)


if __name__ == "__main__":
    unittest.main()
