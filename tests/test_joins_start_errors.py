"""J2: a settings or key error (SettingsError) from opening a feature ends a one-shot command with one line."""
import unittest

from support.start_errors import index_docs, prompt

from deep_agents_demo.config import SettingsError

KEY = "Set EMBEDDING_API_KEY: the embeddings have no key."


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
