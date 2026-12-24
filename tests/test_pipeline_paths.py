"""/pipeline keeps Windows paths and apostrophes (A5); quotes still group words."""
import itertools
import shlex
import unittest

from deep_agents_demo.ui.cli.pipeline_command import PipelineCommand, parse_pipeline_command


def values(text):
    parsed = parse_pipeline_command("run p " + text)
    if isinstance(parsed, str):
        raise AssertionError(parsed)
    return parsed.values


class PathTests(unittest.TestCase):
    def test_unquoted_backslashes_are_kept(self):
        self.assertEqual(parse_pipeline_command(r"check --from C:\Users\me\t.json"),
                         PipelineCommand("check", from_path=r"C:\Users\me\t.json"))
        self.assertEqual(parse_pipeline_command(r"create a --from C:\Users\me\t.json").from_path,
                         r"C:\Users\me\t.json")
        self.assertEqual(values(r"folder=C:\new\data"), {"folder": r"C:\new\data"})
        self.assertEqual(values(r"f=\\server\share\x g=a\ "), {"f": r"\\server\share\x", "g": "a\\"})

    def test_apostrophes_inside_a_word_are_kept(self):
        self.assertEqual(values("text=don't"), {"text": "don't"})
        self.assertEqual(values("a=it's b=Bob's"), {"a": "it's", "b": "Bob's"})
        self.assertEqual(parse_pipeline_command(r"check --from C:\Users\O'Neil\t.json").from_path,
                         r"C:\Users\O'Neil\t.json")

    def test_double_quotes_group_words_and_keep_quoted_windows_paths(self):
        self.assertEqual(parse_pipeline_command(r'check --from "C:\my dir\t.json"').from_path,
                         r"C:\my dir\t.json")
        self.assertEqual(values(r'f="C:\new\data x" t="don' + "'" + 't stop" q="a\\"b"'),
                         {"f": r"C:\new\data x", "t": "don't stop", "q": 'a"b'})
        self.assertEqual(values('x=pre"a b"post'), {"x": "prea bpost"})

    def test_single_quotes_group_when_they_open_a_word_or_a_value(self):
        self.assertEqual(parse_pipeline_command(r"check --from 'C:\my dir\t.json'").from_path,
                         r"C:\my dir\t.json")
        self.assertEqual(values("note='a b' 'k=c d' l='[\"a\"]' s='\"3\"' u='x=y z'"),
                         {"note": "a b", "k": "c d", "l": ["a"], "s": "3", "u": "x=y z"})
        for path in (r"C:\it's here\t.json", "plain path with spaces", "a'b"):
            with self.subTest(path=path):
                self.assertEqual(parse_pipeline_command(f"check --from {shlex.quote(path)}").from_path, path)

    def test_an_unfinished_or_broken_quote_is_still_an_error(self):
        for text in ('x="oops', "x='oops", "'oops", "text='don't'", "x='a'b"):
            with self.subTest(text=text):
                self.assertIsInstance(parse_pipeline_command("run a " + text), str)

    def test_everything_without_backslashes_or_apostrophes_reads_as_before(self):
        pieces = ["a=1", " ", '"', "b c", "=", "#", "\t", "é", "[1]", "-"]
        for combination in itertools.product(pieces, repeat=4):
            text = "k=" + "".join(combination)
            try:
                before = shlex.split(text)
            except ValueError:
                before = None
            parsed = parse_pipeline_command("run p " + text)
            if before is None:
                self.assertIsInstance(parsed, str, text)
            elif all("=" in word and not word.startswith("=") for word in before):
                self.assertEqual(list(parsed.values), list(dict.fromkeys(w.split("=")[0] for w in before)), text)
            else:
                self.assertIsInstance(parsed, str, text)


if __name__ == "__main__":
    unittest.main()
