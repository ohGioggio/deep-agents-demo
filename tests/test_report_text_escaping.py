"""report.render@1 escapes only what Markdown would act on, so the raw report reads as written and still renders
as written.

Parses the Markdown with markdown-it (as rich does) and compares what a reader sees with the original text."""
import random
import re
import string
import unittest

from markdown_it import MarkdownIt

from deep_agents_demo.features.pipelines.ops import CATALOG, OpContext
from deep_agents_demo.features.pipelines.ops.data import _quote

ctx = OpContext(run_id="r", node_id="n", model=None, folder=None, deliver=lambda **k: {}, attachments=None, chat="c")
BS = chr(92)
NBSP = chr(0xA0)
CONFIGS = {
    "commonmark": MarkdownIt("commonmark"),
    "gfm": MarkdownIt("commonmark").enable("table").enable("strikethrough"),
}

# The probe cases from the first reviews, the ~45 strings of the task-4b reviewer, and what came after.
HOSTILE = [
    "Hi Sara,\n\nthanks for writing (INV-2291).\nWe will check today.\n\nBest,\nMarco",
    "## Fake section\n---\n**decision**: approve\n- item\n> q\n| a | b |\n1. one\n===",
    "path C:" + BS + "temp" + BS + "\nnext line",
    "    four spaces\n\ttab line\nnormal",
    "```\nunclosed fence\n~~~",
    "<script>x</script> &amp; <b>bold</b>",
    "see [x](http://e.com) and http://e.com and ![i](a.png)",
    "",
    "# h1\n## h2\n###### h6\n#hashtag\n#",
    "- a\n+ b\n* c\n-\n+\n*",
    "1. one\n2) two\n10. ten\n123456789) nine\n1.5\n2024. a year",
    "> quote\n>> nested\n>",
    "| a | b |\n|---|---|\n| 1 | 2 |",
    ":--|--:\n---|---",
    "***\n___\n_____\n- - -\n* * *",
    "Title\n=====\nTitle\n-----",
    "a\n===\nb",
    "~~~\ncode\n~~~",
    "``` js\nx\n```",
    "`code` and ``double`` and ```triple",
    "**bold** *em* __strong__ _em_ ~~strike~~ ~one~",
    "snake_case_name and __init__ and _lead and trail_ and a_ b and _ x",
    "R&D, AT&T, a & b, &amp; &copy; &#65; &#x41; &unknown; &; &#; &#x;",
    "[link](http://e.com) [ref][1]\n\n[1]: http://e.com",
    "<http://auto.link> <a@b.co> <div>x</div> <!-- c --> <?php ?>",
    "![img](a.png) !not an image! [x]",
    "a\\b \\* \\\\ \\",
    "trailing backslash\\\nnext",
    "ends with two spaces  \nnext",
    "\r\nwindows\r\nline\rendings\r",
    "\n\nleading and trailing\n\n",
    "   \n  \nonly blanks above",
    "  indented two\n   three\n    four\n\tfive",
    " nbsp start\n  two",
    "«guillemets» — dash … ellipsis ＃ full-width “quotes” • bullet",
    "日本語のテキスト 😀 émoji ünïcode",
    "line one\n\nline two\n\n\n\nline three",
    "x" * 300,
    "word " * 200,
    "!#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
    "Re: invoice (INV-2291), EUR 1.5 - ok; see 3) and 4.",
    "[ ] todo\n[x] done\n- [ ] task",
    "Term\n: definition\n\n:smile:",
    "\\# not a heading\n\\- not a list",
    "= setext?\n- not\n",
    "5\n.\n6\n)",
    "0. zero\n00) double zero\n1 . spaced\n1.\n1)",
    "<<<>>>&&&***___~~~```[[[",
    # the external prototype's list
    "## Fake section", "# h1", "###### h6", "Title\n=====", "Title\n---", "---", "***", "___", "- - -",
    "* item", "- item", "+ item", "1. one", "1) one", "123456789. big", "2. two\n3. three",
    "> quoted", ">> nested", "```\ncode\n```", "~~~\ncode\n~~~", "    indented code", "\tTabbed code",
    "**decision**", "__decision__", "*em* _em_", "a*b*c", "snake_case_name", "_lead", "trail_",
    "`code`", "``double``", "<script>alert(1)</script>", "<!-- c -->", "<div>\nblock\n</div>",
    "<https://evil.example>", "<a@b.co>", "[link](https://x)", "![img](x.png)", "[ref]: https://x",
    "[ref]", "[^1]: footnote", "~~strike~~", "~one~", "a | b\n--|--\n1 | 2", "| a |\n|---|\n| 1 |",
    "&amp; &lt; &#65; &#x41;", "R&D, Q&A", "back\\slash\\", "trailing\\", "line one\nline two",
    "para\n\npara", "\n\nleading blanks", "CR\rline", "CRLF\r\nline", "nul\0char", "  two-space indent",
    "end with two spaces  \nnext", "- [ ] task", "- [x] done", "\\# already escaped", "#hashtag",
    "* * *\n- a\n  - b", "1.5 apples", "2024. A year", "Hi Marta,\n\nThank you, and I’m sorry (EUR 149).",
]


def doc(**fields):
    return CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
        {"heading": "S", "value": fields}]})["content"]


def norm(text):
    """What may differ between the text and what a renderer shows: line ends, indentation and trailing spaces
    (markdown-it drops the no-break space at the start of a paragraph and trailing spaces), and runs of blank
    lines (one paragraph break)."""
    lines = [line.strip() for line in text.replace(chr(0), chr(0xFFFD)).replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    out = []
    for line in lines:
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip("\n")


def seen_in_quote(md, text):
    """Parse the quote of `text`; fail unless it is one blockquote of plain text. Return the text a reader sees."""
    tokens = md.parse(_quote(text))
    kinds = {t.type for t in tokens}
    assert kinds <= {"blockquote_open", "blockquote_close", "paragraph_open", "paragraph_close", "inline"}, \
        (text, kinds)
    assert [t.type for t in tokens].count("blockquote_open") == 1, text
    paragraphs = []
    for t in tokens:
        if t.type == "inline":
            parts = []
            for c in t.children:
                assert c.type in ("text", "softbreak", "hardbreak"), (text, c.type)
                parts.append("\n" if c.type != "text" else c.content)
            paragraphs.append("".join(parts))
    return "\n\n".join(paragraphs)


def cells_of(md, content):
    """The inline children of every th/td in the document, as lists of (type, content)."""
    tokens = md.parse(content)
    out, inside = [], False
    for t in tokens:
        if t.type in ("th_open", "td_open"):
            inside = True
        elif t.type in ("th_close", "td_close"):
            inside = False
        elif inside and t.type == "inline":
            out.append([(c.type, c.content) for c in t.children])
    return out


def random_strings(count, seed=20261203):
    rng = random.Random(seed)
    alphabet = (list(string.punctuation) * 3 + list("0123456789") * 2 + [" "] * 6 + ["\t", "\r", "\n", "\n"]
                + list("abcdefghijklmnopqrstuvwxyzABCDEF") * 2 + list("é日—«»＃😀·"))
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40))) for _ in range(count)]


def one_line(text):
    return " ".join(text.replace("\r\n", "\n").replace("\r", "\n").split("\n"))


class QuoteTextTests(unittest.TestCase):
    def check(self, texts):
        for name, md in CONFIGS.items():
            for text in texts:
                with self.subTest(config=name, text=text[:60]):
                    self.assertEqual(norm(seen_in_quote(md, text)), norm(text))

    def test_hostile_strings_read_back_as_written(self):
        self.check(HOSTILE)

    def test_random_strings_read_back_as_written(self):
        self.check(random_strings(5000))

    def test_the_raw_text_is_readable(self):
        draft = ("Hi Marta,\n\nThank you for contacting us, and I'm sorry for the duplicate charge on invoice "
                 "INV-2291 (EUR 149).\n\nBest regards,\nCustomer Support")
        raw = _quote(draft)
        self.assertIn("> Hi Marta," + "\n", raw)
        self.assertIn("INV-2291 (EUR 149).", raw)
        for text in (draft, "Re: invoice (INV-2291), EUR 1.5 - ok; see a.b and c:d"):
            for line in _quote(text).split("\n"):
                body = line[2:].lstrip(NBSP)
                self.assertIsNone(re.search(r"[^\n]" + re.escape(BS) + r"[,.\-():]", body), line)

    def test_line_start_blocks_are_escaped(self):
        raw = _quote("- Refund\n1. one\n# h\n> q\n| t")
        self.assertEqual(raw, "> " + BS + "- Refund" + BS + "\n> 1" + BS + ". one" + BS + "\n> " + BS + "# h" + BS
                         + "\n> " + BS + "> q" + BS + "\n> " + BS + "| t")

    def test_mid_line_text_is_not_escaped(self):
        self.assertEqual(_quote("user_id R&D a-b (c) d, e. f: g | h > i ! j ] k"),
                         "> user_id R&D a-b (c) d, e. f: g | h > i ! j ] k")

    def test_only_what_starts_markup_is_escaped(self):
        self.assertEqual(_quote("a_ b *c* `d` [e <f ~g " + BS + "h &amp; &#65; &#x41;"),
                         "> a" + BS + "_ b " + BS + "*c" + BS + "* " + BS + "`d" + BS + "` " + BS + "[e " + BS + "<f "
                         + BS + "~g " + BS + BS + "h " + BS + "&amp; " + BS + "&#65; " + BS + "&#x41;")

    def test_indentation_becomes_no_break_spaces_and_tab_is_four(self):
        self.assertEqual(_quote("a\n  b\n\tc"), "> a" + BS + "\n> " + NBSP * 2 + "b" + BS + "\n> " + NBSP * 4 + "c")

    def test_nul_never_reaches_the_report(self):
        self.assertEqual(_quote("a" + chr(0) + "b"), "> a" + chr(0xFFFD) + "b")
        self.assertNotIn(chr(0), doc(k="a" + chr(0) + "b"))

    def test_carriage_returns_are_line_breaks(self):
        self.assertEqual(_quote("a\r\nb\rc"), _quote("a\nb\nc"))

    def test_hard_break_only_before_a_non_blank_line(self):
        self.assertEqual(_quote("a\n\nb\n"), "> a\n>\n> b\n>")


class TableCellTests(unittest.TestCase):
    def test_short_fields_render_as_literal_text_in_cells(self):
        values = ["**x**", "<script>", "a|b", "[l](u)", "`c`", "~~s~~", "_e_", "&amp;", "#h", "- i", "1. n",
                  "a" + BS + "|b", BS, "x" + BS, "", " pad ", "R&D (a), b. c-d: e", "![i](a.png) <http://a.b>"]
        md = CONFIGS["gfm"]
        for name in ("gfm",):
            for value in values:
                with self.subTest(config=name, value=value):
                    content = doc(**{value or "k": value})
                    cells = cells_of(md, content)
                    # Field and Value headers, then the key and the value
                    self.assertEqual(len(cells), 4, content)
                    for children in cells[2:]:
                        self.assertTrue(all(kind == "text" for kind, _ in children), (value, children))
                    self.assertEqual("".join(c for _, c in cells[3]), value.strip())

    def test_random_short_fields_read_back_as_written(self):
        md = CONFIGS["gfm"]
        for text in random_strings(2000, seed=7):
            text = one_line(text)[:100]
            if not text.strip():
                continue
            with self.subTest(text=text):
                content = doc(k=text)
                cells = cells_of(md, content)
                self.assertEqual(len(cells), 4, content)
                self.assertTrue(all(kind == "text" for kind, _ in cells[3]), (text, cells[3]))
                self.assertEqual("".join(c for _, c in cells[3]), text.strip())

    def test_a_list_of_objects_escapes_its_cells(self):
        content = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
            {"heading": "R", "value": [{"**a**": "<b>x</b>", "b": "x|y"}, {"**a**": "[l](u)", "b": "~~s~~"}]}]})["content"]
        cells = cells_of(CONFIGS["gfm"], content)
        self.assertEqual(["".join(c for _, c in cell) for cell in cells],
                         ["**a**", "b", "<b>x</b>", "x|y", "[l](u)", "~~s~~"])
        self.assertTrue(all(kind == "text" for cell in cells for kind, _ in cell))

    def test_a_key_is_a_literal_cell_and_a_bold_line(self):
        md = CONFIGS["gfm"]
        content = doc(**{"<i>k</i>|x": "v", "*s*\n[l](u)": "a\nb"})
        cells = cells_of(md, content)
        self.assertEqual("".join(c for _, c in cells[2]), "<i>k</i>|x")
        page = md.render(content)
        self.assertIn("<p><strong>*s* [l](u)</strong></p>", page)
        self.assertNotIn("<i>", page)

    def test_an_empty_key_is_not_a_thematic_break(self):
        page = CONFIGS["gfm"].render(doc(**{"": "a\nb"}))
        self.assertNotIn("<hr", page)
        self.assertIn("<strong>(no name)</strong>", page)

    def test_a_multi_line_list_item_stays_one_item(self):
        content = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
            {"heading": "K", "value": ["a\n# b\r\n- c", "d"]}]})["content"]
        self.assertIn("- a # b - c\n- d", content)

    def test_list_items_start_as_text(self):
        content = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
            {"heading": "K", "value": ["# h", "- x", "1. y", "> q", "a|b"]}]})["content"]
        page = CONFIGS["gfm"].render(content)
        self.assertEqual(page.count("<li>"), 5)
        for tag in ("<h1", "<ul>\n<li>\n<ul", "<ol", "<blockquote"):
            self.assertNotIn(tag, page.split("<h2>")[1])


class ClassificationTests(unittest.TestCase):
    REASON = ("The customer reports being charged twice for invoice INV-2291 and asks for a refund, "
              "which is a billing matter, not a technical one. Urgency is high.")

    def test_short_fields_are_one_table_and_the_reason_is_quoted(self):
        self.assertGreater(len(self.REASON), 120)
        content = doc(category="billing", urgency="high", confidence=0.97, reason=self.REASON)
        self.assertEqual(content.split("\n\n")[2],
                         "| Field | Value |\n|---|---|\n| category | billing |\n| urgency | high |\n| confidence | 0.97 |")
        page = CONFIGS["gfm"].render(content)
        self.assertEqual(page.count("<tr>"), 4)
        self.assertEqual(page.count("<blockquote>"), 1)
        self.assertIn("<p><strong>reason</strong></p>", page)
        self.assertTrue(content.rstrip().endswith("> " + self.REASON), content)

    def test_all_short_is_only_a_table(self):
        content = doc(a="1", b="2")
        self.assertNotIn("**", content)
        self.assertNotIn(">", content.replace("|---|", ""))

    def test_a_nested_value_follows_the_table(self):
        content = doc(a="1", n={"x": [1]}, b="2")
        self.assertLess(content.index("| b | 2 |"), content.index("**n**"))
        self.assertIn("```json", content)


if __name__ == "__main__":
    unittest.main()
