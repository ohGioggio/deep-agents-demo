"""report.render@1 escapes only what Markdown would act on, so the raw report reads as written and still renders
as written.

Parses the Markdown with markdown-it (as rich does) and compares what a reader sees with the original text."""
import json
import random
import re
import string
import unittest
from pathlib import Path

from markdown_it import MarkdownIt

from deep_agents_demo.features.pipelines.ops import CATALOG, OpContext
from deep_agents_demo.features.pipelines.ops.data import _cell, _quote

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
    "1.\tone\n2)\ttwo\n1. one\n2) two\n10. ten\n123456789) nine\n1.5\n2024. a year",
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


ORACLE_ITEM = re.compile(r"(?:([-*+])|([0-9]{1,9})[.)])[ \t]+")
ORACLE_RULE = re.compile(r"([-*+])(?:[ \t]*\1){2,}[ \t]*")
ORACLE_TOKENS = {"blockquote_open", "blockquote_close", "paragraph_open", "paragraph_close", "inline",
                 "bullet_list_open", "bullet_list_close", "ordered_list_open", "ordered_list_close",
                 "list_item_open", "list_item_close"}


def oracle_lines(text):
    """The model's lines as a Markdown parser splits them: CRLF and a lone CR end a line, NUL is U+FFFD."""
    return text.replace("\0", "\ufffd").replace("\r\n", "\n").replace("\r", "\n").split("\n")


def oracle_item(line):
    """("ul", None, content) or ("ol", written number, content) for a list line, else None. A list line has no
    leading whitespace, a marker (-, *, + or 1-9 digits and . or )), one or more spaces or tabs, then content
    that is not blank; a spaced rule (the same -, * or + three or more times, spaces or tabs between) is not one."""
    m = ORACLE_ITEM.match(line)
    if not m or not line[m.end():].strip() or ORACLE_RULE.fullmatch(line):
        return None
    content = line[m.end():].strip()
    return ("ol", int(m.group(2)), content) if m.group(2) else ("ul", None, content)


def expected_units(text):
    """What a reader must see, in order: ("li", kind, number, content) for each list line, and ("p", [lines])
    for each run of text lines with no blank line or list line between them. Lines compare stripped."""
    units, para = [], None
    for line in oracle_lines(text):
        if not line.strip():
            para = None
            continue
        item = oracle_item(line)
        if item:
            units.append(("li",) + item)
            para = None
        else:
            if para is None:
                para = []
                units.append(("p", para))
            para.append(line.strip())
    return units


def rendered_units(tokens):
    """The same shape read from markdown-it tokens; raises AssertionError on anything else."""
    types = [t.type for t in tokens]
    assert set(types) <= ORACLE_TOKENS, ("unexpected tokens", sorted(set(types) - ORACLE_TOKENS))
    assert types.count("blockquote_open") == 1 and types[0] == "blockquote_open" \
        and types[-1] == "blockquote_close", "not exactly one blockquote around everything"
    units, lists, item = [], [], None
    for t in tokens:
        if t.type in ("bullet_list_open", "ordered_list_open"):
            assert not lists, "nested list"
            start = t.attrGet("start")
            lists.append(["ol" if t.type == "ordered_list_open" else "ul", 1 if start is None else int(start)])
        elif t.type in ("bullet_list_close", "ordered_list_close"):
            lists.pop()
        elif t.type == "list_item_open":
            kind, number = lists[-1]
            item = ["li", kind, number if kind == "ol" else None, None]
            lists[-1][1] += 1
        elif t.type == "list_item_close":
            assert item[3] is not None, "empty list item"
            units.append(tuple(item))
            item = None
        elif t.type == "inline":
            kinds = [c.type for c in t.children]
            assert set(kinds) <= {"text", "hardbreak"}, ("inline markup or soft break", kinds)
            if item is not None:
                assert item[3] is None, "a list item holds more than one paragraph"
                assert kinds == ["text"] or kinds == [], ("a list item holds more than one line", kinds)
                item[3] = "".join(c.content for c in t.children).strip()
            else:
                lines, cur = [], ""
                for c in t.children:
                    if c.type == "hardbreak":
                        lines.append(cur.strip())
                        cur = ""
                    else:
                        cur += c.content
                units.append(("p", lines + [cur.strip()]))
    return units


def check_quote(text, tokens):
    """Fail unless the tokens of the quote of `text` show each non-blank line of `text` as exactly one thing: a
    list item of its kind holding one paragraph with the line's content and, if ordered, displaying the written
    number; or a line of a paragraph, with the paragraphs (runs of text lines) as written. One blockquote,
    nothing else."""
    expected, seen = expected_units(text), rendered_units(tokens)
    assert seen == expected, ("rendered differently", text, expected, seen)


WRONG_QUOTES = [
    # (model text, a wrong raw quote a buggy _quote could produce, what is wrong)
    ("- a\n\nb", "> - a\n>\n>   b", "the item swallows the next paragraph"),
    ("- a\nb", "> a\n>\n> - b", "the text line is the item and the list line is text"),
    ("- a\n- b", "> 1. a\n> 2. b", "a bullet list rendered as a numbered one"),
    ("3. a\n2. b\n1. c", "> 1. a\n> 1. b\n> 1. c", "renumbered"),
    ("- a\n- b", "> - a\n>\n> 1. b", "one list split, the second item numbered"),
    ("x\ny\n- a", "> x\n>\n> y\n>\n> - a", "a line break became a paragraph break"),
    ("3. a\n2. b\n1. c", "> 3. a\n> 2. b\n> 1. c", "displayed 3, 4, 5 (the v0.9.3 Task 2 output)"),
    ("x\n\ny", "> x\\n> y", "a paragraph break became a line break"),
    ("x\ny", "> x\n> y", "a soft break (shows as a space)"),
    ("- a\nb", "> - a\n> b", "lazy continuation: b inside the item"),
    ("- a\n  - b", "> - a\n>   - b", "nested list"),
    ("* * *", r"> - \* \*", "a spaced rule became an item"),
    ("# h", "> # h", "a heading"),
    ("a", "a", "no blockquote"),
    ("a\nb", "> a\n\nb", "text escaped the blockquote"),
    ("- *a*", "> - *a*", "emphasis in an item"),
]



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


LIST_PREFIXES = ["- ", "* ", "+ ", "-\t", "1. ", "2. ", "3) ", "1) ", "0. ", "007. ", "10. ", "9. ", "5) ",
                 "123456789. ", "999999999) ", "1.\t", "2)   ", "-    ", "1.     "]
NOT_LIST_PREFIXES = ["", "", "-", "1.", "1234567890. ", "  - ", "\t1. ", " * ", "--", "3.5 ", "\u00a0- "]
CONTENT_STARTS = ["", "", "", "# ", "> ", "    ", "\t", "***", "---", "```", "~~~", "|a|b|", "|---|---|", "[^1]: ",
                  "<div>", "[ ] ", "[x] ", "[X] ", "[ ]", "- ", "* ", "+ ", "1. ", "2) ", "= ", "===", "[a]: ",
                  "![i](a) ", "\\", "&amp; ", "_", "`"]
WORDS = ["a", "item", "x y", "INV-2291", "EUR 149.00", "snake_case", "a*b", "[a](b)", "<http://x>", "~~s~~",
         "\\", "&#65;", "^[n]", "end  ", "\u2028- b", "\u00a0", "\f", "日本"]
SPACED_RULES = ["* * *", "- - -", "+ + +", "-  -\t-", "*\t*\t*\t*", "_ _ _", "- -", "* * * x", "- - - -"]
BREAKS = ["\n"] * 6 + ["\r\n", "\r", "\n\n", "\n\n\n"]


def random_list_texts(count, seed=20261207):
    """Model-like texts where at least half the lines are list-shaped."""
    rng = random.Random(seed)
    texts = []
    for _ in range(count):
        parts = []
        for _ in range(rng.randint(1, 8)):
            r = rng.random()
            if r < 0.6:
                prefix = rng.choice(LIST_PREFIXES)
            elif r < 0.7:
                parts.append(rng.choice(SPACED_RULES))
                parts.append(rng.choice(BREAKS))
                continue
            elif r < 0.75:
                parts.append(rng.choice(["", " ", "\t"]))
                parts.append(rng.choice(BREAKS))
                continue
            else:
                prefix = rng.choice(NOT_LIST_PREFIXES)
            words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, 3)))
            parts.append(prefix + rng.choice(CONTENT_STARTS) + words)
            parts.append(rng.choice(BREAKS))
        texts.append("".join(parts[:-1] if rng.random() < 0.7 else parts))
    return texts


def one_line(text):
    return " ".join(text.replace("\r\n", "\n").replace("\r", "\n").split("\n"))


class QuoteTextTests(unittest.TestCase):
    def check(self, texts):
        for name, md in CONFIGS.items():
            for text in texts:
                with self.subTest(config=name, text=text[:60]):
                    check_quote(text, md.parse(_quote(text)))

    def test_list_heavy_random_strings_read_back_as_written(self):
        self.check(random_list_texts(5000))

    def test_realistic_texts_read_back_as_written(self):
        self.check(REALISTIC + REALISTIC_LISTS)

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
        raw = _quote("-Refund\n1.\n# h\n> q\n| t")
        self.assertEqual(raw, "> " + BS + "-Refund" + BS + "\n> 1" + BS + "." + BS + "\n> " + BS + "# h" + BS
                         + "\n> " + BS + "> q" + BS + "\n> " + BS + "| t")

    def test_mid_line_text_is_not_escaped(self):
        self.assertEqual(_quote("user_id R&D a-b (c) d, e. f: g | h > i ! j ] k"),
                         "> user_id R&D a-b (c) d, e. f: g | h > i ! j ] k")

    def test_only_what_starts_markup_is_escaped(self):
        self.assertEqual(_quote("a_ b *c* `d` [e <f ~g " + BS + "h &amp; &#65; &#x41;"),
                         "> a" + BS + "_ b " + BS + "*c" + BS + "* " + BS + "`d" + BS + "` [e " + BS + "<f "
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


def quote_html(md, text):
    page = md.render(_quote(text))
    return re.sub(r">\s+", ">", re.sub(r"\s+<", "<", page.replace("<blockquote>", "").replace("</blockquote>", ""))).strip()


class QuotedListTests(unittest.TestCase):
    def each(self, text, expected):
        for name, md in CONFIGS.items():
            with self.subTest(config=name, text=text):
                self.assertEqual(quote_html(md, text), expected)

    def test_a_bullet_list_between_paragraphs(self):
        text = "Please provide:\n- The dates\n- The IDs\nThanks."
        self.each(text, "<p>Please provide:</p><ul><li>The dates</li><li>The IDs</li></ul><p>Thanks.</p>")
        self.assertEqual(_quote(text), "> Please provide:\n>\n> - The dates\n> - The IDs\n>\n> Thanks.")

    def test_an_ordered_list_keeps_the_numbers(self):
        self.each("Steps:\n1. Reset\n2. Retry", "<p>Steps:</p><ol><li>Reset</li><li>Retry</li></ol>")
        self.assertEqual(_quote("3) c\n4) d"), "> 3. c\n> 4. d")
        self.assertIn('start="3"', CONFIGS["gfm"].render(_quote("3) c\n4) d")))

    def test_item_content_cannot_start_a_block(self):
        text = "- # x\n- > q\n- ***\n- [a](u)"
        for name, md in CONFIGS.items():
            with self.subTest(config=name):
                page = md.render(_quote(text))
                self.assertEqual(page.count("<ul>"), 1)
                self.assertEqual(page.count("<li>"), 4)
                for item in ("# x", "> q", "***", "[a](u)"):
                    self.assertIn("<li>" + item.replace(">", "&gt;") + "</li>", page)
                for tag in ("<h1", "<hr", "<a", "<blockquote>\n<blockquote"):
                    self.assertNotIn(tag, page)
        self.assertEqual(_quote(text), "> - " + BS + "# x\n> - " + BS + "> q\n> - " + BS + "*" + BS + "*" + BS + "*\n> - [a" + BS + "](u)")

    def test_an_indented_line_is_text_not_a_nested_list(self):
        for name, md in CONFIGS.items():
            with self.subTest(config=name):
                page = md.render(_quote("- item\n  - sub"))
                self.assertEqual(page.count("<ul>"), 1)
                self.assertEqual(page.count("<li>"), 1)
                self.assertIn("<p>- sub</p>", page)  # the renderer drops the no-break indent

    def test_a_line_after_a_list_is_not_a_lazy_continuation(self):
        for name, md in CONFIGS.items():
            with self.subTest(config=name):
                page = md.render(_quote("- a\nlazy text"))
                self.assertIn("<li>a</li>", page)
                self.assertIn("<p>lazy text</p>", page)

    def test_a_number_line_after_a_bullet_does_not_merge_into_the_item(self):
        for name, md in CONFIGS.items():
            with self.subTest(config=name):
                page = md.render(_quote("- a\n2. b\n- c"))
                self.assertEqual(page.count("<li>"), 3)
                self.assertNotIn("a 2.", page.replace("\n", " "))

    def test_numbers_and_markers_without_a_space_stay_text(self):
        self.each("3.5 stars\n149.00 EUR", "<p>3.5 stars<br />149.00 EUR</p>")
        self.assertEqual(_quote("3.5 stars\n149.00 EUR"), "> 3.5 stars" + BS + "\n> 149.00 EUR")
        self.assertEqual(_quote("-not a list"), "> " + BS + "-not a list")
        self.assertEqual(_quote("-- x"), "> " + BS + "-- x")
        self.assertEqual(_quote("- "), "> " + BS + "- ")

    def test_no_hard_break_on_or_just_before_a_list(self):
        raw = _quote("intro\n- a\n- b\nafter\nmore")
        self.assertEqual(raw, "> intro\n>\n> - a\n> - b\n>\n> after" + BS + "\n> more")

    def test_a_list_at_the_edges_and_next_to_blank_lines(self):
        self.assertEqual(_quote("- a\n- b"), "> - a\n> - b")
        self.assertEqual(_quote("x\n\n- a\n\ny"), "> x\n>\n> - a\n>\ny".replace("\n>\ny", "\n>\n> y"))
        self.assertEqual(_quote("- a\n"), "> - a\n>")

    def test_a_tab_after_the_marker_and_a_long_gap_make_a_list(self):
        self.assertEqual(_quote("1.\tone\n2)     two"), "> 1. one\n> 2. two")


class OracleTests(unittest.TestCase):
    """The oracle itself: every wrong quote in WRONG_QUOTES must fail it, in every config."""

    def test_the_oracle_rejects_each_wrong_quote(self):
        for name, md in CONFIGS.items():
            for text, raw, why in WRONG_QUOTES:
                with self.subTest(config=name, why=why):
                    with self.assertRaises(AssertionError):
                        check_quote(text, md.parse(raw))

    def test_the_oracle_accepts_the_right_quotes(self):
        for name, md in CONFIGS.items():
            for text, raw in [("- a\n\nb", "> - a\n>\n> b"), ("3. a\n2. b\n1. c", "> 3. a\n> 2) b\n> 1. c"),
                              ("x\ny\n- a", "> x\\\n> y\n>\n> - a"), ("* * *", r"> \* \* \*"), ("", ">")]:
                with self.subTest(config=name, text=text):
                    check_quote(text, md.parse(raw))

    def test_the_generator_is_list_heavy(self):
        lines = [l for t in random_list_texts(5000) for l in oracle_lines(t) if l.strip()]
        self.assertGreaterEqual(sum(bool(ORACLE_ITEM.match(l)) for l in lines) / len(lines), 0.5)


def displayed_numbers(text):
    numbers = []
    for t in CONFIGS["gfm"].parse(_quote(text)):
        if t.type == "ordered_list_open":
            start = t.attrGet("start")
            n = 1 if start is None else int(start)
        elif t.type == "list_item_open" and t.markup in ".)":
            numbers.append(n)
            n += 1
    return numbers


class ListFixTests(unittest.TestCase):
    def test_the_displayed_numbers_are_the_written_ones(self):
        cases = {
            "3. a\n2. b\n1. c": ("> 3. a\n> 2) b\n> 1. c", [3, 2, 1]),
            "1. a\n1. b\n1. c": ("> 1. a\n> 1) b\n> 1. c", [1, 1, 1]),
            "1. a\n5. b": ("> 1. a\n> 5) b", [1, 5]),
            "1) a\n1. b\n2) c": ("> 1. a\n> 1) b\n> 2) c", [1, 1, 2]),
            "1. a\n\n3. b": ("> 1. a\n>\n> 3) b", [1, 3]),
            "1. a\n\n2. b": ("> 1. a\n>\n> 2. b", [1, 2]),
            "1. a\n2. b\n3. c": ("> 1. a\n> 2. b\n> 3. c", [1, 2, 3]),
            "1) a\n2) b": ("> 1. a\n> 2. b", [1, 2]),
            "0. a\n1. b": ("> 0. a\n> 1. b", [0, 1]),
            "007. a\n008. b": ("> 007. a\n> 008. b", [7, 8]),
            "Intro\n5. a\n6. b": ("> Intro\n>\n> 5. a\n> 6. b", [5, 6]),
            "1. a\n- b\n2. c": ("> 1. a\n> - b\n> 2. c", [1, 2]),
            "1234567890. a": ("> 1234567890. a", []),
        }
        for text, (raw, numbers) in cases.items():
            with self.subTest(text=text):
                self.assertEqual(_quote(text), raw)
                self.assertEqual(displayed_numbers(text), numbers)
                for md in CONFIGS.values():
                    check_quote(text, md.parse(_quote(text)))

    def test_no_blank_line_between_a_bullet_run_and_a_numbered_run(self):
        text = "- a\n2. b\n- c\n2) d"
        self.assertEqual(_quote(text), "> - a\n> 2. b\n> - c\n> 2. d")
        for md in CONFIGS.values():
            self.assertEqual(quote_html(md, text), '<ul><li>a</li></ul><ol start="2"><li>b</li></ol>'
                                                   '<ul><li>c</li></ul><ol start="2"><li>d</li></ol>')

    def test_task_brackets_are_escaped(self):
        self.assertEqual(_quote("- [ ] task\n- [x] done\n1. [X] big"),
                         "> - " + BS + "[ ] task\n> - " + BS + "[x] done\n> 1. " + BS + "[X] big")
        self.assertEqual(_quote("- [ ]\n- [x]y\n- [a] b"), "> - " + BS + "[ ]\n> - [x]y\n> - [a] b")
        for md in CONFIGS.values():
            self.assertEqual(quote_html(md, "- [ ] task\n- [x] done"), "<ul><li>[ ] task</li><li>[x] done</li></ul>")

    def test_spaced_rules_stay_text(self):
        cases = {
            "* * *": (BS + "* " + BS + "* " + BS + "*", "<p>* * *</p>"),
            "- - -": (BS + "- - -", "<p>- - -</p>"),
            "+ + +": (BS + "+ + +", "<p>+ + +</p>"),
            "- ---": (BS + "- ---", "<p>- ---</p>"),
            "-  -\t-": (BS + "-  -\t-", "<p>-  -\t-</p>"),
        }
        for text, (raw, html) in cases.items():
            with self.subTest(text=text):
                self.assertEqual(_quote(text), "> " + raw)
                for md in CONFIGS.values():
                    self.assertEqual(quote_html(md, text), html)
        # not spaced rules: two marks, or more after the marks, or mixed marks
        self.assertEqual(_quote("- -"), "> - " + BS + "-")
        self.assertEqual(_quote("* * * x"), "> - " + BS + "* " + BS + "* x")
        self.assertEqual(_quote("* - *"), "> - " + BS + "- " + BS + "*")
        self.assertEqual(_quote("- a\n* * *\n- b"), "> - a\n>\n> " + BS + "* " + BS + "* " + BS + "*\n>\n> - b")
        self.assertEqual(_quote("x\n- - -\ny"), "> x" + BS + "\n> " + BS + "- - -" + BS + "\n> y")


class TaskBracketRawTests(unittest.TestCase):
    """The parser configs have no task-list plugin, so check the raw text: no list item of a quoted value may
    start with an unescaped task bracket, whatever whitespace follows it."""
    ITEM_WITH_TASK = re.compile(r"^> (?:[-*+]|\d{1,9}[.)]) \[[ xX]\](?=\s|$)")
    CASES = ["- [ ]\f x", "- [x]\v y", "- [X]\f", "1. [ ]\f z", "- [ ] plain"]

    def test_no_item_starts_with_an_unescaped_task_bracket(self):
        bad = []
        for text in self.CASES + HOSTILE + random_strings(5000) + random_list_texts(5000):
            for line in _quote(text).split("\n"):
                if self.ITEM_WITH_TASK.match(line):
                    bad.append((text[:40], line[:40]))
        self.assertEqual(bad[:5], [])
        self.assertEqual(len(bad), 0)

    def test_the_cases_are_escaped(self):
        for text in self.CASES:
            with self.subTest(text=text):
                self.assertIn(BS + "[", _quote(text))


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


def section_content(value):
    return CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
        {"heading": "S", "value": value}]})["content"]


def section_body(value):
    """The raw text of the one section, after its heading."""
    return section_content(value).split("## S\n\n", 1)[1]


def seen_in_paragraphs(md, body, text):
    """Parse `body`; fail unless it is plain paragraphs of text only. Return the text a reader sees."""
    tokens = md.parse(body)
    kinds = {t.type for t in tokens}
    assert kinds <= {"paragraph_open", "paragraph_close", "inline"}, (text, kinds)
    paragraphs = []
    for t in tokens:
        if t.type == "inline":
            parts = []
            for c in t.children:
                assert c.type in ("text", "softbreak", "hardbreak"), (text, c.type)
                parts.append("\n" if c.type != "text" else c.content)
            paragraphs.append("".join(parts))
    return "\n\n".join(paragraphs)


class StringSectionTests(unittest.TestCase):
    def test_a_summary_keeps_its_line_break_and_stays_prose(self):
        body = section_body("Marta reports a double charge (EUR 149).\nShe needs it today.")
        self.assertIn("Marta reports a double charge (EUR 149)." + BS + "\nShe needs it today.", body)
        self.assertNotIn(">", body)
        page = CONFIGS["gfm"].render(body)
        self.assertEqual(page.count("<p>"), 1)
        self.assertIn("<br />", page)

    def test_fake_structure_is_escaped(self):
        body = section_body("## Fake\n---\n- item\n1. one")
        for piece in (BS + "## Fake", BS + "---", BS + "- item", "1" + BS + ". one"):
            self.assertIn(piece, body)
        for name, md in CONFIGS.items():
            page = md.render(body)
            for tag in ("<h2", "<hr", "<ul", "<ol"):
                self.assertNotIn(tag, page, name)

    def test_a_blank_line_is_a_paragraph_break(self):
        body = section_body("one\n\ntwo")
        self.assertEqual(body.strip(), "one\n\ntwo")
        self.assertEqual(CONFIGS["gfm"].render(body).count("<p>"), 2)

    def test_hostile_strings_read_back_as_written(self):
        for name, md in CONFIGS.items():
            for text in HOSTILE:
                if not text.strip():
                    continue
                with self.subTest(config=name, text=text[:60]):
                    self.assertEqual(norm(seen_in_paragraphs(md, section_body(text), text)), norm(text))

    def test_random_strings_read_back_as_written(self):
        for name, md in CONFIGS.items():
            for text in random_strings(5000):
                if not text.strip():
                    continue
                with self.subTest(config=name, text=text[:60]):
                    self.assertEqual(norm(seen_in_paragraphs(md, section_body(text), text)), norm(text))


class BulletItemTests(unittest.TestCase):
    def test_leading_whitespace_cannot_start_structure(self):
        body = section_body(["  # x", "    code", "normal (a)", "user_id"])
        self.assertIn("- " + NBSP * 2 + BS + "# x", body)
        self.assertNotIn("    ", body)
        self.assertIn("normal (a)", body)
        self.assertIn("user_id", body)
        for name, md in CONFIGS.items():
            page = md.render(body)
            self.assertEqual(page.count("<li>"), 4, name)
            for tag in ("<h1", "<pre"):
                self.assertNotIn(tag, page, name)

    def test_plain_keywords_are_unchanged(self):
        self.assertEqual(section_body(["refund", "INV-2291"]).strip(), "- refund\n- INV-2291")

    def test_hostile_and_random_items_are_one_plain_item(self):
        for name, md in CONFIGS.items():
            for text in HOSTILE + random_strings(5000):
                if not text.strip():
                    continue
                with self.subTest(config=name, text=text[:60]):
                    tokens = md.parse(section_body([text]))
                    self.assertEqual([t.type for t in tokens if t.type.endswith("_open")],
                                     ["bullet_list_open", "list_item_open", "paragraph_open"], text)
                    inline = [t for t in tokens if t.type == "inline"][0]
                    self.assertTrue(all(c.type in ("text", "softbreak", "hardbreak") for c in inline.children), text)
                    seen = "".join(" " if c.type != "text" else c.content for c in inline.children)
                    self.assertEqual(seen.strip(), one_line(text.replace(chr(0), chr(0xFFFD))).strip())


class BooleanTests(unittest.TestCase):
    def test_booleans_read_true_and_false(self):
        content = section_content({"ok": True, "off": False, "n": None})
        self.assertIn("| ok | true |", content)
        self.assertIn("| off | false |", content)
        self.assertIn("| n | " + chr(0x2014) + " |", content)
        self.assertNotIn("True", content)
        self.assertIn("- true\n- false\n- " + chr(0x2014), section_body([True, False, None]))
        self.assertEqual(section_body(True).strip(), "true")

    def test_a_list_of_objects_and_long_fields(self):
        content = section_content([{"a": True, "b": "x"}, {"a": False, "b": "y"}])
        self.assertIn("| true | x |", content)
        self.assertIn("| false | y |", content)
        content = section_content({"note": "x" * 130, "flag": False})
        self.assertIn("| flag | false |", content)

    def test_the_json_format_is_unchanged(self):
        out = CATALOG["report.render@1"].run(ctx, {"format": "json", "title": "T", "sections": [
            {"heading": "S", "value": {"ok": True}}]})["content"]
        self.assertIn('"ok": true', out)


def _triage_texts():
    """The plain text a model wrote in the example triage reports (summaries, keywords, reasons, subjects and
    draft bodies), taken once from the live run's reports into a committed fixture, since the reports
    themselves are not in git."""
    path = Path(__file__).resolve().parent / "fixtures" / "report_texts.json"
    return json.loads(path.read_text(encoding="utf-8"))


REALISTIC = [
    "Marta from Finance at Acme Srl reports her card was charged twice (EUR 149 each) for invoice INV-2291.\n"
    "She requests a refund today because their books close tonight.",
    "Hi Marta,\n\nThank you, and I'm sorry for the duplicate charge (EUR 149.00).\nWe will refund it today; "
    "you will see it within 1-3 business days - sooner if your bank allows!\n\nBest regards,\nCustomer Support",
    "refund", "INV-2291", "double charge", "billing_issue", "customer's account", "e-mail", "user_id", "Error 503",
    "EUR 149.00", "$1,200", "\u20ac 49,90", "149.00 EUR refunded", "Total: EUR 1,200.50 (incl. VAT)",
    "3.5 stars", "12%", "0.97", "4/5", "Rated 4.5 out of 5 (12 reviews)",
    "03.12.2026", "2026-12-03", "14:30", "3 Dec, 9am", "Friday 3 December at 14:30 CET",
    "v2.1", "2.1.3", "INV-2291", "ticket #4521 is still open", "order 12345", "see issue #12 and PR #7",
    "marta@acme.example", "https://acme.example/help", "report_v2.xlsx", "C:/Users/report.pdf",
    "Contact marta@acme.example or visit https://acme.example/help?id=4&lang=en.",
    "3.5 stars overall", "149.00 EUR was charged twice", "2026 budget", "10% discount applies",
    "2.5x faster than before", "1,200 users affected", "40 users cannot log in",
    "Well, yes: it works; (mostly) \"fine\" - isn't it? Yes! Don't worry \u2013 it's done \u2014 really.",
    "He said 'whenever you have a minute,' and \u201cno rush\u201d.",
] + _triage_texts()


REALISTIC_LISTS = [
    "Hi Marta,\n\nTo help us investigate, could you please provide:\n- The dates of both charges\n"
    "- The transaction or reference IDs for each payment\n- A screenshot of your bank statement (if possible)\n\n"
    "Best regards,\nCustomer Support",
    "Steps:\n1. Reset your password\n2. Retry the payment\n3. Contact us if it still fails",
    "We will do three things:\n* refund EUR 149.00 today\n* check invoice INV-2291\n* send you a confirmation",
    "Options:\n1) Refund to the card\n2) Credit on the account\nTell us which one you prefer.",
    "Please send:\n+ the order number\n+ the e-mail address you used",
]


def without_hard_breaks(raw):
    return re.sub(re.escape(BS) + r"(?=\n)", "", raw)


class ReadabilityTests(unittest.TestCase):
    """Real-looking text must reach the raw report without a single added backslash (except the hard break)."""

    def check(self, shape, render):
        bad = []
        for text in REALISTIC:
            if BS in text:
                continue
            raw = without_hard_breaks(render(text))
            if BS in raw:
                bad.append((shape, text[:70], raw[:90]))
        self.assertEqual(bad, [])

    def test_the_corpus_is_real(self):
        self.assertGreater(len(_triage_texts()), 30)
        self.assertTrue(all(BS not in t for t in REALISTIC))

    def test_string_section(self):
        self.check("string", section_body)

    def test_bullet_item(self):
        self.check("bullet", lambda t: section_body([t]))

    def test_quote_value(self):
        self.check("quote", _quote)

    def test_a_model_written_list_in_a_quote_has_no_backslash(self):
        bad = []
        for text in REALISTIC_LISTS:
            raw = without_hard_breaks(_quote(text))
            if BS in raw:
                bad.append((text[:70], raw[:90]))
        self.assertEqual(bad, [])
        for text in REALISTIC_LISTS:
            page = CONFIGS["gfm"].render(_quote(text))
            self.assertIn("<li>", page, text)
            self.assertNotIn("<a", page, text)

    def test_table_cell(self):
        self.check("cell", lambda t: _cell(t))

    def test_numbers_that_start_a_list_are_still_escaped(self):
        self.assertEqual(_quote("1.\n2)\n3."), "> 1" + BS + "." + BS + "\n> 2" + BS + ")" + BS + "\n> 3" + BS + ".")
        self.assertEqual(_quote("3.5 stars\n149.00 EUR"), "> 3.5 stars" + BS + "\n> 149.00 EUR")


class LineStartTests(unittest.TestCase):
    def test_a_colon_at_line_start_is_escaped(self):
        self.assertEqual(_quote(":---|:---"), "> " + BS + ":---|:---")
        self.assertEqual(_quote(": x"), "> " + BS + ": x")

    def test_every_ascii_punctuation_but_dollar_and_bracket_is_escaped_first_on_a_line(self):
        for c in string.punctuation:
            raw = section_body(c + "x")
            if c in "$[":
                self.assertEqual(raw.strip(), c + "x", c)
            else:
                self.assertTrue(raw.startswith(BS + c) or (c == BS and raw.startswith(BS * 2)), (c, raw))


class SectionBoundaryTests(unittest.TestCase):
    def test_a_string_section_never_joins_the_next_heading(self):
        for first in ("foo\n=", "foo" + BS, "foo\n-", "foo\n"):
            content = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
                {"heading": "A", "value": first}, {"heading": "B", "value": "bar"}]})["content"]
            for name, md in CONFIGS.items():
                tags = [t.tag for t in md.parse(content) if t.type == "heading_open"]
                self.assertEqual(tags, ["h1", "h2", "h2"], (first, name))


class BracketTests(unittest.TestCase):
    """A link label can span lines (or table cells), so the closing bracket is what gets escaped."""
    BREAKS = ["[a [b] c\nd](http://e)", "see [a [b] c\nd](http://e)", "![a [b] c\nd](u)", "[[b]\nc](u)",
              "[Note [1] see\nbelow](http://evil)"]

    def test_no_link_or_image_in_any_shape(self):
        for name, md in CONFIGS.items():
            for text in self.BREAKS:
                for shape, body in (("string", section_body(text)), ("quote", _quote(text)),
                                    ("bullet", section_body([text]))):
                    page = md.render(body)
                    with self.subTest(config=name, shape=shape, text=text):
                        self.assertNotIn("<a", page)
                        self.assertNotIn("<img", page)

    def test_a_link_across_two_table_cells_is_text(self):
        content = section_content([{"k": "[a [b] c"}, {"k": "d](http://e)"}])
        self.assertNotIn("<a", CONFIGS["commonmark"].render(content))
        self.assertNotIn("<a", CONFIGS["gfm"].render(content))

    def test_a_definition_in_one_section_does_not_link_another(self):
        content = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
            {"heading": "A", "value": "[x]: http://evil.example"}, {"heading": "B", "value": "see [x]"},
            {"heading": "C", "value": ["[x]: http://evil.example", "[x]"]}]})["content"]
        for md in CONFIGS.values():
            self.assertNotIn("<a", md.render(content))

    def test_only_the_closing_bracket_is_escaped(self):
        self.assertEqual(_quote("[Your name] [a](b) [a][b] [a]: c"),
                         "> [Your name] [a" + BS + "](b) [a" + BS + "][b] [a" + BS + "]: c")


class FootnoteTests(unittest.TestCase):
    """GFM footnotes: `[^1]: text` defines one (and the text vanishes), `[^1]` elsewhere links to it. The parser
    plugin isn't installed, so the raw text is checked: no `[^` without a backslash before it."""
    ATTACKS = ["[^1]: evil text", "see [^1](x) here", "a[^1][b]", "x[^1]:y", "intro\n[^1]: evil", "[^note]"]
    SHAPES = {
        "string": section_body,
        "bullet": lambda t: section_body([t]),
        "quote": _quote,
        "cell": lambda t: _cell(t),
        "key": lambda t: section_content({t: "v"}),
    }

    def test_no_bare_footnote_marker_in_any_shape(self):
        bare = re.compile(r"(?<!" + re.escape(BS) + r")\[\^")
        bad = []
        for text in self.ATTACKS + HOSTILE + random_strings(5000):
            for shape, render in self.SHAPES.items():
                if bare.search(render(text)):
                    bad.append((shape, text[:40]))
        self.assertEqual(bad[:5], [])
        self.assertEqual(len(bad), 0)

    def test_the_marker_is_escaped_and_brackets_stay_plain(self):
        self.assertEqual(_quote("[^1]: x [a] [^n]"), "> " + BS + "[^1" + BS + "]: x [a] " + BS + "[^n]")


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
