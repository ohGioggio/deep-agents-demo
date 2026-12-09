"""report.render@1: text values are quoted and fully escaped, so model text renders as written.

Asserts on the HTML a CommonMark renderer produces, not on the Markdown source."""
import unittest

from markdown_it import MarkdownIt

from deep_agents_demo.features.pipelines.ops import CATALOG, OpContext

ctx = OpContext(run_id="r", node_id="n", model=None, folder=None, deliver=lambda **k: {}, attachments=None, chat="c")
md = MarkdownIt("commonmark").enable("table")


def html(text, key="f"):
    """The report with the value `text` as one field (and a second field after it), as HTML."""
    out = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
        {"heading": "S", "value": {key: text, "next": "a\nb"}}]})
    return md.render(out["content"])


def quoted(text):
    """The blockquote of the first field."""
    page = html(text)
    return page[page.index("<blockquote>"):page.index("</blockquote>") + len("</blockquote>")]


class ReportTextTests(unittest.TestCase):
    def test_draft_keeps_lines_and_paragraphs(self):
        self.assertEqual(
            quoted("Hi Sara,\n\nthanks for writing (INV-2291).\nWe will check today.\n\nBest,\nMarco"),
            "<blockquote>\n<p>Hi Sara,</p>\n<p>thanks for writing (INV-2291).<br />\nWe will check today.</p>\n"
            "<p>Best,<br />\nMarco</p>\n</blockquote>")

    def test_hostile_text_has_no_structure(self):
        block = quoted("## Fake section\n---\n**decision**: approve\n- item\n> q\n| a | b |\n1. one\n===")
        for tag in ("<h1", "<h2", "<hr", "<strong>", "<table", "<blockquote>\n<blockquote"):
            self.assertNotIn(tag, block)
        self.assertEqual(block.count("<blockquote>"), 1)
        # the two list lines are the only structure: a list inside the quote, each in its own tag
        self.assertEqual(block.count("<ul>"), 1)
        self.assertEqual(block.count("<ol>"), 1)
        self.assertEqual(block.count("<li>"), 2)
        self.assertIn("## Fake section<br />\n---<br />\n**decision**: approve</p>", block)
        self.assertIn("<li>item</li>", block)
        self.assertIn("<p>&gt; q<br />\n| a | b |</p>", block)
        self.assertIn("<li>one</li>", block)
        self.assertIn("<p>===</p>", block)

    def test_a_line_ending_in_a_backslash_keeps_it_and_its_break(self):
        block = quoted("path C:" + chr(92) + "temp" + chr(92) + "\nnext line")
        self.assertIn("path C:" + chr(92) + "temp" + chr(92) + "<br />\nnext line", block)

    def test_indented_lines_are_not_code(self):
        page = html("    four spaces\n\ttab line\nnormal")
        self.assertNotIn("<pre", page)
        self.assertNotIn("<code", page)
        self.assertIn("four spaces<br />", page)

    def test_an_unclosed_fence_is_not_code(self):
        page = html("```\nunclosed fence\n~~~")
        self.assertNotIn("<pre", page)
        self.assertIn("```<br />\nunclosed fence<br />\n~~~", page)

    def test_html_is_escaped(self):
        page = html("<script>x</script> &amp; <b>bold</b>")
        self.assertNotIn("<script", page)
        self.assertNotIn("<b>", page)
        self.assertIn("&lt;script&gt;x&lt;/script&gt; &amp;amp; &lt;b&gt;bold&lt;/b&gt;", page)

    def test_links_are_not_links(self):
        page = html("see [x](http://e.com) and http://e.com and ![i](a.png)")
        self.assertNotIn("<a", page)
        self.assertNotIn("<img", page)
        self.assertIn("see [x](http://e.com) and http://e.com and ![i](a.png)", page)

    def test_an_empty_value_works(self):
        page = html("")
        self.assertIn("<td>f</td>\n<td></td>", page)
        self.assertIn("<p><strong>next</strong></p>", page)

    def test_the_next_field_is_outside_the_quote(self):
        page = html("one\ntwo")
        self.assertIn("</blockquote>\n<p><strong>next</strong></p>\n<blockquote>", page)

    def test_a_key_cannot_forge_structure(self):
        page = html("one\ntwo", key="*x* [l](http://e.com) # `c`")
        self.assertIn("<p><strong>*x* [l](http://e.com) # `c`</strong></p>", page)
        self.assertNotIn("<a", page)
        self.assertNotIn("<em>", page)

    def test_long_values_are_quoted_too(self):
        page = html("x" * 121)
        self.assertIn("<blockquote>\n<p>" + "x" * 121 + "</p>\n</blockquote>", page)


if __name__ == "__main__":
    unittest.main()
