import re
import tempfile
import unittest
from pathlib import Path

from deep_agents_demo.features.pipelines import docs
from deep_agents_demo.features.pipelines import checker, definition, ops, validate
from deep_agents_demo.features.pipelines.ops import CATALOG

PIPELINES = Path(docs.__file__).parent
COMMAND = "uv run python -m deep_agents_demo.features.pipelines.docs"
# a diagnostic's code is followed by its message; a set's .add("x") is not one
_CODE = re.compile(r"""(?:\.add\(|Diagnostic\()\s*["']([a-z_]+)["']\s*,|\bcode\s*=\s*["']([a-z_]+)["']""")


def emitted_codes() -> set[str]:
    found: set[str] = set()
    paths = [Path(module.__file__) for module in (definition, checker, validate)]
    for path in paths + sorted(Path(ops.__file__).parent.rglob("*.py")):  # every op module, new ones too
        for a, b in _CODE.findall(path.read_text(encoding="utf-8")):
            found.add(a or b)
    return found


class DocsTest(unittest.TestCase):
    def test_every_error_code_is_documented(self):
        codes = emitted_codes()
        self.assertGreater(len(codes), 25)
        self.assertEqual(sorted(codes - set(docs.ERRORS)), [])
        self.assertEqual(sorted(set(docs.ERRORS) - codes), [], "documented but never emitted")
        for code, (cause, fix) in docs.ERRORS.items():
            self.assertTrue(cause and fix, code)

    def test_render_ops_covers_every_op(self):
        text = docs.render_ops()
        for op_id in CATALOG:
            self.assertIn(f"### {op_id}\n", text)
        self.assertIn("| Argument | Type | Required | Default | Notes |", text)
        self.assertIn("the object described by its `schema` argument", text)
        self.assertIn("one field per label", text)
        self.assertIn("one of markdown, json", text)
        self.assertNotIn("computed from", text)
        self.assertIn("otherwise", docs.render_switch())
        self.assertEqual(text, docs.render_ops())

    def test_render_errors_is_sorted_table(self):
        lines = docs.render_errors().splitlines()
        self.assertEqual(lines[0], "| Code | What it means | How to fix it |")
        codes = [line.split("`")[1] for line in lines[2:]]
        self.assertEqual(codes, sorted(docs.ERRORS))

    def test_refresh_replaces_only_between_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.md"
            path.write_text("before\n<!-- generated:errors -->\nstale\n<!-- /generated:errors -->\nafter\n",
                            encoding="utf-8")
            self.assertTrue(docs.refresh(path, required=("errors",)))
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("before\n<!-- generated:errors -->\n"))
            self.assertTrue(text.endswith("<!-- /generated:errors -->\nafter\n"))
            self.assertIn("| Code | What it means | How to fix it |", text)
            self.assertNotIn("stale", text)
            self.assertFalse(docs.refresh(path, required=("errors",)))

    def test_missing_or_unbalanced_pair_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.md"
            path.write_text("<!-- generated:ops -->\nx\n<!-- /generated:ops -->\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "f.md.*switch"):
                docs.refresh(path)
            path.write_text("<!-- generated:errors -->\nx\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "errors"):
                docs.refresh(path, required=("errors",))

    def test_crlf_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.md"
            path.write_bytes(b"a\r\n<!-- generated:errors -->\r\nold\r\n<!-- /generated:errors -->\r\nb\r\n")
            self.assertTrue(docs.refresh(path, required=("errors",)))
            data = path.read_bytes()
            self.assertEqual(data.count(b"\n"), data.count(b"\r\n"))
            self.assertFalse(docs.refresh(path, required=("errors",)))

    def test_marker_variants_are_refreshed_or_rejected(self):
        block = "<!-- generated:errors -->{}<!-- /generated:errors -->"
        cases = {
            "trailing space": "a\n<!-- generated:errors --> \nstale\n<!-- /generated:errors -->\nb\n",
            "one line": "a\n" + block.format(" stale ") + "\nb\n",
            "adjacent": "a\n" + block.format("") + "\nb\n",
        }
        for label, content in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "f.md"
                path.write_text(content, encoding="utf-8", newline="")
                self.assertTrue(docs.refresh(path, required=("errors",)))
                text = path.read_text(encoding="utf-8")
                self.assertIn("| Code | What it means | How to fix it |", text)
                self.assertNotIn("stale", text)
                self.assertFalse(docs.refresh(path, required=("errors",)))

    def test_mixed_line_endings_that_are_fresh_stay_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.md"
            path.write_bytes(b"<!-- generated:errors -->\n<!-- /generated:errors -->\n")
            docs.refresh(path, required=("errors",))
            data = path.read_bytes().replace(b"\n", b"\r\n", 1)
            path.write_bytes(data)
            self.assertFalse(docs.refresh(path, required=("errors",)))
            self.assertEqual(path.read_bytes(), data)

    def test_fixes_state_the_one_of_rule_correctly(self):
        text = " ".join(" ".join(v) for v in docs.ERRORS.values())
        self.assertNotIn("sibling", text)
        self.assertNotIn("different branches of one", text)
        self.assertIn("never run together", docs.ERRORS["one_of_not_exclusive"][1])

    def test_default_column_is_filled(self):
        lines = docs.render_ops().splitlines()
        self.assertTrue(any(l.startswith("| `max_chars` | integer | no | `800`") for l in lines))

    def test_compact_blocks(self):
        ops, switch, errors = docs.render_ops(True), docs.render_switch(True), docs.render_errors(True)
        for text in (ops, switch):
            self.assertNotIn("Example:", text)
        self.assertLess(len(ops), len(docs.render_ops()))
        self.assertIn("### switch", switch)
        self.assertEqual(errors.splitlines()[0], f"- `barrier_across_branches`: {docs.ERRORS['barrier_across_branches'][1]}")
        self.assertEqual(len(errors.splitlines()), len(docs.ERRORS))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "any-name.md"
            path.write_text("<!-- generated:errors-compact -->\n<!-- /generated:errors-compact -->\n", encoding="utf-8")
            self.assertTrue(docs.refresh(path, required=("errors-compact",)))
            self.assertIn("- `cycle`:", path.read_text(encoding="utf-8"))
            self.assertNotIn("| Code |", path.read_text(encoding="utf-8"))

    def test_committed_docs_are_fresh(self):
        files = [docs.EXAMPLES / name for name in docs.FILES]
        if not all(f.exists() for f in files):
            self.skipTest("the guide files are not committed yet")
        for f in files:
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / f.name
                copy.write_bytes(f.read_bytes())
                self.assertFalse(docs.refresh(copy, required=docs.REQUIRED[f.name]), f"{f.name} is stale; run: {COMMAND}")


class LlmGuideTests(unittest.TestCase):
    def test_guide_matches_committed_file(self):
        committed = (docs.EXAMPLES / "PIPELINE-LLM.md").read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        self.assertEqual(docs.llm_guide().replace("\r\n", "\n"), committed, f"stale; run: {COMMAND}")

    def test_guide_has_every_op(self):
        text = docs.llm_guide()
        for op_id in CATALOG:
            self.assertIn(f"### {op_id}", text)
        self.assertIn("### switch", text)

    def test_guide_found_from_another_directory(self):
        import os
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                docs.llm_guide.cache_clear()
                self.assertIn("### switch", docs.llm_guide())
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
