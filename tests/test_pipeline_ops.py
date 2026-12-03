import json
import unittest
from types import SimpleNamespace

from deep_agents_demo.features.pipelines.ops import CATALOG, OpContext, capabilities, catalog_view

ctx = OpContext(run_id="r", node_id="n", model=None, folder=None, deliver=lambda **k: {}, attachments=None, chat="c")


class OpsTest(unittest.TestCase):
    def test_filter_merge(self):
        out = CATALOG["data.filter@1"].run(ctx, {"items": [{"u": "high"}, {"u": "low"}],
                                                 "where": {"left": {"$ref": "item.u"}, "op": "eq", "right": "high"}})
        self.assertEqual(out, {"items": [{"u": "high"}], "count": 1})
        out = CATALOG["data.merge@1"].run(ctx, {"values": {"a": 1, "b": [2]}})
        self.assertEqual(out, {"a": 1, "b": [2]})

    def test_render_markdown_shapes(self):
        out = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
            {"heading": "S", "value": "para"}, {"heading": "K", "value": ["a", "b"]},
            {"heading": "C", "value": {"category": "billing", "urgency": None}},
            {"heading": "R", "value": [{"a": 1, "b": 2}]}]})
        self.assertEqual(out["content"], "# T\n\n## S\n\npara\n\n## K\n\n- a\n- b\n\n## C\n\n| Field | Value |\n|---|---|\n"
                         "| category | billing |\n| urgency | — |\n\n## R\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
        self.assertEqual(out["format"], "markdown")

    def test_render_escapes_pipes_in_cells(self):
        out = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
            {"heading": "C", "value": {"k": "x|y"}}]})
        self.assertIn(r"| k | x\|y |", out["content"])

    def test_render_nested_value_is_a_fenced_json_block(self):
        out = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
            {"heading": "D", "value": {"a": {"x": "```"}, "b": "line1\nline2"}}]})
        self.assertIn("**a**\n\n````json\n{\n  \"x\": \"```\"\n}\n````", out["content"])

    def test_render_long_or_multi_line_objects_are_not_tables(self):
        for value in ({"a": "x" * 121}, {"a": "x\ny"}, [{"s": "one", "b": "a\nb"},{"s": "two", "b": "c"}]):
            out = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
                {"heading": "D", "value": value}]})
            self.assertNotIn("| ", out["content"])
            self.assertIn("**a**" if isinstance(value, dict) else "**s**", out["content"])
        out = CATALOG["report.render@1"].run(ctx, {"format": "markdown", "title": "T", "sections": [
            {"heading": "D", "value": {"a": "x" * 120}}]})
        self.assertIn("| a | " + "x" * 120 + " |", out["content"])

    def test_render_json(self):
        out = CATALOG["report.render@1"].run(ctx, {"format": "json", "title": "T", "sections": [
            {"heading": "S", "value": "para"}]})
        self.assertEqual(json.loads(out["content"]), {"title": "T", "sections": {"S": "para"}})
        self.assertIn("\n  ", out["content"])
        self.assertEqual(out["format"], "json")

    def test_catalog_view_lists_every_op_with_schemas(self):
        view = catalog_view()
        self.assertGreaterEqual(len(view), 3)
        for entry in view:
            for key in ("id", "description", "kind", "args", "output"):
                self.assertIn(key, entry)
        self.assertEqual([e["id"] for e in catalog_view("data.merge@1")], ["data.merge@1"])

    def test_capabilities(self):
        s = SimpleNamespace(file_output="auto", disabled_tools=[])
        self.assertEqual(capabilities(s), frozenset({"model", "file_output"}))
        s = SimpleNamespace(file_output="never", disabled_tools=[])
        self.assertEqual(capabilities(s), frozenset({"model"}))
        s = SimpleNamespace(file_output="auto", disabled_tools=["send_file"])
        self.assertEqual(capabilities(s), frozenset({"model"}))


if __name__ == "__main__":
    unittest.main()
