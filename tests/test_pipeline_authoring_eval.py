"""The pipeline authoring eval: --dry-run loads the guide and lists the requests. No network."""
import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import pipeline_authoring  # noqa: E402


class ReplyTextTests(unittest.TestCase):
    def test_list_of_blocks_joins_text_parts(self):
        from langchain_core.messages import AIMessage
        reply = AIMessage(content=[{"type": "text", "text": '{"a":'}, {"type": "text", "text": " 1}"}])
        self.assertEqual(pipeline_authoring.reply_text(reply), '{"a": 1}')
        self.assertEqual(pipeline_authoring.reply_text(AIMessage(content="x")), "x")


class DryRunTests(unittest.TestCase):
    def test_dry_run_lists_requests_and_finds_the_file(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = pipeline_authoring.main(["--dry-run"])
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("PIPELINE-LLM.md", text)
        self.assertIn("3 requests", text)
        for request in pipeline_authoring.REQUESTS:
            self.assertIn(request, text)

    def test_judge_classifies_replies(self):
        self.assertEqual(pipeline_authoring.judge("hello")["result"], "not JSON")
        fenced = pipeline_authoring.judge("```json\n{}\n```")
        self.assertTrue(fenced["fenced"])
        self.assertEqual(fenced["result"], "not JSON")
        self.assertEqual(pipeline_authoring.judge("{}")["result"], "invalid")


if __name__ == "__main__":
    unittest.main()
