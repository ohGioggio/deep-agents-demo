"""The authoring eval's decision-step case: its checker accepts a valid decide pipeline and rejects the rest.
No network."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import pipeline_authoring  # noqa: E402

DECIDE = {
    "schema_version": 1,
    "inputs": {"file": {"type": "file", "required": True}},
    "nodes": [
        {"id": "read", "op": "file.read_text@1", "args": {"file": {"$ref": "inputs.file"}}},
        {"id": "urgent", "op": "decide.check@1", "args": {
            "text": {"$ref": "nodes.read.text"}, "question": "Does the customer need an answer today?"}},
        {"id": "route", "op": "switch", "routes": [
            {"when": {"left": {"$ref": "nodes.urgent.probability"}, "op": "gt", "right": 0.7}, "go_to": "draft"},
            {"otherwise": "wait"}]},
        {"id": "draft", "op": "llm.write@1", "args": {
            "instructions": "Write a short reply.", "context": {"message": {"$ref": "nodes.read.text"}}}},
        {"id": "wait", "op": "data.merge@1", "args": {"values": {"note": "It can wait."}}},
        {"id": "report", "op": "report.render@1", "args": {"format": "markdown", "title": "Triage", "sections": [
            {"heading": "Answer", "value": {"one_of": [{"$ref": "nodes.draft"}, {"$ref": "nodes.wait"}]}}]}},
        {"id": "deliver", "op": "file.deliver@1", "args": {"name": "report.md", "content": {"$ref": "nodes.report.content"}}},
    ],
    "control": {"start": "read", "next": {"read": ["urgent"], "urgent": ["route"], "draft": ["report"],
                                          "wait": ["report"], "report": ["deliver"]}},
}


def without_decide():
    raw = json.loads(json.dumps(DECIDE))
    raw["nodes"][1] = {"id": "urgent", "op": "llm.classify@1", "args": {
        "text": {"$ref": "nodes.read.text"}, "labels": {"urgent": ["yes", "no"]}}}
    raw["nodes"][2]["routes"][0]["when"] = {"left": {"$ref": "nodes.urgent.urgent"}, "op": "eq", "right": "yes"}
    return raw


class DecisionCaseTests(unittest.TestCase):
    def test_the_case_asks_for_a_decision_step(self):
        self.assertIn("decision", pipeline_authoring.DECISION_REQUEST.lower())
        self.assertNotIn(pipeline_authoring.DECISION_REQUEST, pipeline_authoring.REQUESTS)

    def test_a_valid_decide_pipeline_passes(self):
        row = pipeline_authoring.judge_decision(json.dumps(DECIDE))
        self.assertEqual((row["result"], row["codes"]), ("valid", []))

    def test_a_valid_pipeline_without_a_decide_step_is_rejected(self):
        text = json.dumps(without_decide())
        self.assertEqual(pipeline_authoring.judge(text)["result"], "valid")  # the plain judge accepts it
        row = pipeline_authoring.judge_decision(text)
        self.assertEqual(row["result"], "no decide step")

    def test_an_invalid_or_non_json_reply_is_still_rejected(self):
        self.assertEqual(pipeline_authoring.judge_decision("hello")["result"], "not JSON")
        self.assertEqual(pipeline_authoring.judge_decision("{}")["result"], "invalid")

    def test_a_decide_step_with_a_bad_reference_is_invalid(self):
        raw = json.loads(json.dumps(DECIDE))
        raw["nodes"][2]["routes"][0]["when"]["left"] = {"$ref": "nodes.urgent.nope"}
        self.assertEqual(pipeline_authoring.judge_decision(json.dumps(raw))["result"], "invalid")

    def test_dry_run_lists_the_case(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(pipeline_authoring.main(["--dry-run"]), 0)
        self.assertIn("decision-step case", out.getvalue())
        self.assertIn(pipeline_authoring.DECISION_REQUEST, out.getvalue())


if __name__ == "__main__":
    unittest.main()
