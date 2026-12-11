"""examples/pipelines/inbox-triage-decide: valid with the decider, refused without it, the fixture is its copy."""
import json
import unittest
from pathlib import Path

from deep_agents_demo.features.pipelines.validate import validate

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "pipelines" / "inbox-triage-decide" / "pipeline.json"
FIXTURE = ROOT / "tests" / "fixtures" / "pipelines" / "triage_decide.json"
WITH = frozenset({"file_output", "decider"})


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ExampleTests(unittest.TestCase):
    def test_it_validates_with_the_decider(self):
        self.assertEqual(validate(load(EXAMPLE), capabilities=WITH), [])

    def test_it_is_refused_without_the_decider(self):
        codes = [d.code for d in validate(load(EXAMPLE), capabilities=frozenset({"file_output"}))]
        self.assertEqual(codes, ["capability_unavailable"])

    def test_the_fixture_is_the_same_file(self):
        self.assertEqual(load(FIXTURE), load(EXAMPLE))

    def test_one_decide_step_gives_both_fields_and_the_switch_uses_its_confidence(self):
        definition = load(EXAMPLE)
        nodes = {n["id"]: n for n in definition["nodes"]}
        self.assertEqual(nodes["classify"]["op"], "decide.classify@1")
        self.assertEqual(set(nodes["classify"]["args"]["labels"]), {"category", "urgency"})
        self.assertNotIn("llm.classify@1", [n["op"] for n in definition["nodes"]])
        text = json.dumps(nodes["route"])
        self.assertIn("nodes.classify.category.confidence", text)
        self.assertIn("nodes.classify.urgency.label", text)

    def test_the_report_shows_the_probabilities(self):
        report = next(n for n in load(EXAMPLE)["nodes"] if n["id"] == "report")
        refs = [s["value"].get("$ref") for s in report["args"]["sections"]]
        self.assertIn("nodes.classify.category", refs)
        self.assertIn("nodes.classify.urgency", refs)

    def test_the_messages_are_the_inbox_triage_ones(self):
        self.assertFalse((EXAMPLE.parent / "inbox").exists())
        self.assertEqual(len(list((EXAMPLE.parents[1] / "inbox-triage" / "inbox").glob("*.txt"))), 5)


if __name__ == "__main__":
    unittest.main()
