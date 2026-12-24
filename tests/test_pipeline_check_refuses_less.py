"""Checks that must not refuse what runs: switches on the same condition, and a probability used as text."""
import unittest

import test_pipeline_engine as engine
from test_pipeline_decide import ALL, CLASSIFY, SCORE, pipeline
from test_pipeline_engine import StubModel, start
from test_pipeline_validate import graph, merge, switch

from deep_agents_demo.features.pipelines.validate import validate


def is_a(value="a", op="eq"):
    return {"left": {"$ref": "inputs.x"}, "op": op, "right": value}


def twice(second, alternatives=("A",)):
    """switch s (x == a: A, else n), join j, switch t (second: r, else o); r reads a one_of."""
    one = {"one_of": [{"$ref": f"nodes.{n}"} for n in alternatives]}
    nodes = [switch("s", [{"when": is_a(), "go_to": "A"}, {"otherwise": "n"}]), merge("A"), merge("n"), merge("j"),
             switch("t", [{"when": second, "go_to": "r"}, {"otherwise": "o"}]), merge("r", {"v": one}), merge("o")]
    return graph(nodes, {"A": ["j"], "n": ["j"], "j": ["t"]}, inputs={"x": {"type": "string"}})


def codes(definition):
    return [d.code for d in validate(definition, capabilities=ALL)]


class SameConditionTests(unittest.TestCase):
    setUp, runner = engine.EngineTests.setUp, engine.EngineTests.runner

    def test_a_second_switch_on_the_same_condition_is_the_same_choice(self):
        d = twice(is_a())
        self.assertEqual(codes(d), [])
        for x, ran, skipped in (("a", "r", "o"), ("b", "o", "r")):
            result = self.runner(StubModel()).run(start(d, {"x": x}))
            self.assertEqual(result.status, "completed", result.error)
            statuses = self.statuses(result.run_id)
            self.assertEqual((statuses[ran], statuses[skipped]), ("ok", "skipped"), x)

    statuses = engine.EngineTests.statuses

    def test_a_different_condition_still_leaves_a_gap(self):
        for second in (is_a("b"), is_a(op="ne"), {"left": {"$ref": "inputs.x"}, "op": "not_null"}):
            self.assertEqual(codes(twice(second)), ["one_of_incomplete"], second)

    def test_a_branch_that_is_really_missing(self):
        # the same condition, but r is on the branch where only n has run
        d = twice(is_a())
        d["nodes"][4]["routes"] = [{"when": is_a(), "go_to": "o"}, {"otherwise": "r"}]
        self.assertEqual(codes(d), ["one_of_incomplete"])


class ProbabilityAsTextTests(unittest.TestCase):
    def check(self, step, op, args):
        d = pipeline(step)
        d["nodes"].append({"id": "u", "op": op, "args": args})
        d["control"]["next"] = {"c": ["u"]}
        return codes(d)

    def test_a_probability_used_as_text_is_accepted(self):
        for step, ref in ((CLASSIFY, "nodes.c.team.probabilities.tech"), (SCORE, "nodes.c.probabilities.0")):
            self.assertEqual(self.check(step, "llm.summarize@1", {"text": {"$ref": ref}}), [], ref)
            self.assertEqual(self.check(step, "report.render@1", {
                "format": "markdown", "title": {"$ref": ref}, "sections": []}), [], ref)

    def test_an_unknown_one_and_other_type_errors_are_still_refused(self):
        self.assertEqual(self.check(CLASSIFY, "llm.summarize@1",
                                    {"text": {"$ref": "nodes.c.team.probabilities.tehc"}}), ["unknown_ref"])
        self.assertEqual(self.check(SCORE, "llm.summarize@1", {"text": {"$ref": "nodes.c.score"}}),
                         ["type_mismatch"])
        self.assertEqual(self.check(CLASSIFY, "llm.summarize@1", {"text": {"$ref": "nodes.c.team.confidence"}}),
                         ["type_mismatch"])

if __name__ == "__main__":
    unittest.main()
