"""`/pipeline check` refuses what would fail or lose data in a run, and keeps accepting what works."""
import unittest

from test_pipeline_decide import ALL, CHECK, CLASSIFY, SCORE, pipeline
from test_pipeline_llm import ScriptedModel, run
from test_pipeline_validate import graph, merge, switch

from deep_agents_demo.features.pipelines import docs
from deep_agents_demo.features.pipelines.ops import CATALOG, NodeFailed
from deep_agents_demo.features.pipelines.validate import validate

C = {"left": 1, "op": "eq", "right": 1}


def node(op, args, inputs=None):
    return graph([{"id": "n", "op": op, "args": args}], {}, inputs=inputs or {})


def codes(definition, **kw):
    return [d.code for d in validate(definition, **kw)]


def classify(labels, op="llm.classify@1", **kw):
    return codes(node(op, {"text": "t", "labels": labels}, **kw), capabilities=ALL)


def report(sections, fmt="markdown"):
    return codes(node("report.render@1", {"format": fmt, "title": "T", "sections": sections}))


class LabelTests(unittest.TestCase):
    def test_labels_that_cannot_work_are_refused(self):
        for labels in ({"reason": ["a", "b"]}, {"confidence": ["a"]}, {"_id": ["a"]}, {"model_dump": ["a"]},
                       {"confidence": {"$ref": "inputs.c"}}):
            self.assertEqual(classify(labels, inputs={"c": {"type": "list", "items": "string"}}),
                             ["reserved_name"], labels)
        for labels in ({"l": [1, 2]}, {"u": "high"}, {}, {"u": []}, {"u": ["a", ""]}, {"u": {"$template": "x"}}):
            self.assertEqual(classify(labels), ["invalid_value"], labels)

    def test_nearby_valid_labels(self):
        inputs = {"cats": {"type": "list", "items": "string"}, "one": {"type": "string"}}
        for labels in ({"reasons": ["a", "b"]}, {"schema": ["a"]}, {"u": ["high"]}, {"u": {"$ref": "inputs.cats"}},
                       {"u": ["a", {"$ref": "inputs.one"}]}):
            self.assertEqual(classify(labels, inputs=inputs), [], labels)
        # decide.classify nests its answers, so these names are free there
        self.assertEqual(classify({"reason": ["a"], "confidence": ["b"]}, "decide.classify@1"), [])

    def test_the_same_rule_holds_for_values_known_only_at_run_time(self):
        for labels in ({"reason": ["a"]}, {"u": []}, {"u": "high"}, {"u": [1]}):
            with self.assertRaises(NodeFailed) as cm:
                run("llm.classify@1", {"text": "t", "labels": labels}, ScriptedModel([]))
            self.assertEqual(cm.exception.code, "invalid_value", labels)

    def test_an_empty_level_is_refused(self):
        for levels, want in ((["", "bad"], ["invalid_value"]), (["ok", "bad"], [])):
            raw = pipeline({"op": "decide.score@1", "args": {**SCORE["args"], "levels": levels}})
            found = validate(raw, capabilities=ALL)
            self.assertEqual([d.code for d in found], want, levels)


class ProbabilityTests(unittest.TestCase):
    def check(self, step, ref):
        return codes(pipeline(step, ref), capabilities=ALL)

    def test_a_branch_on_a_label_or_level_that_does_not_exist(self):
        dotted = {"op": "decide.classify@1", "args": {**CLASSIFY["args"], "labels": {"plan": ["v1.0", "x"]}}}
        for step, ref in ((CLASSIFY, "nodes.c.team.probabilities.tehc"), (SCORE, "nodes.c.probabilities.7"),
                          (dotted, "nodes.c.plan.probabilities.v1.0")):
            self.assertEqual(self.check(step, ref), ["unknown_ref"], ref)

    def test_existing_and_unknowable_labels_are_accepted(self):
        self.assertEqual(self.check(CLASSIFY, "nodes.c.team.probabilities.tech"), [])
        self.assertEqual(self.check(SCORE, "nodes.c.probabilities.0"), [])
        self.assertEqual(self.check(CHECK, "nodes.c.probability"), [])
        for step, ref, spec in (
                ({"op": "decide.classify@1", "args": {**CLASSIFY["args"], "labels": {"team": {"$ref": "inputs.c"}}}},
                 "nodes.c.team.probabilities.any", {"type": "list", "items": "string"}),
                ({"op": "decide.score@1", "args": {**SCORE["args"], "levels": {"$ref": "inputs.c"}}},
                 "nodes.c.probabilities.7", {"type": "list", "items": "string"})):
            raw = pipeline(step, ref)
            raw["inputs"]["c"] = spec
            self.assertEqual(codes(raw, capabilities=ALL), [], ref)

    def test_the_guide_says_what_a_label_in_a_reference_may_hold(self):
        self.assertRegex(docs._NOTES[("decide.classify@1", "labels")], "space, dot or brace")


class NameTests(unittest.TestCase):
    def test_node_ids_the_engine_cannot_hold(self):
        for bad in ("a:b", "a|b", "__start__", "__end__"):
            self.assertEqual(codes(graph([merge(bad)], {})), ["reserved_name"], bad)
        for good in ("a.b", "inputs", "results", "start", "__a__", "a-b"):
            self.assertEqual(codes(graph([merge(good)], {})), [], good)

    def test_schema_properties_pydantic_cannot_hold(self):
        def extract(name):
            schema = {"type": "object", "properties": {name: {"type": "string"}}, "required": [name]}
            return codes(node("llm.extract@1", {"text": "t", "instructions": "i", "schema": schema}))
        for bad in ("_id", "model_config", "model_dump", "__base__", "model_validate"):
            self.assertEqual(extract(bad), ["invalid_schema"], bad)
        for good in ("id", "model_name", "schema", "json", "copy", "a_"):
            self.assertEqual(extract(good), [], good)


class ReportTests(unittest.TestCase):
    def test_a_section_without_heading_or_value(self):
        for section in ({"title": "x", "value": 1}, {"heading": "x"}, {}):
            self.assertEqual(report([section]), ["invalid_section"], section)
        self.assertEqual(report([{"heading": "x", "value": None}]), [])
        self.assertEqual(report([{"heading": {"$template": "h"}, "value": 1, "extra": 1}]), [])

    def test_equal_headings_in_a_json_report(self):
        twice = [{"heading": "Answer", "value": 1}, {"heading": "Answer", "value": 2}]
        self.assertEqual(report(twice, "json"), ["duplicate_heading"])
        self.assertEqual(report(twice), [])  # Markdown keeps both
        self.assertEqual(report([twice[0], {"heading": "Other", "value": 2}], "json"), [])

    def test_headings_equal_only_at_run_time_keep_both_values(self):
        out = CATALOG["report.render@1"].run(None, {"format": "json", "title": "T", "sections": [
            {"heading": "A", "value": 1}, {"heading": "A (2)", "value": 2}, {"heading": "A", "value": 3}]})
        self.assertEqual(out["content"].count('"A'), 3)
        for value in ('"A": 1', '"A (2)": 2', '"A (3)": 3'):
            self.assertIn(value, out["content"])

    def test_a_referenced_section_without_a_value_names_the_problem(self):
        with self.assertRaises(NodeFailed) as cm:
            CATALOG["report.render@1"].run(None, {"format": "markdown", "title": "T", "sections": [{"heading": "h"}]})
        self.assertIn("'value'", cm.exception.message)


class LimitTests(unittest.TestCase):
    def test_negative_limits(self):
        for op, args in (("llm.summarize@1", {"text": "t"}), ("llm.write@1", {"instructions": "i", "context": {}})):
            self.assertEqual(codes(node(op, {**args, "max_chars": -5})), ["invalid_limit"], op)
            for good in (0, 1, 600):
                self.assertEqual(codes(node(op, {**args, "max_chars": good})), [], (op, good))


def joined(alternatives, one):
    nodes = [switch("s", [{"when": C, "go_to": "a"}, {"when": C, "go_to": "b"}, {"otherwise": "c"}]),
             merge("a"), merge("b"), merge("c"), merge("j", {"v": one})]
    return graph(nodes, {"a": ["j"], "b": ["j"], "c": ["j"]})


class OneOfTests(unittest.TestCase):
    A, B, D = ({"$ref": f"nodes.{n}"} for n in "abc")

    def test_one_of_that_misses_a_branch(self):
        d = joined(None, {"one_of": [self.A, self.B]})
        self.assertEqual(codes(d), ["one_of_incomplete"])
        d = joined(None, {"one_of": [self.A]})
        d["outputs"] = {"o": {"one_of": [self.A, self.B]}}
        self.assertEqual(codes(d), ["one_of_incomplete", "one_of_incomplete"])

    def test_covering_or_with_else(self):
        for one in ({"one_of": [self.A, self.B, self.D]}, {"one_of": [self.A, self.B], "else": "x"},
                    # the inner one_of is only read when a did not run
                    {"one_of": [self.A], "else": {"one_of": [self.B, self.D]}}):
            self.assertEqual(codes(joined(None, one)), [], one)

    def test_a_consumer_on_one_branch_needs_only_that_branch(self):
        d = graph([switch("s", [{"when": C, "go_to": "a"}, {"otherwise": "c"}]), merge("a"),
                   merge("j", {"v": {"one_of": [self.A]}}), merge("c")], {"a": ["j"]})
        self.assertEqual(codes(d), [])


if __name__ == "__main__":
    unittest.main()
