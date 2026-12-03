"""Pipelines: the definition format, input binding, values, conditions and the schema subset."""
import json
import unittest
from pathlib import Path

from deep_agents_demo.features.pipelines.conditions import (
    ConditionError, condition_refs, evaluate)
from deep_agents_demo.features.pipelines.definition import (
    DefinitionError, canonical_json, parse_definition)
from deep_agents_demo.features.pipelines.schema import (
    check_schema, check_value, field_schema, to_model)
from deep_agents_demo.features.pipelines.values import (
    InputError, ValueResolutionError, bind_inputs, ref_target, resolve)

TRIAGE = json.loads(
    (Path(__file__).parent / "fixtures" / "pipelines" / "triage.json").read_text(encoding="utf-8"))


def _node(i):
    return {"id": f"n{i}", "op": "data.merge@1", "args": {}}


def _base(**changes):
    d = {"schema_version": 1, "nodes": [_node(0)], "control": {"start": "n0"}}
    d.update(changes)
    return d


class NameRegexTests(unittest.TestCase):
    def test_name_patterns_are_anchored(self):
        from deep_agents_demo.features.pipelines.definition import INPUT_NAME_RE, NAME_RE
        self.assertIsNone(NAME_RE.match("ok name"))
        self.assertIsNone(NAME_RE.match("ok\n"))
        self.assertIsNone(INPUT_NAME_RE.match("ok name"))
        self.assertIsNone(INPUT_NAME_RE.match("ok\n"))
        self.assertTrue(NAME_RE.match("ok-name") and INPUT_NAME_RE.match("ok_name"))


class DefinitionTests(unittest.TestCase):
    def test_triage_example_parses(self):
        d = parse_definition(TRIAGE)
        self.assertEqual(d.start, "read")
        self.assertEqual(d.after_all, ((("summary", "keywords", "classify"), "route"),))
        self.assertEqual(len(d.nodes), 12)
        self.assertEqual(d.next["read"], ("summary", "keywords", "classify"))
        self.assertEqual(len(d.nodes["route"].routes), 3)
        self.assertEqual(d.inputs["min_confidence"].maximum, 1)
        self.assertEqual(d.finish["deliver"]["status"], "completed")
        self.assertIsInstance(parse_definition(json.dumps(TRIAGE)), type(d))

    def _diag(self, source):
        with self.assertRaises(DefinitionError) as cm:
            parse_definition(source)
        return cm.exception.diagnostics

    def test_shape_errors_name_their_path(self):
        with self.subTest("unknown top-level key"):
            diag = self._diag(_base(trigger={}))
            self.assertEqual((diag[0].code, diag[0].path), ("unknown_field", "trigger"))
        with self.subTest("node without op"):
            nodes = [_node(0), _node(1), {"id": "x"}]
            diag = self._diag(_base(nodes=nodes))
            self.assertEqual((diag[0].code, diag[0].path), ("missing_field", "nodes[2].op"))
        with self.subTest("for_each"):
            nodes = [dict(_node(0), for_each="x")]
            diag = self._diag(_base(nodes=nodes))
            self.assertEqual((diag[0].code, diag[0].path), ("not_supported", "nodes[0].for_each"))
        with self.subTest("duplicate id"):
            diag = self._diag(_base(nodes=[_node(0), _node(0)]))
            self.assertEqual(diag[0].code, "duplicate_node")
        with self.subTest("schema version"):
            diag = self._diag(_base(schema_version=2))
            self.assertEqual(diag[0].code, "unsupported_schema_version")
        with self.subTest("too many nodes"):
            diag = self._diag(_base(nodes=[_node(i) for i in range(51)]))
            self.assertEqual(diag[0].code, "too_many_nodes")
        with self.subTest("too many inputs"):
            inputs = {f"i{i}": {"type": "string"} for i in range(21)}
            diag = self._diag(_base(inputs=inputs))
            self.assertEqual(diag[0].code, "too_many_inputs")
        with self.subTest("too large"):
            diag = self._diag(_base(description="x" * 70000))
            self.assertEqual(diag[0].code, "too_large")
        with self.subTest("bad json"):
            diag = self._diag("{not json")
            self.assertEqual(diag[0].code, "invalid_json")

    def test_input_fields_are_type_checked(self):
        cases = [
            ({"type": "enum", "values": 5}, "inputs.x.values"),
            ({"type": "integer", "minimum": "a"}, "inputs.x.minimum"),
            ({"type": "number", "maximum": True}, "inputs.x.maximum"),
            ({"type": "string", "min_length": 1.5}, "inputs.x.min_length"),
            ({"type": "string", "max_length": "9"}, "inputs.x.max_length"),
            ({"type": "list", "items": "string", "max_items": "2"}, "inputs.x.max_items"),
            ({"type": "string", "description": 3}, "inputs.x.description"),
            ({"type": "string", "required": "yes"}, "inputs.x.required"),
            ({"type": "list", "items": "date"}, "inputs.x.items"),
        ]
        for spec, path in cases:
            with self.subTest(path):
                diag = self._diag(_base(inputs={"x": spec}))
                self.assertEqual((diag[0].code, diag[0].path), ("invalid_type", path))

    def test_names_are_matched_whole(self):
        from deep_agents_demo.features.pipelines.definition import INPUT_NAME_RE, NAME_RE
        for name in ("abc\n", "abc\r"):
            self.assertIsNone(NAME_RE.fullmatch(name))
        self.assertIsNone(INPUT_NAME_RE.fullmatch("a\n"))
        raw = json.loads(json.dumps(TRIAGE))
        raw["inputs"]["bad\n"] = {"type": "string"}
        with self.assertRaises(DefinitionError):
            parse_definition(raw)

    def test_input_defaults_are_checked(self):
        bad = [
            {"type": "integer", "minimum": 0, "default": -1},
            {"type": "enum", "values": ["a"], "default": "b"},
            {"type": "file", "default": "a1"},
            {"type": "list", "items": "string", "default": [1]},
        ]
        for spec in bad:
            with self.subTest(spec):
                diag = self._diag(_base(inputs={"x": spec}))
                self.assertEqual((diag[0].code, diag[0].path), ("invalid_default", "inputs.x.default"))
        parse_definition(_base(inputs={"x": {"type": "integer", "minimum": 0, "default": 0}}))

    def test_canonical_json_is_sorted_and_stable(self):
        text = canonical_json({"b": 1, "a": "é"})
        self.assertEqual(text, '{\n  "a": "é",\n  "b": 1\n}\n')


class InputTests(unittest.TestCase):
    def test_bind_inputs_applies_defaults_and_bounds(self):
        d = parse_definition(TRIAGE)
        v = bind_inputs(d, {"file": "a2"})
        self.assertEqual(v["min_confidence"], 0.6)
        self.assertEqual(v["categories"], ["billing", "technical", "sales", "other"])
        self.assertEqual(v["file"], "a2")
        with self.assertRaisesRegex(InputError, "min_confidence"):
            bind_inputs(d, {"file": "a2", "min_confidence": 2})
        with self.assertRaisesRegex(InputError, "file"):
            bind_inputs(d, {})
        with self.assertRaisesRegex(InputError, "categories"):
            bind_inputs(d, {"file": "a2", "categories": [1]})
        with self.assertRaisesRegex(InputError, "nope"):
            bind_inputs(d, {"file": "a2", "nope": 1})

    def test_bind_inputs_default_is_a_copy(self):
        d = parse_definition(TRIAGE)
        bind_inputs(d, {"file": "a2"})["categories"].append("x")
        self.assertEqual(len(bind_inputs(d, {"file": "a2"})["categories"]), 4)


class ValueTests(unittest.TestCase):
    def test_resolve_ref_template_one_of(self):
        results = {"classify": {"category": "billing", "confidence": 0.9},
                   "normal_move": {"path": "billing/m.txt"}}
        self.assertEqual(resolve({"$template": "{nodes.classify.category}/urgent"}, {}, results),
                         "billing/urgent")
        self.assertEqual(resolve({"one_of": [{"$ref": "nodes.review.path"},
                                             {"$ref": "nodes.normal_move.path"}]}, {}, results),
                         "billing/m.txt")
        self.assertEqual(resolve({"one_of": [{"$ref": "nodes.x"}], "else": "none"}, {}, results),
                         "none")
        self.assertEqual(resolve("{literal}", {}, results), "{literal}")
        self.assertEqual(resolve({"$template": "a {{b}} {inputs.n}"}, {"n": 3}, results), "a {b} 3")
        self.assertEqual(resolve({"a": [{"$ref": "inputs.n"}, 1]}, {"n": 3}, results), {"a": [3, 1]})
        with self.assertRaises(ValueResolutionError):
            resolve({"$template": "{nodes.classify}"}, {}, results)
        with self.assertRaises(ValueResolutionError):
            resolve({"one_of": [{"$ref": "nodes.x"}]}, {}, results)
        with self.assertRaises(ValueResolutionError):
            resolve({"$ref": "nodes.classify.nothing"}, {}, results)
        with self.assertRaises(ValueResolutionError):
            resolve({"$ref": "nodes.missing"}, {}, results)

    def test_ref_target(self):
        self.assertEqual(ref_target({"$ref": "nodes.a.b.c"}), ("nodes", "a", ("b", "c")))
        self.assertEqual(ref_target({"$ref": "inputs.file"}), ("inputs", "file", ()))
        self.assertIsNone(ref_target("nodes.a"))
        self.assertIsNone(ref_target({"x": 1}))


class ConditionTests(unittest.TestCase):
    @staticmethod
    def _ev(cond, **names):
        return evaluate(cond, lambda o: names[o["$ref"]] if isinstance(o, dict) else o)

    def test_conditions(self):
        a = {"$ref": "a"}
        self.assertTrue(self._ev({"left": a, "op": "eq", "right": "x"}, a="x"))
        self.assertTrue(self._ev({"left": a, "op": "ne", "right": "y"}, a="x"))
        self.assertTrue(self._ev({"left": a, "op": "in", "right": ["x", "y"]}, a="x"))
        self.assertTrue(self._ev({"left": a, "op": "not_in", "right": ["z"]}, a="x"))
        self.assertTrue(self._ev({"left": a, "op": "is_null"}, a=None))
        self.assertTrue(self._ev({"left": a, "op": "not_null"}, a=1))
        self.assertTrue(self._ev({"left": a, "op": "lte", "right": 2}, a=2))
        self.assertFalse(self._ev({"left": a, "op": "gt", "right": 2}, a=2))
        null = {"left": a, "op": "is_null"}
        lt = {"left": a, "op": "lt", "right": 1}
        self.assertTrue(self._ev({"any": [null, lt]}, a=None))
        self.assertFalse(self._ev({"all": [null, lt]}, a=0))
        self.assertTrue(self._ev({"not": null}, a=0))
        with self.assertRaises(ConditionError):
            self._ev(lt, a=None)
        with self.assertRaises(ConditionError):
            self._ev(lt, a="s")
        with self.assertRaises(ConditionError):
            self._ev({"left": a, "op": "in", "right": "xyz"}, a="x")
        with self.assertRaises(ConditionError):
            self._ev({"left": a, "op": "like", "right": 1}, a="x")

    def test_condition_refs(self):
        cond = {"any": [{"left": {"$ref": "nodes.a.b"}, "op": "is_null"},
                        {"not": {"left": {"$ref": "inputs.m"}, "op": "lt",
                                 "right": {"$ref": "nodes.c"}}},
                        {"left": 1, "op": "eq", "right": "x"}]}
        self.assertEqual(condition_refs(cond),
                         [{"$ref": "nodes.a.b"}, {"$ref": "inputs.m"}, {"$ref": "nodes.c"}])


class SchemaTests(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {
        "keywords": {"type": "array", "items": {"type": "string"}, "max_items": 2},
        "note": {"type": "string", "nullable": True, "max_length": 5}},
        "required": ["keywords"]}

    def test_schema_subset(self):
        self.assertEqual(check_schema(self.SCHEMA), [])
        deep = {"type": "object", "properties": {"a": {"type": "object", "properties": {
            "b": {"type": "object", "properties": {"c": {"type": "string"}}}}}}}
        self.assertTrue(any("depth" in e for e in check_schema(deep)))
        self.assertTrue(check_schema({"type": "object", "properties": {}, "required": ["x"]}))
        self.assertTrue(check_schema({"type": "date"}))
        self.assertTrue(check_schema({"type": "string", "pattern": "x"}))

        self.assertEqual(check_value(self.SCHEMA, {"keywords": ["a"], "note": None}), [])
        self.assertEqual(check_value(self.SCHEMA, {"keywords": ["a"]}), [])
        errs = check_value(self.SCHEMA, {"note": 3})
        self.assertTrue(any("keywords" in e and "required" in e for e in errs))
        self.assertTrue(any("note" in e for e in errs))
        self.assertTrue(check_value(self.SCHEMA, {"keywords": ["a", "b", "c"]}))
        self.assertTrue(check_value(self.SCHEMA, {"keywords": [1]}))
        self.assertTrue(check_value({"type": "integer"}, True))
        self.assertTrue(check_value({"type": "string", "enum": ["a"]}, "b"))

    def test_to_model_and_field_schema(self):
        model = to_model(self.SCHEMA, "Out")
        js = model.model_json_schema()
        self.assertEqual(js["required"], ["keywords"])
        self.assertEqual(model(keywords=["a"]).keywords, ["a"])
        self.assertIsNone(field_schema(self.SCHEMA, ("nope",)))
        self.assertEqual(field_schema(self.SCHEMA, ("keywords",))["type"], "array")
        self.assertIs(field_schema(self.SCHEMA, ()), self.SCHEMA)


if __name__ == "__main__":
    unittest.main()
