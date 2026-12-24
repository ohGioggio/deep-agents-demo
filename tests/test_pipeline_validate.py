import copy
import json
import time
import unittest
from pathlib import Path

from deep_agents_demo.features.pipelines.definition import parse_definition
from deep_agents_demo.features.pipelines.graph import _Graph, _count_bound, paths
from deep_agents_demo.features.pipelines.validate import validate
from pipeline_stub_ops import STUB_CATALOG as CATALOG

TRIAGE = json.loads((Path(__file__).parent / "fixtures" / "pipelines" / "triage.json").read_text(encoding="utf-8"))


def triage_with(**kw):
    """The triage fixture with the report's 'Draft answer' value replaced (report_section=...)."""
    d = copy.deepcopy(TRIAGE)
    report = next(n for n in d["nodes"] if n["id"] == "report")
    if "report_section" in kw:
        report["args"]["sections"][4]["value"] = kw["report_section"]
    return d


def merge(node_id, values=None):
    return {"id": node_id, "op": "data.merge@1", "args": {"values": values or {}}}


def graph(nodes, nxt, start=None, after_all=(), **extra):
    d = {"schema_version": 1, "nodes": nodes,
         "control": {"start": start or nodes[0]["id"], "next": nxt, "after_all": list(after_all)}}
    d.update(extra)
    return d


def switch(node_id, routes):
    return {"id": node_id, "op": "switch", "routes": routes}


def codes(diags):
    return [d.code for d in diags]


def only(testcase, diags):
    testcase.assertEqual(len(diags), 1, diags)
    return diags[0]


def check(d, code=None, **kw):
    """validate against the stub catalog."""
    return validate(d, catalog=CATALOG, **kw)


class ValidateTest(unittest.TestCase):
    def test_triage_example_is_valid(self):
        self.assertEqual(validate(TRIAGE, catalog=CATALOG), [])

    def test_real_catalog_validates_triage(self):
        self.assertEqual(validate(TRIAGE), [])

    def test_accepts_a_json_string(self):
        self.assertEqual(validate(json.dumps(TRIAGE), catalog=CATALOG), [])

    def test_shape_errors_come_back_as_diagnostics(self):
        d = copy.deepcopy(TRIAGE)
        d["bogus"] = 1
        self.assertEqual(codes(validate(d, catalog=CATALOG)), ["unknown_field"])
        self.assertEqual(codes(validate("{nope", catalog=CATALOG)), ["invalid_json"])

    def test_default_catalog_is_the_real_one(self):
        d = graph([merge("a")], {})
        self.assertEqual(validate(d), [])
        d["nodes"][0]["op"] = "nope@1"
        self.assertEqual(codes(validate(d)), ["unknown_op"])

    def test_unknown_op(self):
        d = graph([{"id": "a", "op": "nope@1", "args": {}}], {})
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.path, d_.node), ("unknown_op", "nodes[0].op", "a"))

    def test_unknown_input_ref(self):
        d = graph([merge("a", {"x": {"$ref": "inputs.missing"}})], {})
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.path), ("unknown_ref", "nodes[0].args.values.x"))

    def test_unknown_node_ref(self):
        d = graph([merge("a", {"x": {"$ref": "nodes.ghost.y"}})], {})
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.node), ("unknown_ref", "a"))

    def test_unknown_field_ref_and_extract_schema_fields(self):
        base = copy.deepcopy(TRIAGE)
        report = next(n for n in base["nodes"] if n["id"] == "report")
        report["args"]["sections"][1]["value"] = {"$ref": "nodes.keywords.keywords"}
        self.assertEqual(check(base), [])
        report["args"]["sections"][1]["value"] = {"$ref": "nodes.keywords.missing"}
        d_ = only(self, check(base))
        self.assertEqual((d_.code, d_.node, d_.path), ("unknown_ref", "report", "nodes[10].args.sections[1].value"))

    def test_malformed_ref_is_unknown_ref(self):
        d = graph([merge("a", {"x": {"$ref": "bogus"}})], {})
        self.assertEqual(codes(check(d)), ["unknown_ref"])

    def test_type_mismatch_on_an_argument(self):
        d = copy.deepcopy(TRIAGE)
        node = next(n for n in d["nodes"] if n["id"] == "summary")
        node["args"]["max_chars"] = {"$ref": "nodes.read.text"}
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.path, d_.node), ("type_mismatch", "nodes[1].args.max_chars", "summary"))

    def test_literal_type_mismatch_and_enum(self):
        d = copy.deepcopy(TRIAGE)
        node = next(n for n in d["nodes"] if n["id"] == "summary")
        node["args"]["max_chars"] = "many"
        self.assertEqual(codes(check(d)), ["type_mismatch"])
        report = next(n for n in d["nodes"] if n["id"] == "report")
        node["args"]["max_chars"] = 5
        report["args"]["format"] = "pdf"
        self.assertEqual(codes(check(d)), ["type_mismatch"])

    def test_file_input_matches_a_file_argument(self):
        d = copy.deepcopy(TRIAGE)
        self.assertEqual(check(d), [])
        node = next(n for n in d["nodes"] if n["id"] == "summary")
        node["args"]["max_chars"] = {"$ref": "inputs.file"}
        self.assertEqual(codes(check(d)), ["type_mismatch"])

    def test_template_is_a_string_and_accepted(self):
        d = copy.deepcopy(TRIAGE)
        node = next(n for n in d["nodes"] if n["id"] == "summary")
        node["args"]["instructions"] = {"$template": "about {nodes.read.name}"}
        self.assertEqual(check(d), [])
        node["args"]["max_chars"] = {"$template": "{nodes.read.chars}"}
        self.assertEqual(codes(check(d)), ["type_mismatch"])

    def test_schema_less_object_accepts_anything(self):
        d = graph([merge("a", {"x": {"$ref": "inputs.n"}}), merge("b", {"y": {"$ref": "nodes.a.anything"}})],
                  {"a": ["b"]}, inputs={"n": {"type": "integer", "default": 1}})
        self.assertEqual(check(d), [])

    def test_condition_comparison_sides(self):
        d = copy.deepcopy(TRIAGE)
        route = next(n for n in d["nodes"] if n["id"] == "route")
        route["routes"][1]["when"] = {"left": {"$ref": "nodes.classify.urgency"}, "op": "lt", "right": 3}
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.node), ("type_mismatch", "route"))
        route["routes"][1]["when"] = {"left": {"$ref": "nodes.classify.confidence"}, "op": "eq", "right": "high"}
        self.assertEqual(codes(check(d)), ["type_mismatch"])

    def test_condition_shape_errors(self):
        d = copy.deepcopy(TRIAGE)
        route = next(n for n in d["nodes"] if n["id"] == "route")
        route["routes"][1]["when"] = {"left": "x", "op": "is_null", "right": 1}
        self.assertEqual(codes(check(d)), ["invalid_condition"])
        route["routes"][1]["when"] = {"left": "x", "op": "wat", "right": 1}
        self.assertEqual(codes(check(d)), ["invalid_condition"])

    def test_condition_too_deep(self):
        leaf = {"left": 1, "op": "eq", "right": 1}
        ok = {"not": {"not": {"not": leaf}}}
        too_deep = {"not": ok}
        d = copy.deepcopy(TRIAGE)
        route = next(n for n in d["nodes"] if n["id"] == "route")
        route["routes"][1]["when"] = ok
        self.assertEqual(check(d), [])
        route["routes"][1]["when"] = too_deep
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.node), ("condition_too_deep", "route"))

    def test_item_refs_only_in_a_filter_where(self):
        flt = {"id": "f", "op": "data.filter@1", "args": {
            "items": [{"u": "high"}], "where": {"left": {"$ref": "item.u"}, "op": "eq", "right": "high"}}}
        self.assertEqual(check(graph([flt], {})), [])
        bad = graph([merge("a", {"x": {"$ref": "item.u"}})], {})
        d_ = only(self, check(bad))
        self.assertEqual(d_.code, "unknown_ref")
        flt2 = copy.deepcopy(flt)
        flt2["args"]["items"] = {"$ref": "item.u"}
        self.assertEqual(codes(check(graph([flt2], {}))), ["unknown_ref"])

    def test_missing_and_unknown_args(self):
        d = graph([{"id": "a", "op": "data.filter@1", "args": {"items": [], "extra": 1}}], {})
        self.assertEqual(sorted(codes(check(d))), ["missing_arg", "unknown_arg"])

    def test_invalid_extract_schema(self):
        d = copy.deepcopy(TRIAGE)
        node = next(n for n in d["nodes"] if n["id"] == "keywords")
        node["args"]["schema"] = {"type": "wat"}
        self.assertEqual(codes(check(d)), ["invalid_schema"])

    def test_cycle(self):
        d = graph([merge("a"), merge("b"), merge("c")], {"a": ["b"], "b": ["c"], "c": ["b"]})
        found = codes(check(d))
        self.assertIn("cycle", found)

    def test_no_terminal(self):
        d = graph([merge("a"), merge("b")], {"a": ["b"], "b": ["a"]})
        found = codes(check(d))
        self.assertIn("cycle", found)
        self.assertIn("no_terminal", found)

    def test_unreachable(self):
        d = graph([merge("a"), merge("b")], {})
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.path, d_.node), ("unreachable", "nodes[1]", "b"))

    def test_unknown_node_in_control(self):
        d = graph([merge("a")], {"a": ["ghost"]})
        self.assertEqual(codes(check(d)), ["unknown_node"])

    def test_reference_to_a_branch_node_needs_one_of(self):
        bad = triage_with(report_section={"$ref": "nodes.urgent_answer"})
        [d] = validate(bad, catalog=CATALOG)
        self.assertEqual((d.code, d.node), ("not_ready", "report"))

    def test_reference_to_a_parallel_node_is_not_ready(self):
        d = graph([merge("r"), merge("a", {"x": {"$ref": "nodes.b"}}), merge("b")], {"r": ["a", "b"]})
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.node), ("not_ready", "a"))

    def test_reference_through_a_barrier_is_ready(self):
        d = graph([merge("r"), merge("a"), merge("b"), merge("c", {"x": {"$ref": "nodes.a"}, "y": {"$ref": "nodes.b"}})],
                  {"r": ["a", "b"]}, after_all=[{"from": ["a", "b"], "to": "c"}])
        self.assertEqual(check(d), [])

    def test_self_reference_is_not_ready(self):
        d = graph([merge("a", {"x": {"$ref": "nodes.a"}})], {})
        self.assertEqual(codes(check(d)), ["not_ready"])

    def test_outputs_need_nodes_that_always_ran(self):
        d = copy.deepcopy(TRIAGE)
        d["outputs"]["bad"] = {"$ref": "nodes.urgent_answer"}
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.node), ("not_ready", None))

    def test_template_refs_are_checked_for_readiness_and_fields(self):
        d = copy.deepcopy(TRIAGE)
        report = next(n for n in d["nodes"] if n["id"] == "report")
        report["args"]["title"] = {"$template": "x {nodes.urgent_answer.subject}"}
        self.assertEqual(codes(check(d)), ["not_ready"])
        report["args"]["title"] = {"$template": "x {nodes.read.nope}"}
        self.assertEqual(codes(check(d)), ["unknown_ref"])
        report["args"]["title"] = {"$template": "x {nodes.classify}"}
        self.assertEqual(codes(check(d)), ["type_mismatch"])

    def test_one_of_not_exclusive(self):
        d = graph([merge("r"), merge("a"), merge("b"),
                   merge("c", {"x": {"one_of": [{"$ref": "nodes.a"}, {"$ref": "nodes.b"}]}})],
                  {"r": ["a", "b"]}, after_all=[{"from": ["a", "b"], "to": "c"}])
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.node), ("one_of_not_exclusive", "c"))

    def test_one_of_needs_node_refs(self):
        d = graph([merge("a", {"x": {"one_of": [{"$ref": "inputs.n"}]}})], {}, inputs={"n": {"type": "integer", "default": 1}})
        self.assertEqual(codes(check(d)), ["invalid_value"])

    def test_barrier_across_branches(self):
        d = copy.deepcopy(TRIAGE)
        d["control"]["after_all"].append({"from": ["urgent_answer", "normal_answer"], "to": "report"})
        d["control"]["next"]["review"] = []
        found = codes(check(d))
        self.assertIn("barrier_across_branches", found)

    def test_switch_without_otherwise(self):
        d = graph([merge("r"), switch("s", [{"when": {"left": 1, "op": "eq", "right": 1}, "go_to": "a"}]),
                   merge("a")], {"r": ["s"]})
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.node), ("switch_without_otherwise", "s"))

    def test_switch_otherwise_must_be_last(self):
        d = graph([switch("s", [{"otherwise": "a"}, {"when": {"left": 1, "op": "eq", "right": 1}, "go_to": "b"}]),
                   merge("a"), merge("b")], {})
        self.assertIn("invalid_route", codes(check(d)))

    def test_join_from_parallel_branches_is_refused(self):
        d = graph([merge("read"), merge("summary"), merge("keywords"), merge("report")],
                  {"read": ["summary", "keywords"], "summary": ["report"], "keywords": ["report"]})
        d_ = only(self, check(d))
        self.assertEqual((d_.code, d_.node), ("join_not_exclusive", "report"))
        self.assertIn("after_all", d_.hint)

    def test_join_from_switch_branches_is_fine(self):
        cond = {"left": 1, "op": "eq", "right": 1}
        d = graph([switch("s", [{"when": cond, "go_to": "a"}, {"otherwise": "b"}]), merge("a"), merge("b"), merge("j")],
                  {"a": ["j"], "b": ["j"]})
        self.assertEqual(check(d), [])

    def test_join_from_a_switch_branch_and_a_parallel_node_is_refused(self):
        cond = {"left": 1, "op": "eq", "right": 1}
        d = graph([merge("r"), switch("s", [{"when": cond, "go_to": "a"}, {"otherwise": "b"}]), merge("a"), merge("b"),
                   merge("p"), merge("j")],
                  {"r": ["s", "p"], "a": ["j"], "b": ["j"], "p": ["j"]})
        self.assertIn("join_not_exclusive", codes(check(d)))

    def test_extract_schema_fields_are_known(self):
        d = copy.deepcopy(TRIAGE)
        report = next(n for n in d["nodes"] if n["id"] == "report")
        report["args"]["sections"][1]["value"] = {"$ref": "nodes.keywords.keywords"}
        self.assertEqual(check(d), [])
        report["args"]["sections"][1]["value"] = {"$ref": "nodes.keywords.missing"}
        self.assertEqual(codes(check(d)), ["unknown_ref"])

    def test_capability_checked_only_when_given(self):
        self.assertEqual(validate(TRIAGE, catalog=CATALOG, capabilities=None), [])
        [d] = validate(TRIAGE, catalog=CATALOG, capabilities=frozenset({"model"}))
        self.assertEqual((d.code, d.node), ("capability_unavailable", "deliver"))
        self.assertEqual(validate(TRIAGE, catalog=CATALOG, capabilities=frozenset({"model", "file_output"})), [])

    def test_finish_must_name_terminals(self):
        d = copy.deepcopy(TRIAGE)
        d["finish"]["ghost"] = {"status": "completed"}
        d["finish"]["read"] = {"status": "completed"}
        d["finish"]["deliver"]["status"] = "weird"
        self.assertEqual(sorted(codes(check(d))), ["invalid_finish", "not_terminal", "unknown_node"])

    def test_paths_take_one_branch_per_switch(self):
        ps = paths(parse_definition(TRIAGE))
        self.assertEqual(len(ps), 3)
        for p in ps:
            self.assertEqual(p[0], "read")
            self.assertEqual(p[-1], "deliver")
            self.assertEqual(sum(n in p for n in ("review", "urgent_answer", "normal_answer")), 1)
            self.assertLess(p.index("classify"), p.index("route"))
        self.assertEqual({p[p.index("route") + 1] for p in ps}, {"review", "urgent_answer", "normal_answer"})

    def test_paths_of_a_plain_chain(self):
        d = graph([merge("a"), merge("b")], {"a": ["b"]})
        self.assertEqual(paths(parse_definition(d)), [("a", "b")])

    def test_too_complex(self):
        cond = {"left": 1, "op": "eq", "right": 1}
        nodes, nxt = [], {}
        # 14 switches in a row, each with two branches that rejoin: 2**14 paths
        for i in range(14):
            nodes += [switch(f"s{i}", [{"when": cond, "go_to": f"x{i}"}, {"otherwise": f"y{i}"}]),
                      merge(f"x{i}"), merge(f"y{i}")]
            nxt[f"x{i}"] = [f"s{i + 1}"] if i < 13 else []
            nxt[f"y{i}"] = [f"s{i + 1}"] if i < 13 else []
        # the joins at s{i+1} come from different branches of s{i}: exclusive, so only too_complex remains
        d = graph(nodes, nxt)
        d_ = only(self, check(d))
        self.assertEqual(d_.code, "too_complex")

    def test_twelve_chained_switches_validate_quickly(self):
        cond = {"left": 1, "op": "eq", "right": 1}
        nodes, nxt = [merge("r")], {"r": ["s0"]}
        for i in range(12):
            nodes += [switch(f"s{i}", [{"when": cond, "go_to": f"x{i}"}, {"otherwise": f"y{i}"}]),
                      merge(f"x{i}"), merge(f"y{i}"), merge(f"j{i}", {"a": {"$ref": f"nodes.r"}})]
            nxt[f"x{i}"] = [f"j{i}"]
            nxt[f"y{i}"] = [f"j{i}"]
            if i < 11:
                nxt[f"j{i}"] = [f"s{i + 1}"]
        self.assertEqual(len(nodes), 49)
        started = time.monotonic()
        diags = check(graph(nodes, nxt))
        elapsed = time.monotonic() - started
        self.assertEqual(diags, [])
        self.assertLess(elapsed, 1.0)

    def test_a_valid_pipeline_over_the_cheap_bound_is_counted_exactly(self):
        """The cheap bound counts a barrier's target twice (16,386 > 10,000); the real count is 8,194."""
        cond = {"left": 1, "op": "eq", "right": 1}
        nodes = [switch("top", [{"when": cond, "go_to": "a"}, {"otherwise": "b"}]),
                 merge("a"), merge("p"), merge("q"), merge("b"),
                 switch("j", [{"when": cond, "go_to": "k1"}, {"otherwise": "k2"}]), merge("k1"), merge("k2")]
        nxt = {"a": ["p", "q"], "b": ["s0"]}
        for i in range(13):
            nodes += [switch(f"s{i}", [{"when": cond, "go_to": f"x{i}"}, {"otherwise": f"y{i}"}]),
                      merge(f"x{i}"), merge(f"y{i}")]
            if i < 12:
                nxt[f"x{i}"] = [f"s{i + 1}"]
                nxt[f"y{i}"] = [f"s{i + 1}"]
        d = graph(nodes, nxt, after_all=[{"from": ["p", "q"], "to": "j"}])
        g = _Graph(parse_definition(d))
        self.assertGreater(_count_bound(g), 10_000)
        self.assertEqual(len(nodes), 8 + 39)
        started = time.monotonic()
        diags = check(d)
        elapsed = time.monotonic() - started
        self.assertEqual(diags, [])
        self.assertLess(elapsed, 2.0)  # the exact fallback enumerates up to 10,001 scenarios

    def test_too_complex_is_refused_quickly(self):
        cond = {"left": 1, "op": "eq", "right": 1}
        nodes, nxt = [], {}
        for i in range(14):
            nodes += [switch(f"s{i}", [{"when": cond, "go_to": f"x{i}"}, {"otherwise": f"y{i}"}]),
                      merge(f"x{i}"), merge(f"y{i}")]
            if i < 13:
                nxt[f"x{i}"] = [f"s{i + 1}"]
                nxt[f"y{i}"] = [f"s{i + 1}"]
        started = time.monotonic()
        diags = check(graph(nodes, nxt))
        elapsed = time.monotonic() - started
        self.assertEqual(codes(diags), ["too_complex"])
        self.assertLess(elapsed, 0.5)


class CatalogExampleTests(unittest.TestCase):
    """Every example in the catalog's view is a usable node: it validates inside a minimal definition."""

    def definition(self, op_id, example):
        extract_schema = {"type": "object", "properties": {"items": {"type": "array", "items": {
            "type": "object"}}}, "required": ["items"]}
        nodes = [
            {"id": "read", "op": "file.read_text@1", "args": {"file": {"$ref": "inputs.file"}}},
            {"id": "sum", "op": "llm.summarize@1", "args": {"text": {"$ref": "nodes.read.text"}}},
            {"id": "extract", "op": "llm.extract@1", "args": {
                "text": {"$ref": "nodes.read.text"}, "instructions": "Find items.", "schema": extract_schema}},
            {"id": "demo", "op": op_id, "args": example},
        ]
        return {"schema_version": 1, "inputs": {"file": {"type": "file", "required": True}}, "nodes": nodes,
                "control": {"start": "read", "next": {"read": ["sum"], "sum": ["extract"], "extract": ["demo"]},
                            "after_all": []}}

    def test_every_example_validates(self):
        from deep_agents_demo.features.pipelines.ops import catalog_view
        shown = [entry for entry in catalog_view() if "example" in entry]
        self.assertTrue(shown)
        for entry in shown:
            with self.subTest(op=entry["id"]):
                problems = validate(self.definition(entry["id"], entry["example"]),
                                    capabilities=frozenset({"model", "file_output", "decider"}))
                self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
