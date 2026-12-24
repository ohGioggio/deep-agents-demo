"""Several `finish` nodes running: the most serious status wins, and every end's outputs are kept."""
import unittest

import test_pipeline_engine as engine
from test_pipeline_engine import StubModel, start


def end(node_id):
    return {"id": node_id, "op": "data.merge@1", "args": {"values": {}}}


def definition(order, finish):
    return {"schema_version": 1, "nodes": [end("s"), *(end(n) for n in order)],
            "control": {"start": "s", "next": {"s": list(order)}}, "finish": finish}


class ParallelEndTests(unittest.TestCase):
    setUp, runner = engine.EngineTests.setUp, engine.EngineTests.runner

    def run_it(self, order, finish):
        result = self.runner(StubModel()).run(start(definition(order, finish), {}))
        return result.status, result.outputs

    def test_needs_input_outranks_completed_whatever_the_order(self):
        finish = {"a": {"outputs": {"x": 1, "both": "a"}},
                  "b": {"status": "needs_input", "outputs": {"y": 2, "both": "b"}}}
        for order in (("a", "b"), ("b", "a")):
            self.assertEqual(self.run_it(order, finish), ("needs_input", {"x": 1, "y": 2, "both": "b"}), order)

    def test_completed_ends_keep_all_outputs_and_the_first_wins_a_clash(self):
        finish = {"a": {"outputs": {"x": 1, "both": "a"}}, "b": {"status": "completed", "outputs": {"both": "b"}}}
        self.assertEqual(self.run_it(("a", "b"), finish), ("completed", {"x": 1, "both": "a"}))

    def test_one_end_is_as_before(self):
        self.assertEqual(self.run_it(("a", "b"), {"b": {"status": "needs_input", "outputs": {"y": 2}}}),
                         ("needs_input", {"y": 2}))


if __name__ == "__main__":
    unittest.main()
