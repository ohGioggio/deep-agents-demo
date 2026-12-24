"""The first request tells the model its length limits, in the task text or the schema."""
import json
import unittest

from test_pipeline_llm import ScriptedModel, run, text_of


def first_request(op, args, reply):
    model = ScriptedModel([reply])
    out = run(op, args, model)
    schema, messages = model.calls[0]
    return out, text_of(messages), json.dumps(schema.model_json_schema())


class StatedLimitTests(unittest.TestCase):
    def test_write_states_max_chars(self):
        _, prompt, schema = first_request("llm.write@1", {"instructions": "i", "context": {}, "max_chars": 217},
                                          {"text": "ok"})
        self.assertIn("at most 217 characters", prompt)
        self.assertIn("at most 217 characters", schema)

    def test_schemas_state_max_length_and_max_items_at_any_depth(self):
        schema = {"type": "object", "properties": {
            "code": {"type": "string", "max_length": 37, "description": "the code"},
            "tags": {"type": "array", "max_items": 13, "items": {"type": "string", "max_length": 41}},
            "box": {"type": "object", "properties": {"n": {"type": "string", "max_length": 53}}}}}
        for op, args in (("llm.extract@1", {"text": "t", "instructions": "i"}),
                         ("llm.write@1", {"instructions": "i", "context": {}})):
            _, prompt, sent = first_request(op, {**args, "schema": schema}, {"code": "ok"})
            for limit in ("at most 37 characters", "at most 13 items", "at most 41 characters",
                          "at most 53 characters"):
                self.assertIn(limit, prompt, (op, limit))
                self.assertIn(limit, sent, (op, limit))
            self.assertIn("the code", sent)

    def test_the_limit_is_told_not_enforced_by_the_parser(self):
        model = ScriptedModel([{"text": "x" * 30}, {"text": "ok"}])
        self.assertEqual(run("llm.write@1", {"instructions": "i", "context": {}, "max_chars": 20}, model),
                         {"text": "ok"})
        self.assertIn("has 30 characters, at most 20 allowed", text_of(model.calls[1][1]))

    def test_no_limit_says_nothing(self):
        _, prompt, schema = first_request("llm.write@1", {"instructions": "i", "context": {}}, {"text": "ok"})
        self.assertNotIn("at most", prompt + schema)


if __name__ == "__main__":
    unittest.main()
