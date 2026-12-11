"""evals/pipeline_decisions.py: scoring, calibration and the table, with a fake chat model and a fake decider."""
import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))

import pipeline_decisions as ev  # noqa: E402
from fake_decision_model import FakeDecisionModel, choice, reply  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from deep_agents_demo.providers.decisions import DecisionError  # noqa: E402


class FakeChat:
    """Answers the classify op from a script, in order; the last answer repeats."""

    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def with_structured_output(self, schema):
        def respond(messages):
            self.calls += 1
            return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return RunnableLambda(respond)


def llm_answer(category, urgency, confidence):
    return {"category": category, "urgency": urgency, "confidence": confidence, "reason": "r"}


def decide_answer(category, urgency, cat_conf, urg_conf):
    cats = ev.LABELS["category"]
    urgs = ev.LABELS["urgency"]
    return reply({"category": choice(category, {c: (0.9 if c == category else 0.1 / 3) for c in cats}, cat_conf),
                  "urgency": choice(urgency, {u: (0.8 if u == urgency else 0.1) for u in urgs}, urg_conf)})


# llm.classify gets message 5's category wrong (confidently); decide.classify gets message 2's urgency wrong.
LLM = [llm_answer(c.category, c.urgency, 0.95) for c in ev.CASES]
LLM[4] = llm_answer("technical", "low", 0.9)
DECIDE = [decide_answer(c.category, c.urgency, 0.9, 0.8) for c in ev.CASES]
DECIDE[1] = decide_answer("sales", "high", 0.9, 0.6)


def run(repeat=1, chat=None, decider=None):
    chat = chat or FakeChat(LLM * repeat)
    decider = decider or FakeDecisionModel(responses=DECIDE * repeat)
    return ev.run_eval(chat, decider, repeat), chat, decider


class CasesTests(unittest.TestCase):
    def test_five_messages_with_the_readme_labels(self):
        self.assertEqual([(c.file, c.category, c.urgency) for c in ev.CASES], [
            ("01-double-charge.txt", "billing", "high"), ("02-api-plan.txt", "sales", "low"),
            ("03-login-error.txt", "technical", "high"), ("04-export-question.txt", "technical", "low"),
            ("05-unclear.txt", "other", "low")])

    def test_the_texts_are_the_example_messages(self):
        for case in ev.CASES:
            self.assertTrue(case.text().strip(), case.file)


class ScoringTests(unittest.TestCase):
    def test_accuracy_per_method_and_field(self):
        rows, _, _ = run()
        summary = ev.summarize(rows)
        self.assertEqual(summary["llm.classify@1"]["category"], (4, 5))
        self.assertEqual(summary["llm.classify@1"]["urgency"], (5, 5))
        self.assertEqual(summary["decide.classify@1"]["category"], (5, 5))
        self.assertEqual(summary["decide.classify@1"]["urgency"], (4, 5))

    def test_every_case_runs_both_methods_once_per_repeat(self):
        rows, chat, decider = run(repeat=2)
        self.assertEqual(len(rows), 2 * 5 * 2)
        self.assertEqual((chat.calls, len(decider.calls)), (10, 10))

    def test_one_decider_call_per_message_carries_both_fields(self):
        _, _, decider = run()
        self.assertEqual(set(decider.calls[0][1]), {"category", "urgency"})

    def test_tokens_come_from_the_decider_usage(self):
        rows, _, _ = run()
        decide = [r for r in rows if r["method"] == "decide.classify@1"]
        self.assertTrue(all((r["input_tokens"], r["output_tokens"], r["decider_calls"]) == (11, 3, 1) for r in decide))
        self.assertTrue(all(r["decider_calls"] == 0 for r in rows if r["method"] == "llm.classify@1"))

    def test_a_failed_call_counts_wrong_and_is_not_calibrated(self):
        rows, _, _ = run(decider=FakeDecisionModel(responses=[DecisionError("down")]))
        decide = [r for r in rows if r["method"] == "decide.classify@1"]
        self.assertTrue(all(r["error"] and not r["category_ok"] and not r["urgency_ok"] for r in decide))
        self.assertEqual(ev.summarize(rows)["decide.classify@1"]["category"], (0, 5))
        self.assertEqual(ev.calibration(rows, "decide.classify@1"), {})

    def test_buckets(self):
        self.assertEqual([ev.bucket(x) for x in (0.0, 0.49, 0.5, 0.69, 0.7, 0.89, 0.9, 1.0)],
                         ["0.0-0.5", "0.0-0.5", "0.5-0.7", "0.5-0.7", "0.7-0.9", "0.7-0.9", "0.9-1.0", "0.9-1.0"])

    def test_calibration_counts_each_field_prediction_in_its_bucket(self):
        rows, _, _ = run()
        llm = ev.calibration(rows, "llm.classify@1")
        # 10 predictions: nine at 0.95 (all right) and message 5's two at 0.9 (category wrong, urgency right)
        self.assertEqual(llm["0.9-1.0"], (9, 10))
        decide = ev.calibration(rows, "decide.classify@1")
        # category at 0.9: five right of five; urgency at 0.8: four right of five, plus 0.6 for the wrong one
        self.assertEqual(decide["0.9-1.0"], (5, 5))
        self.assertEqual(decide["0.7-0.9"], (4, 4))
        self.assertEqual(decide["0.5-0.7"], (0, 1))


class TableTests(unittest.TestCase):
    def test_the_markdown_has_accuracy_latency_tokens_and_calibration(self):
        rows, _, _ = run()
        text = ev.render(rows, 1, chat="chat-x", decider="decider-y")
        self.assertIn("| Method | Category | Urgency | Both | Seconds (mean) | Input tokens | Output tokens |", text)
        self.assertIn("| llm.classify@1 | 4/5 (80%) | 5/5 (100%) | 4/5 (80%) |", text)
        self.assertIn("| decide.classify@1 | 5/5 (100%) | 4/5 (80%) | 4/5 (80%) |", text)
        self.assertIn("| Confidence | llm.classify@1 | decide.classify@1 |", text)
        self.assertIn("| 0.9-1.0 | 9/10 (90%) | 5/5 (100%) |", text)
        self.assertIn("chat-x", text)
        self.assertIn("decider-y", text)
        self.assertIn("5 messages x 1 run", text)

    def test_an_empty_bucket_shows_a_dash(self):
        rows, _, _ = run()
        self.assertIn("| 0.0-0.5 | - | - |", ev.render(rows, 1, chat="c", decider="d"))


class MainTests(unittest.TestCase):
    def test_main_with_injected_models_prints_the_table(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = ev.main(["--repeat", "2"], chat=FakeChat(LLM * 2), decider=FakeDecisionModel(responses=DECIDE * 2))
        self.assertEqual(code, 0)
        self.assertIn("5 messages x 2 runs", out.getvalue())
        self.assertIn("| decide.classify@1 | 10/10 (100%) |", out.getvalue())

    def test_repeat_must_be_positive(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            ev.main(["--repeat", "0"], chat=FakeChat(LLM), decider=FakeDecisionModel(responses=DECIDE))


if __name__ == "__main__":
    unittest.main()
