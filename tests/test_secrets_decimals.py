"""A card number is found wherever it sits, also right after a decimal point. A long fraction that
passes the card check is refused too (the safe way to fail); the decide steps round their numbers,
so their reports are never caught."""
import json
import unittest

from fake_decision_model import FakeDecisionModel, choice, noul, reply

from deep_agents_demo.core.secrets import find_secrets, redact
from deep_agents_demo.features.files.validate import validate
from deep_agents_demo.features.pipelines.ops import CATALOG, OpContext

CARD = "payment card number"
RAW = 0.9985325527807433  # a probability as the provider sends it: its 16 decimals pass the card check


class CardTests(unittest.TestCase):
    def test_every_card_form_is_found_and_redacted(self):
        for text in ("4111 1111 1111 1111", "4111-1111-1111-1111", "card 4111111111111111.",
                     "(4111111111111111)", "4111111111111111", "total 3. 4111111111111111",
                     "v1.4111 1111 1111 1111", "x=3.4111-1111-1111-1111", "Total.4111111111111111",
                     "1:4111111111111111", "0.4111111111111111", "12.4111111111111111",
                     "v1.4111111111111111", "10.0.0.1.4111111111111111", "path/3.4111111111111111"):
            self.assertIn(CARD, find_secrets(text), text)
            self.assertNotIn("1111", redact(text), text)

    def test_a_long_fraction_that_passes_the_check_is_refused(self):
        for text in (repr(RAW), f"x {RAW},", json.dumps({"billing": RAW}, indent=2)):
            self.assertIn(CARD, find_secrets(text), text)

    def test_short_and_rounded_decimals_are_not_cards(self):
        for text in ("0.9985", "probability 0.9985, confidence 0.8123", "3.141592653589", "0.123456789012",
                     "0.9985325527807435"):  # 16 decimals that fail the card check
            self.assertEqual(find_secrets(text), [], text)
            self.assertEqual(redact(text), text)


class DecideReportTests(unittest.TestCase):
    """What the file-delivery check does with a report of decision outputs."""

    def outputs(self):
        answers = {"category": choice("billing", {"billing": RAW, "other": 1 - RAW}, confidence=RAW)}
        decider = FakeDecisionModel(responses=[reply(answers), reply({"q": noul(RAW)})])
        ctx = OpContext(run_id="r", node_id="n", model=None, folder=None, deliver=None, attachments=None,
                        chat="c", decider=decider, decision_source="pipeline:p/n", user="alice")
        labels = {"category": ["billing", "other"]}
        return {"classify": CATALOG["decide.classify@1"].run(ctx, {"text": "t", "labels": labels}),
                "check": CATALOG["decide.check@1"].run(ctx, {"text": "t", "question": "Is it urgent?"})}

    @staticmethod
    def report(values) -> bytes:
        return ("# Report\n\n```json\n" + json.dumps(values, indent=2) + "\n```\n").encode("utf-8")

    def test_a_report_of_the_real_rounded_outputs_is_delivered(self):
        outputs = self.outputs()
        self.assertEqual(outputs["check"], {"probability": round(RAW, 4)})
        self.assertIsNone(validate("report.md", self.report(outputs)))

    def test_the_same_report_from_unrounded_answers_is_refused(self):
        raw = {"classify": {"category": {"label": "billing", "confidence": RAW}}, "check": {"probability": RAW}}
        self.assertIn("payment card number", validate("report.md", self.report(raw)) or "")


if __name__ == "__main__":
    unittest.main()
