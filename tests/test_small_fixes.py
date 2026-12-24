"""An empty new answer, a failed approval answer, and what the evals count, match and rescore."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from deep_agents_demo.config import Settings
from deep_agents_demo.core.turns import run_turn
from deep_agents_demo.models.events import FinalAnswerEvent, RunError
from deep_agents_demo.providers.chat import _client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import memory_recall  # noqa: E402
import orchestration  # noqa: E402
import pipeline_decisions  # noqa: E402
from orchestration_scoring import UsageCounter  # noqa: E402
from orchestration_tasks import TASKS  # noqa: E402
from support.agents import ToolRecordingModel as Model
from support.models import call

CONFIG = {"configurable": {"thread_id": "t"}}


class Sink(list):
    emit = list.append


def answers(model, *prompts):
    agent = create_agent(model=model, tools=[], checkpointer=InMemorySaver())
    sink = Sink()
    for prompt in prompts:
        run_turn(agent, prompt, CONFIG, sink, quiet=True)
    return [e.text for e in sink if isinstance(e, FinalAnswerEvent)]


class FinalAnswerTests(unittest.TestCase):
    def test_an_empty_answer_never_shows_the_previous_turns(self):
        model = Model(responses=[AIMessage("FIRST answer"), AIMessage("")])
        self.assertEqual(answers(model, "q1", "q2"), ["FIRST answer", ""])

    def test_each_turn_shows_its_own_answer(self):
        model = Model(responses=[AIMessage("one"), AIMessage("two")])
        self.assertEqual(answers(model, "q1", "q2"), ["one", "two"])


def ping() -> str:
    """Ping."""
    return "pong"


class ApprovalErrorTests(unittest.TestCase):
    def test_a_failure_while_answering_a_pause_emits_run_error(self):
        agent = create_agent(model=Model(responses=[call("ping", {}, "c1"), AIMessage("done")]), tools=[ping],
                             middleware=[HumanInTheLoopMiddleware({"ping": True})],
                             checkpointer=InMemorySaver())
        sink = Sink()

        def broken(request):
            raise RuntimeError("preview broke")

        with self.assertRaisesRegex(RuntimeError, "preview broke"):
            run_turn(agent, "go", CONFIG, sink, broken)
        self.assertEqual([e.message for e in sink if isinstance(e, RunError)], ["preview broke"])


class EvalTokenTests(unittest.TestCase):
    def test_chat_tokens_are_counted_once(self):
        content = '{"category": "billing", "urgency": "high", "confidence": 0.9, "reason": "r"}'

        def reply(request):
            return httpx.Response(200, json={
                "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})

        chat = _client(Settings.from_env({}), "gpt-4o-mini", "k", "https://x.example/v1",
                       http_client=httpx.Client(transport=httpx.MockTransport(reply)))
        row = pipeline_decisions.run_one("llm.classify@1", pipeline_decisions.CASES[0], chat, None)
        self.assertIsNone(row["error"])
        self.assertEqual((row["input_tokens"], row["output_tokens"], row["decider_calls"]), (100, 20, 0))


class GradeTests(unittest.TestCase):
    def test_keywords_match_whole_words(self):
        for name, answer, keywords in (("implicit-car", "Blue cars stand out once rendered.", ["red"]),
                                       ("implicit-units", "About 6 metres; adjust often.", ["feet", "ft"]),
                                       ("explicit-tooling", "Use uvicorn.", ["uv"]),
                                       ("irrelevant", "151", ["51"]), ("irrelevant", "510", ["51"])):
            with self.subTest(answer=answer):
                self.assertFalse(memory_recall.grade(name, answer, keywords))

    def test_right_answers_still_pass(self):
        for name, answer, keywords in (("implicit-units", "Make it 20ft tall.", ["feet", "ft"]),
                                       ("implicit-units", "About 20 feet.", ["feet", "ft"]),
                                       ("implicit-tree", "Use pines.", ["pine"]),
                                       ("implicit-car", "**Red**.", ["red"]),
                                       ("explicit-tooling", "You use `uv`'s tooling.", ["uv"]),
                                       ("implicit-budget", "Over your 60,000-triangle budget.", ["60,000"]),
                                       ("implicit-budget", "Above 60k.", ["60k"]),
                                       ("irrelevant", "17 x 3 = 51.", ["51"])):
            with self.subTest(answer=answer):
                self.assertTrue(memory_recall.grade(name, answer, keywords))
        self.assertFalse(memory_recall.grade("explicit-tooling", "uv or pip", ["uv"]))


class RescoreTests(unittest.TestCase):
    task = next(t for t in TASKS if t.name == "decision-playground")
    LONG = "The safety zone decides.\n" + "x " * 1100 + "\nFINAL ANSWER: Ridge"

    def row(self):
        with patch.dict(orchestration.MODES, {"single": lambda *a: (self.LONG, {})}):
            return orchestration.run_task("single", None, UsageCounter(), None, self.task, None, Path("."), 1)

    def test_a_long_answer_is_saved_whole_and_rescores_to_the_same_score(self):
        row = self.row()
        again = orchestration.rescore({"rows": [row]})
        self.assertEqual(row["answer"], self.LONG)
        self.assertEqual((row["score"], again["rows"][0]["score"]), (1.0, 1.0))
        self.assertNotIn("cut", again["rescored"])

    def test_a_cut_answer_keeps_its_stored_score_and_is_counted(self):
        old = {"run": 1, "mode": "single", "task": self.task.name, "family": self.task.family, "score": 1.0,
               "details": {"kept": True}, "info": {}, "calls": 1, "input_tokens": 1, "output_tokens": 1,
               "seconds": 1.0, "answer": self.LONG[:2000], "error": None}
        new = orchestration.rescore({"rows": [old]})
        self.assertEqual((new["rows"][0]["score"], new["rows"][0]["details"]), (1.0, {"kept": True}))
        self.assertEqual(new["rescored"]["cut"], 1)

    def test_a_whole_answer_of_exactly_that_length_is_rescored(self):
        row = dict(self.row(), answer="y" * 2000, score=1.0)
        self.assertLess(orchestration.rescore({"rows": [row]})["rows"][0]["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
