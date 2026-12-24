"""A stop reaches the embedding, decision and pipeline retries; a pause lets them finish.

Real clients (OpenAI, httpx, the chat model) on a mock transport; the waits are short or cut."""
import threading
import time
import unittest
from unittest.mock import patch

import httpx
import openai
from fake_decision_model import noul
from openai import OpenAI
from support.decisions import decider_settings, good, questions
from support.pipelines import CHECK, DeciderHarness as Harness, pipeline

from deep_agents_demo.config import Settings
from deep_agents_demo.providers.chat import BEFORE_ATTEMPT, _client
from deep_agents_demo.providers.decisions import HttpDecisionModel
from deep_agents_demo.providers.embeddings import CompatibleEmbeddings
from deep_agents_demo.startup.resources import embeddings

URL = "https://integrate.api.nvidia.com/v1"


class Stopped(KeyboardInterrupt):
    pass


class Server:
    """Counts requests; answers them from ``outcomes`` (the last one repeats). ``on_request``
    runs while the first one is in flight."""

    def __init__(self, *outcomes, on_request=None):
        self.outcomes, self.count, self.on_request = list(outcomes), 0, on_request

    def __call__(self, request):
        self.count += 1
        if self.count == 1 and self.on_request is not None:
            self.on_request()
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        return outcome(request) if callable(outcome) else outcome

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))


def limited(seconds):
    return httpx.Response(429, headers={"retry-after": str(seconds)}, json={"error": {"message": "slow down"}})


def vectors(_request=None):
    return httpx.Response(200, json={"object": "list", "model": "m",
                                     "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}]})


def embedder(server, **kwargs):
    client = OpenAI(api_key="k", base_url=URL, max_retries=0, http_client=server.client())
    return CompatibleEmbeddings("m", "k", URL, client=client, **kwargs)


class StopCase(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()

        def check():
            if self.stop.is_set():
                raise Stopped()

        token = BEFORE_ATTEMPT.set(check)
        self.addCleanup(BEFORE_ATTEMPT.reset, token)

    def stop_after(self, seconds):
        timer = threading.Timer(seconds, self.stop.set)
        timer.start()
        self.addCleanup(timer.cancel)

    def assert_stops_quickly(self, server, call, within=1.5):
        started = time.monotonic()
        with self.assertRaises(Stopped) as caught:
            call()
        self.assertLess(time.monotonic() - started, within)
        self.assertEqual(server.count, 1)
        self.assertIsNone(caught.exception.__context__, "the failed request holds the key")


class EmbeddingStopTests(StopCase):
    def test_no_attempt_starts_after_a_stop(self):
        server = Server(limited(0), vectors, on_request=self.stop.set)
        self.assert_stops_quickly(server, lambda: embedder(server).embed_query("q"))

    def test_a_long_wait_ends_soon_after_the_stop(self):
        server = Server(limited(3), vectors)
        self.stop_after(0.3)
        self.assert_stops_quickly(server, lambda: embedder(server).embed_query("q"))

    def test_without_a_stop_the_retry_succeeds_after_the_whole_wait(self):
        server = Server(limited(0.4), vectors)
        started = time.monotonic()
        with patch("deep_agents_demo.providers.retry.random.uniform", return_value=0):
            self.assertEqual(embedder(server).embed_query("q"), [1.0])
        self.assertGreaterEqual(time.monotonic() - started, 0.39)
        self.assertEqual(server.count, 2)


class DecisionStopTests(StopCase):
    def decider(self, server):
        return HttpDecisionModel(decider_settings(), client=server.client())

    def ask(self, server):
        return self.decider(server).invoke({"state": "s", "questions": questions()})

    def test_a_long_wait_ends_soon_after_the_stop(self):
        server = Server(limited(3), good())
        self.stop_after(0.3)
        self.assert_stops_quickly(server, lambda: self.ask(server))


class EmbeddingSettingsTests(unittest.TestCase):
    """Outside a reply (indexing): no stop check, one sleep per retry, capped at 120 s."""

    def sleeps(self, retry_after):
        sleeps = []
        with patch("deep_agents_demo.providers.retry.random.uniform", return_value=0.5):
            embedder(Server(limited(retry_after), vectors), sleep=sleeps.append).embed_query("q")
        return sleeps

    def test_no_wait_is_longer_than_two_minutes(self):
        self.assertEqual(self.sleeps(3600), [120])
        self.assertEqual(self.sleeps(30), [30.5])

    def test_the_client_uses_the_request_timeout(self):
        for env, seconds in (({}, 120), ({"API_TIMEOUT_SECONDS": "20"}, 20)):
            settings = Settings.from_env({"OPENAI_API_KEY": "k", **env})
            self.assertEqual(embeddings(settings).client.timeout, seconds)


class PipelineStopTests(Harness):
    def decide_runner(self, server):
        return self.runner(HttpDecisionModel(decider_settings(), client=server.client()))

    def node(self, run_id):
        return {n.node: n.status for n in self.store.nodes(run_id)}

    def resume(self, runner, run_id):
        deadline = time.monotonic() + 0.5  # "at once": the abandoned worker needs no longer than this
        while True:
            result = runner.run({"action": "resume", "run_id": run_id})
            if result.status != "refused" or time.monotonic() > deadline:
                return result
            time.sleep(0.02)

    def assert_stopped_then_resumes(self, runner, server, result, quiet=1.3):
        self.assertEqual(result.status, "stopped", result.error)
        self.assertNotIn("failed", self.node(result.run_id).values())
        time.sleep(quiet)  # a retry would have shown by now
        self.assertEqual(server.count, 1)
        again = self.resume(runner, result.run_id)
        self.assertEqual(again.status, "completed", again.error)

    def test_a_stop_during_the_first_request_starts_no_retry(self):
        server = Server(limited(0), good_answer(), on_request=lambda: runner.stop())
        runner = self.decide_runner(server)
        result = runner.run(self.start(pipeline(CHECK)))
        self.assert_stopped_then_resumes(runner, server, result)

    def test_a_stop_cuts_a_long_wait_and_resume_works_at_once(self):
        server = Server(limited(3), good_answer())
        runner = self.decide_runner(server)
        timer = threading.Timer(0.5, runner.stop)
        timer.start()
        self.addCleanup(timer.cancel)
        result = runner.run(self.start(pipeline(CHECK)))
        self.assert_stopped_then_resumes(runner, server, result, quiet=0)

    def test_a_pause_lets_the_node_retry_and_finish(self):
        server = Server(limited(0), good_answer(), on_request=lambda: runner.request_pause())
        runner = self.decide_runner(server)
        result = runner.run(self.start(pipeline(CHECK)))
        self.assertEqual(server.count, 2)
        self.assertEqual(self.node(result.run_id), {"c": "ok"}, result.error)

    def test_a_chat_model_step_is_stopped_not_failed_or_asked_again(self):
        answer = httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": '{"text": "short"}'}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        server = Server(limited(0.05), answer, on_request=lambda: runner.stop())
        model = _client(Settings.from_env({}), "gpt-4o-mini", "k", "https://x.example/v1",
                        http_client=server.client())
        runner = self.runner(None)
        context = runner.context

        def with_model(run_id, node_id):
            ctx = context(run_id, node_id)
            ctx.model = model
            return ctx

        runner.context = with_model
        step = {"op": "llm.summarize@1", "args": {"text": {"$ref": "inputs.text"}}}
        result = runner.run(self.start(pipeline(step)))
        self.assert_stopped_then_resumes(runner, server, result)


def good_answer():
    return httpx.Response(200, json={"model": "m", "answers": {"q": noul(0.9)},
                                     "usage": {"input_tokens": 1, "output_tokens": 1}})


if __name__ == "__main__":
    unittest.main()
