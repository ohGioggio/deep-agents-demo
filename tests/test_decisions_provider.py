"""The HTTP decision model (providers/decisions.py), its settings and --check-decider.

No network: every request goes to an httpx.MockTransport, and sleeping is injected."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from langchain_core.decisions import (
    BaseDecisionModel,
    Choice,
    ChoiceAnswer,
    ClassifierResponse,
    Noul,
    NoulAnswer,
    NoulCriteria,
    Score,
    ScoreAnswer,
)

from deep_agents_demo.config import DECIDER_PROVIDERS, ChatSettings, DeciderSettings, MemorySettings, Paths, Settings
from deep_agents_demo.providers.chat import BEFORE_ATTEMPT
from deep_agents_demo.providers.decisions import DECIDERS, DecisionError, HttpDecisionModel
from deep_agents_demo.startup import resources as resources_module
from deep_agents_demo.startup.resources import Resources
from deep_agents_demo.startup.workspace import prepare_workspace
from deep_agents_demo.ui.cli import commands
from deep_agents_demo.ui.cli import main as cli

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "decisions" / "nvidia_2026-12-11.json")
                     .read_text(encoding="utf-8"))
URL = "https://integrate.api.nvidia.com/v1/decisions"
KEY = "nvapi-SECRET-key-1234567890"
BASE_ENV = {"OPENAI_API_KEY": KEY, "AGENT_MODEL": "m",
            "OPENAI_BASE_URL": "https://integrate.api.nvidia.com/v1", "DECIDER_ENABLED": "true"}


def questions():
    return {name: {"noul": Noul, "choice": Choice, "score": Score}[spec["type"]].model_validate(spec)
            for name, spec in FIXTURE["request"]["questions"].items()}


def decider_settings(**changes):
    values = dict(enabled=True, api_key=KEY)
    values.update(changes)
    return DeciderSettings(**values)


class Limiter:
    def __init__(self):
        self.acquired = 0

    def acquire(self, blocking=True):
        self.acquired += 1


class Wire:
    """A mock endpoint: answers with the scripted outcomes in order and records the requests."""

    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def __call__(self, request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self), trust_env=False)

    @property
    def bodies(self):
        return [json.loads(request.content) for request in self.requests]


def good(body=None, headers=None):
    return httpx.Response(200, json=body or FIXTURE["response"],
                          headers=headers or FIXTURE["response_headers"])


class DeciderCase(unittest.TestCase):
    def make(self, *outcomes, settings=None, **kwargs):
        self.wire = Wire(*(outcomes or (good(),)))
        self.sleeps, self.notes = [], []
        options = dict(client=self.wire.client(), sleep=self.sleeps.append, notify=self.notes.append)
        options.update(kwargs)
        return HttpDecisionModel(settings or decider_settings(), **options)

    def ask(self, decider, state=None, qs=None, config=None):
        return decider.invoke({"state": state or FIXTURE["request"]["state"], "questions": qs or questions()},
                              config)


class RequestAndAnswerTests(DeciderCase):
    def test_the_fixture_call_sends_the_probe_request_and_parses_the_answers(self):
        decider = self.make()
        response = self.ask(decider)
        request = self.wire.requests[0]
        self.assertEqual((request.method, str(request.url)), ("POST", URL))
        self.assertEqual(self.wire.bodies[0], FIXTURE["request"])
        self.assertEqual(request.headers["authorization"], f"Bearer {KEY}")
        self.assertEqual(request.headers["content-type"], "application/json")
        self.assertEqual(len(self.wire.requests), 1, "all questions go in one request")
        self.assertIsInstance(response, ClassifierResponse)
        self.assertEqual(response.model, "pplx-decider-v1.3")
        answers = FIXTURE["response"]["answers"]
        self.assertIsInstance(response.answers["urgent"], NoulAnswer)
        self.assertEqual(response.answers["urgent"].noul, answers["urgent"]["noul"])
        self.assertIsInstance(response.answers["category"], ChoiceAnswer)
        self.assertEqual(response.answers["category"].choice, "billing")
        self.assertEqual(response.answers["category"].confidence, answers["category"]["confidence"])
        self.assertEqual(response.answers["category"].probabilities, answers["category"]["probabilities"])
        self.assertIsInstance(response.answers["severity"], ScoreAnswer)
        self.assertEqual(response.answers["severity"].score, answers["severity"]["score"])
        self.assertEqual(response.answers["severity"].probabilities[2], 0.9120739429449293)
        self.assertEqual(response.request_id, FIXTURE["response_headers"]["x-request-id"])
        self.assertEqual((response.usage["input_tokens"], response.usage["output_tokens"]), (362, 3))

    def test_it_is_a_langchain_decision_model_named_after_the_setting(self):
        decider = self.make()
        self.assertIsInstance(decider, BaseDecisionModel)
        self.assertEqual(decider.model, "perplexity-ai/pplx-decider-v1.3")
        self.assertEqual(decider._provider, "decisions")

    def test_no_request_is_sent_on_construction(self):
        self.make()
        self.assertEqual(self.wire.requests, [])

    def test_no_null_fields_are_sent(self):
        decider = self.make()
        self.ask(decider, qs={"a": Noul(instructions="Is it?"),
                              "b": Noul(instructions="Is it?", criteria=NoulCriteria(true="yes")),
                              "c": Noul(instructions="Is it?", criteria=NoulCriteria(false="no"))})
        text = self.wire.requests[0].content.decode()
        self.assertNotIn("null", text)
        sent = self.wire.bodies[0]["questions"]
        self.assertEqual(sent["a"], {"type": "noul", "instructions": "Is it?"})
        self.assertEqual(sent["b"]["criteria"], {"true": "yes"})
        self.assertEqual(sent["c"]["criteria"], {"false": "no"})

    def test_a_dict_question_is_refused_and_nothing_is_sent(self):
        decider = self.make()
        with self.assertRaisesRegex(DecisionError, "question 'q'"):
            self.ask(decider, qs={"q": {"type": "noul", "instructions": "Is it?"}})
        self.assertEqual(self.wire.requests, [])

    def test_a_structured_state_is_sent_as_json(self):
        decider = self.make()
        self.ask(decider, state={"subject": "Hi", "lines": ["a", "b"]})
        self.assertEqual(self.wire.bodies[0]["state"], {"subject": "Hi", "lines": ["a", "b"]})

    def test_a_custom_path_auth_header_and_envelope(self):
        decider = self.make(settings=decider_settings(path="/v2/classify", auth_header="x-api-key",
                                                      envelope="input"))
        self.ask(decider)
        request = self.wire.requests[0]
        self.assertEqual(str(request.url), "https://integrate.api.nvidia.com/v1/v2/classify")
        self.assertEqual(request.headers["x-api-key"], KEY)
        self.assertNotIn("authorization", request.headers)
        self.assertEqual(self.wire.bodies[0], {"input": FIXTURE["request"]})

    def test_the_provider_omitting_usage_gives_none(self):
        body = copy.deepcopy(FIXTURE["response"])
        del body["usage"]
        self.assertIsNone(self.ask(self.make(good(body))).usage)

    def test_the_call_works_without_a_limiter(self):
        self.assertIsNotNone(self.ask(self.make(limiter=None)))


class TargetTests(DeciderCase):
    """The key goes only to DECIDER_BASE_URL's host, whatever DECIDER_PATH holds."""

    def test_a_path_that_changes_the_host_or_port_is_refused_before_any_request(self):
        bare = "https://integrate.api.nvidia.com"
        for base, path in ((bare, "@evil.example/x"), (bare, ".evil.example/x"), (bare, ":8443/x"),
                           (bare, "x"), (bare + "/v1", "x"), (bare + "/", "@evil.example/x"),
                           ("integrate.api.nvidia.com/v1", "/decisions")):  # no scheme: no host to check
            with self.subTest(base=base, path=path):
                decider = self.make(settings=decider_settings(base_url=base, path=path))
                with self.assertRaisesRegex(DecisionError, "DECIDER_PATH"):
                    self.ask(decider)
                self.assertEqual(self.wire.requests, [])

    def test_a_plain_path_is_sent_to_the_base_urls_host(self):
        for base in ("https://integrate.api.nvidia.com", "https://integrate.api.nvidia.com/v1/",
                     "http://localhost:8080/v1"):
            with self.subTest(base=base):
                decider = self.make(settings=decider_settings(base_url=base, path="/p/q"))
                self.ask(decider)
                self.assertEqual(str(self.wire.requests[0].url), base.rstrip("/") + "/p/q")


class ParseTests(DeciderCase):
    def answer_with(self, **answer):
        body = copy.deepcopy(FIXTURE["response"])
        body["answers"] = {"q": answer}
        return self.ask(self.make(good(body)), qs={"q": Noul(instructions="x")})

    def test_values_a_hair_outside_zero_and_one_are_clamped(self):
        self.assertEqual(self.answer_with(type="noul", noul=1.0000000000000002).answers["q"].noul, 1.0)
        self.assertEqual(self.answer_with(type="noul", noul=-1e-17).answers["q"].noul, 0.0)
        answer = self.answer_with(type="choice", choice="a", probabilities={"a": 1.0}, confidence=-1e-17)
        self.assertEqual(answer.answers["q"].confidence, 0.0)

    def test_a_value_far_outside_is_an_error_naming_the_field(self):
        with self.assertRaises(DecisionError) as caught:
            self.answer_with(type="choice", choice="a", probabilities={"a": 1.0}, confidence=1.2)
        message = str(caught.exception)
        self.assertIn("not understood", message)
        self.assertIn("confidence", message)
        self.assertNotIn("1.2", message)

    def test_an_unknown_answer_type_is_an_error(self):
        with self.assertRaisesRegex(DecisionError, "not understood: .*q"):
            self.answer_with(type="locate")

    def test_a_response_without_answers_is_an_error(self):
        with self.assertRaisesRegex(DecisionError, "not understood: .*answers") as caught:
            self.ask(self.make(good({"model": "m"})))
        self.assertNotIn("pplx", str(caught.exception))

    def test_a_json_body_that_is_not_an_object_is_an_error(self):
        with self.assertRaisesRegex(DecisionError, "not understood"):
            self.ask(self.make(httpx.Response(200, json=[1, 2])))

    def test_a_200_that_is_not_json_is_an_error_without_a_traceback_type(self):
        with self.assertRaisesRegex(DecisionError, "not understood"):
            self.ask(self.make(httpx.Response(200, text="<html>ok</html>")))


class RetryTests(DeciderCase):
    def test_429_waits_the_retry_after_and_every_attempt_takes_the_limiter(self):
        limiter = Limiter()
        decider = self.make(httpx.Response(429, headers={"retry-after": "1"}), good(), limiter=limiter)
        self.assertIsNotNone(self.ask(decider))
        self.assertEqual(len(self.wire.requests), 2)
        self.assertTrue(1 <= self.sleeps[0] < 2, self.sleeps)
        self.assertEqual(limiter.acquired, 2)
        self.assertEqual(len(self.notes), 1)

    def test_an_enormous_retry_after_is_capped_and_then_gives_up(self):
        decider = self.make(httpx.Response(429, headers={"retry-after": "3600"}))
        with self.assertRaisesRegex(DecisionError, "429"):
            self.ask(decider)
        self.assertEqual(len(self.wire.requests), 4, "the first try and three retries")
        self.assertEqual(len(self.sleeps), 3)
        self.assertTrue(all(s <= 30 for s in self.sleeps), self.sleeps)

    def test_server_errors_are_retried(self):
        for status in (500, 502, 503, 504):
            with self.subTest(status=status):
                decider = self.make(httpx.Response(status), good())
                self.assertIsNotNone(self.ask(decider))
                self.assertEqual(len(self.wire.requests), 2)

    def test_timeouts_and_connection_errors_are_retried(self):
        for failure in (httpx.ReadTimeout("slow"), httpx.ConnectError("down")):
            with self.subTest(failure=type(failure).__name__):
                decider = self.make(failure, good())
                self.assertIsNotNone(self.ask(decider))
                self.assertEqual(len(self.wire.requests), 2)

    def test_a_connection_that_never_comes_up_is_a_decision_error(self):
        decider = self.make(httpx.ConnectError("down"))
        with self.assertRaisesRegex(DecisionError, "reach"):
            self.ask(decider)
        self.assertEqual(len(self.wire.requests), 4)

    def test_client_errors_are_not_retried_and_show_the_providers_message(self):
        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                body = {"error": {"message": f"nope {status}"}}
                decider = self.make(httpx.Response(status, json=body))
                with self.assertRaises(DecisionError) as caught:
                    self.ask(decider)
                self.assertIn(str(status), str(caught.exception))
                self.assertIn(f"nope {status}", str(caught.exception))
                self.assertNotIn(KEY, str(caught.exception))
                self.assertEqual((len(self.wire.requests), self.sleeps), (1, []))

    def test_an_error_message_that_echoes_the_key_is_masked(self):
        body = {"error": {"message": f"bad key {KEY}"}}
        with self.assertRaises(DecisionError) as caught:
            self.ask(self.make(httpx.Response(401, json=body)))
        self.assertNotIn(KEY, str(caught.exception))
        self.assertNotIn(KEY, repr(caught.exception))

    def test_an_html_gateway_error_names_the_status_without_a_traceback(self):
        decider = self.make(httpx.Response(504, text="<html><body>Gateway Timeout</body></html>"))
        with self.assertRaises(DecisionError) as caught:
            self.ask(decider)
        self.assertIn("504", str(caught.exception))
        self.assertNotIn("<html>", str(caught.exception))
        self.assertNotIsInstance(caught.exception.__cause__, json.JSONDecodeError)

    def test_ctrl_c_stops_further_retries(self):
        calls = []

        def check():
            calls.append(1)
            if len(calls) > 1:
                raise KeyboardInterrupt

        decider = self.make(httpx.Response(503), good())
        token = BEFORE_ATTEMPT.set(check)
        try:
            with self.assertRaises(KeyboardInterrupt):
                self.ask(decider)
        finally:
            BEFORE_ATTEMPT.reset(token)
        self.assertEqual(len(self.wire.requests), 1, "no second attempt after the stop")


class WarningTextTests(DeciderCase):
    def warning_for(self, outcome):
        decider = self.make(outcome, good())
        self.ask(decider)
        return self.notes[0]

    def test_the_warning_names_the_real_cause(self):
        for outcome, words in ((httpx.Response(429), "rate limit"), (httpx.Response(503), "server error 503"),
                               (httpx.ReadTimeout("x"), "timed out"), (httpx.ConnectError("x"), "connection")):
            with self.subTest(words=words):
                note = self.warning_for(outcome)
                self.assertIn(words, note)
                self.assertNotIn("_Failure", note)
                if words != "rate limit":
                    self.assertNotIn("probably a rate limit", note)


class ErrorChainTests(DeciderCase):
    def reachable(self, error):
        """Every object on the exception chain, with the request and response they hold."""
        seen, found = set(), []
        stack = [error]
        while stack:
            item = stack.pop()
            if item is None or id(item) in seen:
                continue
            seen.add(id(item))
            found.append(item)
            stack += [item.__cause__, item.__context__, getattr(item, "response", None),
                      getattr(item, "request", None)]
            if isinstance(item, httpx.Response):
                stack.append(item.request)
        return found

    def test_no_object_on_the_chain_holds_the_key(self):
        for outcome in (httpx.Response(401, json={"error": {"message": "no"}}), httpx.Response(504),
                        httpx.ConnectError("down"), httpx.Response(200, json={"model": "m"})):
            with self.subTest(outcome=type(outcome).__name__):
                decider = self.make(outcome, settings=decider_settings(auth_header="x-api-key"))
                with self.assertRaises(DecisionError) as caught:
                    self.ask(decider)
                for item in self.reachable(caught.exception):
                    self.assertNotIn(KEY, repr(getattr(item, "headers", "")), type(item).__name__)
                    self.assertNotIn(KEY, repr(item.__dict__ if hasattr(item, "__dict__") else ""))
                self.assertIsNone(caught.exception.__context__)
                self.assertIsNone(caught.exception.__cause__)


class KeySecrecyTests(DeciderCase):
    def test_the_same_key_for_chat_and_decider_is_in_no_repr_or_dump(self):
        settings = Settings.from_env({**BASE_ENV, "EMBEDDING_API_KEY": KEY, "MEMORY_API_KEY": KEY,
                                      "DAYTONA_API_KEY": KEY})
        self.assertEqual((settings.chat.api_key, settings.decider.api_key), (KEY, KEY))
        decider = self.make(settings=settings.decider)
        self.ask(decider)
        for text in (repr(settings), str(settings), repr(settings.chat), repr(settings.embeddings),
                     repr(settings.memory), repr(settings.sandbox), repr(settings.decider), repr(decider),
                     str(decider.model_dump())):
            self.assertNotIn(KEY, text)

    def test_the_key_is_in_no_repr_or_dump(self):
        own = "nvapi-OWN-decider-key-777"
        decider = self.make(settings=decider_settings(api_key=own))
        self.ask(decider)
        settings = Settings.from_env({**BASE_ENV, "DECIDER_API_KEY": own})
        self.assertEqual(settings.decider.api_key, own)
        for text in (repr(decider), str(decider), str(decider.model_dump()), repr(decider.model_dump()),
                     decider.model_dump_json(), repr(settings.decider), repr(settings)):
            self.assertNotIn(own, text)

    def test_the_key_is_not_a_field(self):
        self.assertFalse([name for name in HttpDecisionModel.model_fields if "key" in name.lower()
                          or "header" in name.lower()])


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        decider = Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}).decider
        self.assertEqual((decider.enabled, decider.provider, decider.model, decider.base_url),
                         (False, "decisions", "perplexity-ai/pplx-decider-v1.3",
                          "https://integrate.api.nvidia.com/v1"))
        self.assertEqual((decider.path, decider.auth_header, decider.envelope, decider.timeout),
                         (None, None, None, 10))

    def test_own_values(self):
        decider = Settings.from_env({**BASE_ENV, "DECIDER_PROVIDER": "Decisions", "DECIDER_MODEL": "x",
                                     "DECIDER_BASE_URL": "https://api.perplexity.ai/v1",
                                     "DECIDER_API_KEY": "own", "DECIDER_PATH": "/p",
                                     "DECIDER_AUTH_HEADER": "x-api-key", "DECIDER_ENVELOPE": "input",
                                     "DECIDER_TIMEOUT": "5"}).decider
        self.assertEqual((decider.enabled, decider.provider, decider.model, decider.base_url, decider.api_key),
                         (True, "decisions", "x", "https://api.perplexity.ai/v1", "own"))
        self.assertEqual((decider.path, decider.auth_header, decider.envelope, decider.timeout),
                         ("/p", "x-api-key", "input", 5))

    def test_a_blank_key_reuses_the_chat_key_on_the_same_host(self):
        self.assertEqual(Settings.from_env(BASE_ENV).decider.api_key, KEY)

    def test_a_blank_key_never_reuses_the_chat_key_on_another_host(self):
        for chat_url in ("https://api.openai.com/v1", None):
            env = {**BASE_ENV}
            if chat_url:
                env["OPENAI_BASE_URL"] = chat_url
            else:
                del env["OPENAI_BASE_URL"]
            with self.subTest(chat_url=chat_url):
                self.assertIsNone(Settings.from_env(env).decider.api_key)

    def test_an_insecure_decider_url_never_gets_the_chat_key(self):
        insecure = "http://integrate.api.nvidia.com/v1"
        for chat_url in ("https://integrate.api.nvidia.com/v1", insecure):  # the second: the very same origin
            with self.subTest(chat_url=chat_url):
                env = {**BASE_ENV, "DECIDER_BASE_URL": insecure, "OPENAI_BASE_URL": chat_url}
                self.assertIsNone(Settings.from_env(env).decider.api_key)

    def test_a_decider_path_that_is_not_a_plain_path_is_refused(self):
        for path in ("@evil.example/x", "//evil.example/x", "https://evil.example/x", "x", ".evil.example/x",
                     ":8443/x", "/a//b", "/a/../b", "/..", "/a\\b", "/a?b", "/a#b", "/a b", "/a@b", "/a:b"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "DECIDER_PATH"):
                Settings.from_env({**BASE_ENV, "DECIDER_PATH": path})
        for path in ("/decisions", "/v2/classify", "/a.b_c-d~e/f", "/"):
            with self.subTest(path=path):
                self.assertEqual(Settings.from_env({**BASE_ENV, "DECIDER_PATH": path}).decider.path, path)
        self.assertIsNone(Settings.from_env(BASE_ENV).decider.path)

    def test_a_given_key_wins_on_any_host(self):
        env = {**BASE_ENV, "OPENAI_BASE_URL": "https://api.openai.com/v1", "DECIDER_API_KEY": "own"}
        self.assertEqual(Settings.from_env(env).decider.api_key, "own")

    def test_the_chat_key_is_reused_only_for_the_same_secure_origin(self):
        cases = {
            "https://integrate.api.nvidia.com/v1": True,
            "https://INTEGRATE.api.nvidia.com/v1/": True,
            "https://integrate.api.nvidia.com:443/v1": True,
            "https://integrate.api.nvidia.com/other": True,
            "http://integrate.api.nvidia.com/v1": False,
            "https://integrate.api.nvidia.com:8443/v1": False,
            "integrate.api.nvidia.com/v1": False,
            "https://integrate.api.nvidia.com.evil.example/v1": False,
            "https://integrate.api.nvidia.com@evil.example/v1": False,
            "": False,
        }
        for chat_url, reused in cases.items():
            with self.subTest(chat_url=chat_url):
                env = {**BASE_ENV, "OPENAI_BASE_URL": chat_url}
                self.assertEqual(Settings.from_env(env).decider.api_key, KEY if reused else None)

    def test_a_blank_chat_url_means_openai_and_two_unparseable_urls_never_match(self):
        env = {**BASE_ENV, "DECIDER_BASE_URL": "https://api.openai.com/v1"}
        del env["OPENAI_BASE_URL"]
        self.assertEqual(Settings.from_env(env).decider.api_key, KEY)
        env = {**BASE_ENV, "DECIDER_BASE_URL": "nohost", "OPENAI_BASE_URL": "alsonohost"}
        self.assertIsNone(Settings.from_env(env).decider.api_key)

    def test_bad_values_are_value_errors(self):
        with self.assertRaisesRegex(ValueError, "DECIDER_PROVIDER must be one of: decisions"):
            Settings.from_env({**BASE_ENV, "DECIDER_PROVIDER": "systemone"})
        for value in ("0", "x"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "DECIDER_TIMEOUT"):
                Settings.from_env({**BASE_ENV, "DECIDER_TIMEOUT": value})

    def test_the_static_provider_names_match_the_registry(self):
        self.assertEqual(DECIDER_PROVIDERS, DECIDERS.names())

    def test_config_and_main_stay_light(self):
        import subprocess
        import sys
        code = ("import sys, deep_agents_demo.config, deep_agents_demo.ui.cli.main; "
                "print([m for m in sys.modules if m in ('deep_agents_demo.providers.decisions', "
                "'langchain_core.decisions')])")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")


class DialectContractTests(unittest.TestCase):
    def test_every_dialect_builds_the_probe_request_and_parses_the_probe_response(self):
        for name in DECIDERS.names():
            with self.subTest(dialect=name):
                dialect = DECIDERS.get(name)()
                path, body = dialect.build(FIXTURE["request"]["model"], FIXTURE["request"]["state"], questions())
                self.assertTrue(path.startswith("/"))
                self.assertEqual(body, FIXTURE["request"])
                response = dialect.parse(FIXTURE["response"], FIXTURE["response_headers"])
                self.assertEqual(set(response.answers), set(FIXTURE["request"]["questions"]))
                self.assertEqual(response.request_id, FIXTURE["response_headers"]["x-request-id"])


class ResourcesTests(unittest.TestCase):
    def settings(self, rpm=0.0, **decider):
        root = Path(tempfile.mkdtemp())
        settings = Settings(
            chat=ChatSettings(api_key="chat-key", model="m", base_url="https://integrate.api.nvidia.com/v1"),
            decider=DeciderSettings(**decider), rag_enabled=False, requests_per_minute=rpm,
            memory=MemorySettings(enabled=False),
            paths=Paths(data=root / "data", workspace=root / "ws", checkpoints=root / "data" / "cp.sqlite"))
        prepare_workspace(settings)
        return settings

    def test_off_by_default(self):
        with Resources.open(self.settings()) as resources:
            self.assertIsNone(resources.decider)

    def test_on_builds_the_decider_and_makes_no_request(self):
        def refuse(*args, **kwargs):
            raise AssertionError("a request was made")
        warnings = []
        with patch.object(httpx.Client, "send", refuse), \
                Resources.open(self.settings(enabled=True, api_key=KEY), warn=warnings.append) as resources:
            self.assertIsInstance(resources.decider.inner, HttpDecisionModel)
            self.assertNotIn(KEY, repr(resources))
            self.assertNotIn("chat-key", repr(resources))
        self.assertEqual(warnings, [])

    def test_on_without_a_key_stays_off_with_one_clear_warning(self):
        warnings = []
        with Resources.open(self.settings(enabled=True, api_key=None), warn=warnings.append) as resources:
            self.assertIsNone(resources.decider)
        self.assertEqual(len(warnings), 1)
        self.assertIn("DECIDER_API_KEY", warnings[0])

    def test_a_decision_log_that_cannot_be_opened_warns_once_and_the_decider_still_works(self):
        import sqlite3
        warnings = []
        with patch.object(resources_module, "DecisionLog", side_effect=sqlite3.OperationalError("unable to open")), \
                Resources.open(self.settings(enabled=True, api_key=KEY), warn=warnings.append) as resources:
            self.assertIsInstance(resources.decider, HttpDecisionModel)  # not wrapped: nothing is logged
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn("decision log", warnings[0])
        self.assertIn("not logged", warnings[0])

    def test_the_decider_has_no_limiter_when_requests_per_minute_is_unset(self):
        with Resources.open(self.settings(enabled=True, api_key=KEY)) as resources:
            self.assertIsNone(resources.decider.inner._limiter)  # API_REQUESTS_PER_MINUTE is 0 here

    def test_the_decider_shares_the_process_limiter(self):
        from deep_agents_demo.providers.rate_limit import rate_limiter
        with Resources.open(self.settings(rpm=30, enabled=True, api_key=KEY)) as resources:
            self.assertIs(resources.decider.inner._limiter, rate_limiter(30))


class CheckDeciderTests(unittest.TestCase):
    def run_check(self, settings, *outcomes):
        wire = Wire(*(outcomes or (good(),)))
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                commands.check_decider(settings, client=wire.client(), sleep=lambda s: None)
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue(), wire

    def test_ok(self):
        answer = {"model": "pplx-decider-v1.3", "answers": {"check": {"type": "noul", "noul": 0.97}},
                  "usage": {"input_tokens": 30, "output_tokens": 2}}
        code, out, err, wire = self.run_check(Settings.from_env(BASE_ENV), good(answer))
        self.assertEqual(code, 0)
        self.assertIn("perplexity-ai/pplx-decider-v1.3", out)
        self.assertRegex(out, r"probability 0\.970")
        self.assertRegex(out, r"\d+ ms")
        self.assertEqual(len(wire.requests), 1)
        sent = wire.bodies[0]
        self.assertEqual(list(sent["questions"].values())[0]["type"], "noul")
        self.assertEqual(len(sent["questions"]), 1)
        self.assertNotIn(KEY, out + err)

    def test_failing_401_prints_the_message_and_exits_1(self):
        code, out, err, wire = self.run_check(
            Settings.from_env(BASE_ENV), httpx.Response(401, json={"error": {"message": "Invalid key"}}))
        self.assertEqual(code, 1)
        self.assertIn("401", err)
        self.assertIn("Invalid key", err)
        self.assertNotIn(KEY, out + err)
        self.assertEqual(len(wire.requests), 1)

    def test_off_says_how_to_turn_it_on_and_exits_1(self):
        code, out, err, wire = self.run_check(Settings.from_env({**BASE_ENV, "DECIDER_ENABLED": "false"}))
        self.assertEqual(code, 1)
        self.assertIn("DECIDER_ENABLED=true", err)
        self.assertEqual(wire.requests, [])

    def test_a_blank_key_on_another_host_says_to_set_the_key_and_exits_1(self):
        env = {**BASE_ENV, "OPENAI_BASE_URL": "https://api.openai.com/v1"}
        code, out, err, wire = self.run_check(Settings.from_env(env))
        self.assertEqual(code, 1)
        self.assertIn("DECIDER_API_KEY", err)
        self.assertNotIn(KEY, out + err)
        self.assertEqual(wire.requests, [])


class CheckDeciderDispatchTests(unittest.TestCase):
    def test_the_flag_runs_the_check_before_the_chat_needs_a_model(self):
        settings = Settings.from_env({})
        _parser, args = cli.parse_args(["--check-decider"])
        with patch.object(cli, "commands") as cmds, patch.object(cli, "run_chat") as run:
            cmds.UsageError = commands.UsageError
            cli.dispatch(settings, args)
        cmds.check_decider.assert_called_once_with(settings)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
