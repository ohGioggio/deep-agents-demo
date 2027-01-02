"""A decision model over HTTP: probabilities for yes/no, choice and score questions.

``HttpDecisionModel`` is a LangChain ``BaseDecisionModel``. One call sends every question in
one request. How a request is written and an answer read is a *dialect*, two pure functions
registered by name (``DECIDER_PROVIDER``); ``decisions`` is Perplexity's ``/decisions`` format,
which NVIDIA also serves. Retries, the shared request cap and Ctrl+C are the same as for the
embeddings (``providers.retry``). The key lives only in the request headers, never in a field.
"""
import json
import time
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple
from urllib.parse import urlsplit

import httpx
from langchain_core.decisions import BaseDecisionModel, Choice, ClassifierResponse, Noul, Score
from pydantic import PrivateAttr, ValidationError

from deep_agents_demo.providers.chat import BEFORE_ATTEMPT
from deep_agents_demo.providers.registry import ProviderRegistry
from deep_agents_demo.providers.retry import with_retries

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_RETRIES = 3
MAX_WAIT = 30  # seconds: a decision runs inside a pipeline node, so no long sleeps
CLAMP = 1e-9   # how far outside [0, 1] a probability may round and still be accepted


class DecisionError(Exception):
    """A decision could not be made. The message is safe to show: no key, no response body."""


class Dialect(NamedTuple):
    build: Callable[[str, Any, Mapping], tuple[str, dict]]       # (model, state, questions) -> (path, body)
    parse: Callable[[Any, Mapping], ClassifierResponse]          # (json, headers) -> response


DECIDERS: ProviderRegistry[Callable[[], Dialect]] = ProviderRegistry("decision provider")


def _build(model: str, state, questions: Mapping) -> tuple[str, dict]:
    sent = {}
    for name, question in questions.items():
        if not isinstance(question, (Noul, Choice, Score)):
            raise DecisionError(f"question {name!r} must be a Noul, Choice or Score, "
                                f"not {type(question).__name__}")
        sent[name] = question.model_dump(mode="json", exclude_none=True)
    try:
        json.dumps(state)
    except (TypeError, ValueError):
        raise DecisionError("the state must be text or JSON (strings, numbers, lists and objects)") from None
    return "/decisions", {"model": model, "state": state, "questions": sent}


def _clamped(data: dict) -> dict:
    """The answers with ``noul`` and ``confidence`` that rounded a hair outside [0, 1] put back."""
    answers = data.get("answers")
    if not isinstance(answers, dict):
        return data
    fixed = {}
    for name, answer in answers.items():
        if isinstance(answer, dict):
            answer = dict(answer)
            for field in ("noul", "confidence"):
                value = answer.get(field)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    if -CLAMP <= value < 0:
                        answer[field] = 0.0
                    elif 1 < value <= 1 + CLAMP:
                        answer[field] = 1.0
        fixed[name] = answer
    return {**data, "answers": fixed}


def _parse(data, headers: Mapping) -> ClassifierResponse:
    if not isinstance(data, dict):
        raise DecisionError("the decision provider's answer was not understood: it is not a JSON object")
    try:
        return ClassifierResponse.model_validate({**_clamped(data), "request_id": headers.get("x-request-id")})
    except ValidationError as error:
        # The field paths only: the messages and inputs of pydantic's errors would echo the body.
        paths = list(dict.fromkeys(".".join(str(part) for part in item["loc"]) or "response"
                                   for item in error.errors()))
    raise DecisionError("the decision provider's answer was not understood: " + ", ".join(paths[:3]))


@DECIDERS.register("decisions")
def decisions_dialect() -> Dialect:
    return Dialect(_build, _parse)


class _Failure(Exception):
    """An answer with an error status; ``response`` gives the retry policy its Retry-After."""

    def __init__(self, response: httpx.Response):
        super().__init__(f"HTTP {response.status_code}")
        self.response = response


def _retryable(error: Exception) -> bool:
    if isinstance(error, _Failure):
        return error.response.status_code in RETRY_STATUSES
    # A connection that drops is tried again; a request httpx can't send at all would fail every time.
    return isinstance(error, httpx.TransportError) and not isinstance(
        error, (httpx.UnsupportedProtocol, httpx.LocalProtocolError))


def _describe(error: Exception) -> str:
    """What went wrong, for the retry warning."""
    if isinstance(error, _Failure):
        status = error.response.status_code
        return "rate limit" if status == 429 else f"server error {status}"
    return "timed out" if isinstance(error, httpx.TimeoutException) else "connection error"


def _provider_message(response: httpx.Response) -> str | None:
    """The provider's own ``error.message`` (or ``message``), if the body is JSON with one."""
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, dict):
        error = body.get("error")
        message = error.get("message") if isinstance(error, dict) else error if isinstance(error, str) \
            else body.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()  # cut by the caller, after the key is masked
    return None


def _site(url: str) -> tuple[str, str, int | None] | None:
    """(scheme, host, port) of a URL, default port filled in; None when it has no readable host."""
    try:
        parts = urlsplit(url)
        port = parts.port or {"https": 443, "http": 80}.get(parts.scheme)
    except ValueError:  # a bad port
        return None
    return (parts.scheme, parts.hostname.lower(), port) if parts.hostname else None


class HttpDecisionModel(BaseDecisionModel):
    """Calls a decision endpoint. Builds no connection until the first call."""

    _headers: dict = PrivateAttr()   # holds the key: it is private, so it is in no repr or dump
    _client: Any = PrivateAttr()
    _limiter: Any = PrivateAttr()
    _notify: Callable[[str], None] = PrivateAttr()
    _sleep: Callable[[float], None] = PrivateAttr()
    _dialect: Dialect = PrivateAttr()
    _url: str = PrivateAttr()
    _path: str | None = PrivateAttr()
    _envelope: str | None = PrivateAttr()
    _name: str = PrivateAttr()

    def __init__(self, settings, *, client: httpx.Client | None = None, limiter=None,
                 notify: Callable[[str], None] | None = None, sleep: Callable[[float], None] = time.sleep):
        super().__init__(model=settings.model)
        self._dialect = DECIDERS.get(settings.provider)()
        header = settings.auth_header
        if header and header.lower() != "authorization":
            self._headers = {header: settings.api_key}
        else:
            self._headers = {"Authorization": f"Bearer {settings.api_key}"}
        self._client = client or httpx.Client(timeout=settings.timeout)
        self._limiter, self._sleep = limiter, sleep
        self._notify = notify or (lambda message: None)
        self._url, self._path, self._envelope = settings.base_url.rstrip("/"), settings.path, settings.envelope
        self._name = settings.provider

    @property
    def _provider(self) -> str:
        return self._name

    def _masked(self, text: str) -> str:
        for value in self._headers.values():
            secret = value.removeprefix("Bearer ")
            if secret:
                text = text.replace(secret, "***")
        return text

    def _send(self, url: str, body: dict) -> httpx.Response:
        response = self._client.post(url, json=body, headers=self._headers)
        if response.status_code >= 400:
            raise _Failure(response)
        return response

    def _classify(self, state, questions) -> ClassifierResponse:
        path, body = self._dialect.build(self.model, state, questions)
        if self._envelope:
            body = {self._envelope: body}
        target = self._path or path
        url = self._url + target
        # The key goes only to DECIDER_BASE_URL's own host and port: a path that would change them
        # ("@other.example/x" after a base URL without a path) is refused before anything is sent.
        if not target.startswith("/") or _site(url) is None or _site(url) != _site(self._url):
            raise DecisionError("DECIDER_PATH must be a path such as /decisions, and DECIDER_BASE_URL a full URL: "
                                "with the current values the request would not go to DECIDER_BASE_URL's host")

        # The DecisionError is raised outside every ``except``, so it has no __context__: the
        # failed request (and the key in its headers) is not reachable from it.
        problem, response = None, None
        try:
            response = with_retries(lambda: self._send(url, body), retryable=_retryable,
                                    max_retries=MAX_RETRIES, sleep=self._sleep, notify=self._notify,
                                    limiter=self._limiter, label="Decision request", max_wait=MAX_WAIT,
                                    before_attempt=BEFORE_ATTEMPT.get(), describe=_describe)
        except _Failure as failure:
            problem = self._failure_text(failure.response)
        except (httpx.TimeoutException, httpx.ConnectError) as error:
            problem = (f"couldn't reach the decision provider at {self._url} "
                       f"({type(error).__name__}); check DECIDER_BASE_URL")
        except httpx.HTTPError as error:
            problem = f"the request to the decision provider failed ({type(error).__name__})"
        if problem or response is None:
            raise DecisionError(problem)
        try:
            data = response.json()
        except ValueError:
            problem = "the decision provider's answer was not understood: it is not JSON"
        if problem:
            raise DecisionError(problem)
        return self._dialect.parse(data, response.headers)

    def _failure_text(self, response: httpx.Response) -> str:
        status = response.status_code
        text = f"the decision provider answered {status}"
        message = _provider_message(response)
        if message:  # masked first: a cut through the key would leave a part of it that no longer matches
            text += f": {self._masked(message)[:300]}"
        if status in (401, 403):
            text += " (check DECIDER_API_KEY)"
        elif status == 404:
            text += " (check DECIDER_BASE_URL, DECIDER_PATH and DECIDER_MODEL)"
        elif status == 429:
            text += " (rate limited; try again later or set API_REQUESTS_PER_MINUTE)"
        return text
