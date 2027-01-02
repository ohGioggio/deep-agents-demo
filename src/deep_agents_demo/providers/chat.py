"""The chat model client."""
import contextvars
import threading
from collections.abc import Callable

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

from deep_agents_demo.config import Settings, SettingsError
from deep_agents_demo.providers.rate_limit import rate_limiter
from deep_agents_demo.providers.usage import CURRENT


class UsageCounter(BaseCallbackHandler):
    """Counts the model calls and the tokens of every answer it sees. Thread-safe: subagents,
    plan workers and room turns run on several threads. Each answer also goes to the tally of
    the chat turn that started it (providers/usage.py), when one is running."""

    def __init__(self):
        self._lock = threading.Lock()
        self._calls = self._input_tokens = self._output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        if not tokens_in and not tokens_out:  # a provider that reports usage in llm_output instead
            usage = (response.llm_output or {}).get("token_usage") or {}
            tokens_in, tokens_out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        with self._lock:
            self._calls += 1
            self._input_tokens += tokens_in
            self._output_tokens += tokens_out
        tally = CURRENT.get()
        if tally is not None:
            tally.add(tokens_in, tokens_out)

    def snapshot(self) -> tuple[int, int, int]:
        """(model calls, input tokens, output tokens): the running chat turn's own tally when one
        is running in this context (a turn starts at zero), else the process's totals."""
        tally = CURRENT.get()
        if tally is not None:
            return tally.snapshot()
        with self._lock:
            return self._calls, self._input_tokens, self._output_tokens


_USAGE = UsageCounter()  # one for the process: every chat model the app builds reports to it


def usage_counter() -> UsageCounter:
    return _USAGE


# Called before every HTTP attempt of a chat model call (the first and each retry) when set in
# the caller's context; it may raise to start no attempt. The chat sets one for a reply that can
# be stopped (ui/cli/reply.py): after the stop, the client's own retries start nothing new.
BEFORE_ATTEMPT: contextvars.ContextVar[Callable[[], None] | None] = contextvars.ContextVar(
    "before_model_attempt", default=None)


def _before_attempt(_request) -> None:
    check = BEFORE_ATTEMPT.get()
    if check is not None:
        check()


def screening_down(error) -> bool:
    """NVIDIA checks each image before the model sees it; whether ``error`` (an API error, or its
    response's text) says that this check is down. Text alone still goes through."""
    return "content safety screening is temporarily unavailable" in f"{error} {getattr(error, 'body', '')}".lower()


def _stop_screening_retries(response) -> None:
    """The client would retry six times, for about half a minute: once is enough for this error."""
    if response.status_code == 503 and response.request.headers.get("x-stainless-retry-count", "0") != "0":
        response.read()
        if screening_down(response.text):
            response.headers["x-should-retry"] = "false"


def _check_each_attempt(model: ChatOpenAI) -> ChatOpenAI:
    """Run ``BEFORE_ATTEMPT`` before each request the model's HTTP client sends. The client retries
    inside one call (``max_retries``), so this is the only place a retry can be refused. The hook
    is added once to a client that several models may share."""
    client = getattr(getattr(model, "root_client", None), "_client", None)
    hooks = getattr(client, "event_hooks", None)
    if client is not None and hooks is not None and _before_attempt not in hooks.get("request", []):
        client.event_hooks = {"request": [*hooks.get("request", []), _before_attempt],
                              "response": [*hooks.get("response", []), _stop_screening_retries]}
    return model


def _client(settings: Settings, model: str | None, api_key, base_url, http_client=None) -> ChatOpenAI:
    # Shares the request cap with the embeddings; retries ride out transient errors, and the
    # timeout turns a hung request into one of them instead of a wait without end.
    # ``http_client`` replaces the default HTTP client (tests pass one with a fake transport).
    extra = {"http_client": http_client} if http_client is not None else {}
    return _check_each_attempt(ChatOpenAI(
        model=model,  # type: ignore[arg-type]  # the app refuses to start without one
        api_key=api_key, base_url=base_url,
        rate_limiter=rate_limiter(settings.requests_per_minute), max_retries=6,
        timeout=settings.request_timeout,
        stream_usage=True,  # token counts on streamed answers too
        callbacks=[_USAGE],  # counted for the run store (persistence/runs.py)
        **extra))


def chat_model(settings: Settings, model: str | None = None) -> ChatOpenAI:
    """The configured chat model, or another ``model`` id on the same endpoint and key."""
    return _client(settings, model or settings.chat.model, settings.chat.api_key,
                   settings.chat.base_url)


def memory_chat_model(settings: Settings) -> ChatOpenAI:
    """The model that decides how a new memory changes the old ones (settings.memory).
    Blank memory settings fall back to the chat model's; its key only on the chat's own origin."""
    memory, chat = settings.memory, settings.chat
    problem = settings.memory_key_problem()
    if problem:  # never leave the key blank here: the client would read OPENAI_API_KEY itself
        raise SettingsError(problem)
    return _client(settings, memory.model or chat.model, memory.api_key or chat.api_key,
                   memory.base_url or chat.base_url)
