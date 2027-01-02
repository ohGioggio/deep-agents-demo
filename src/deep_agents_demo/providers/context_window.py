"""How many tokens the chat model can read at once (its context window), so that long chats are
summarized before they are too long for it: MODEL_CONTEXT_WINDOW, else what the chat's own endpoint
says in its list of models, else what the client library knows, else unknown."""
import functools
from typing import Any

import httpx
from langchain_openai import ChatOpenAI

from deep_agents_demo.config import Settings

# The names OpenAI-compatible providers and servers use for it in GET /models.
FIELDS = ("context_window", "context_length", "max_model_len", "max_context_length")
TIMEOUT = 3  # seconds: the chat is waiting for the agent


def _size(entry: dict) -> int | None:
    meta = entry.get("meta")  # llama.cpp: the size it was started with
    found = [entry.get(name) for name in FIELDS] + [meta.get("n_ctx") if isinstance(meta, dict) else None]
    return next((n for n in found if isinstance(n, int) and not isinstance(n, bool) and n > 0), None)


def _fetch(base_url: str, api_key: str | None) -> Any:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    response = httpx.get(base_url.rstrip("/") + "/models", headers=headers, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


@functools.lru_cache(maxsize=8)
def _listed(base_url: str, api_key: str | None) -> dict[str, int | None]:
    """{model id: size or None}, asked once per run. Empty when the endpoint can't say."""
    try:
        entries = _fetch(base_url, api_key)["data"]
        return {str(entry["id"]): _size(entry) for entry in entries}
    except Exception:  # offline, no such list, another shape: the chat works without it
        return {}


def context_window(settings: Settings, model: str | None = None) -> tuple[int | None, str]:
    """(tokens or None, where the number comes from) for ``model``, or for the chat model."""
    chat = settings.chat
    name = model or chat.model
    if chat.context_window and name == chat.model:
        return chat.context_window, "MODEL_CONTEXT_WINDOW"
    if chat.base_url:  # blank is OpenAI, whose list has no sizes
        listed = _listed(chat.base_url, chat.api_key)
        # A local server with one model often answers to any name.
        size = listed.get(name or "") or (next(iter(listed.values())) if len(listed) == 1 else None)
        if size:
            return size, "the provider"
    return None, ""


def with_window(made: ChatOpenAI, settings: Settings, model: str | None = None) -> ChatOpenAI:
    """``made``, the chat model for ``model``, told its context window when that can be found out."""
    size, _ = context_window(settings, model)
    if size:
        made.profile = {**(made.profile or {}), "max_input_tokens": size}
    return made
