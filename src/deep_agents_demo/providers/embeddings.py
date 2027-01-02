"""String-only OpenAI-compatible embeddings with NVIDIA passage/query modes.

NVIDIA's endpoint answers two different problems with the same HTTP 500
"service inference failed": some multi-text batches fail every time even though
each text embeds fine alone, and its free tier (about 40 requests per minute)
reports an exceeded limit the same way instead of with 429. So a failing batch
is split in half until it goes through, and only a single text that still fails
is retried with backoff (up to a minute, enough to outlast a rate-limit window).
"""
import json
import time
from urllib.parse import urlparse

import openai
from langchain_core.embeddings import Embeddings
from openai import OpenAI

from deep_agents_demo.config import SettingsError
from deep_agents_demo.providers.chat import BEFORE_ATTEMPT
from deep_agents_demo.providers.retry import with_retries

RETRYABLE = (openai.RateLimitError, openai.InternalServerError,
             openai.APIConnectionError, openai.APITimeoutError)
# EmbeddingGemma's own labels for a search and for a stored text (its config_sentence_transformers.json).
LABELS = {"query": "task: search result | query: ", "passage": "title: none | text: "}
MAX_WAIT = 120  # seconds: the longest single wait, Retry-After included


def error_text(error: Exception) -> str:
    """The error's text with the server's reason: the OpenAI client only puts it there when the
    reply has OpenAI's own shape. It is the server's text: redact it before showing it."""
    text = str(error)
    if not isinstance(error, openai.APIStatusError):
        return text
    reason = error.body
    if isinstance(reason, dict):
        reason = next((reason[k] for k in ("error", "detail", "message") if isinstance(reason.get(k), str)), reason)
    if not reason:
        return f"{text}, with no reason given"
    if not isinstance(reason, str):
        if " - " in text:  # the client already found the message
            return text
        reason = json.dumps(reason, ensure_ascii=False)
    reason = " ".join(reason.split())
    return text if reason in text else f"{text} - {reason}"


class CompatibleEmbeddings(Embeddings):
    def __init__(self, model, api_key, base_url, provider="auto", client=None,
                 rate_limiter=None, max_retries=6, sleep=time.sleep, batch_size=16, notify=None,
                 timeout=None):
        self.model = model
        self.nvidia = provider == "nvidia" or (
            provider == "auto" and urlparse(base_url).hostname == "integrate.api.nvidia.com"
        )
        if provider not in {"auto", "nvidia", "openai", "local"}:
            raise SettingsError("EMBEDDING_PROVIDER must be auto, nvidia, openai or local")
        self.labels = LABELS if provider == "local" else {}
        # Retries are handled here (with longer waits), not by the OpenAI client.
        if client is None and not api_key:  # the OpenAI client would send OPENAI_API_KEY to this URL
            raise SettingsError("Set EMBEDDING_API_KEY: the embeddings have no key.")
        limits = {} if timeout is None else {"timeout": timeout}
        self.client = client or OpenAI(api_key=api_key, base_url=base_url, max_retries=0, **limits)
        self.rate_limiter, self.max_retries, self.sleep = rate_limiter, max_retries, sleep
        self.notify = notify or (lambda message: None)  # retry warnings; the UI decides where
        # Shrinks when the server rejects a batch, so later batches start at a size that works.
        self.batch_size = max(1, int(batch_size))

    @classmethod
    def from_settings(cls, settings, rate_limiter=None, notify=None, timeout=None):
        """Build from ``config.EmbeddingSettings``; ``timeout`` is the seconds one request may take."""
        client = None
        if settings.provider == "local":
            rate_limiter = None  # the limit is for the providers' requests
            if settings.model_file:
                from deep_agents_demo.providers.llama_server import local_server
                client = local_server(settings, timeout)
        return cls(settings.model, settings.api_key, settings.base_url, settings.provider, client=client,
                   rate_limiter=rate_limiter, batch_size=settings.batch_size, notify=notify, timeout=timeout)

    def _create(self, retry_server_errors=True, **kwargs):
        """One request, with backoff on rate limits and transient failures.

        With ``retry_server_errors=False`` a 500 is raised at once, so the caller
        can split the batch instead of resending a request the server rejects.
        """
        def retryable(error):
            return isinstance(error, RETRYABLE) and not (
                not retry_server_errors and isinstance(error, openai.InternalServerError))

        # 2, 4, 8, 16, 32, 60 s (+ jitter): the later waits outlast a 1-minute window.
        return with_retries(lambda: self.client.embeddings.create(**kwargs), retryable=retryable,
                            max_retries=self.max_retries, sleep=self.sleep, notify=self.notify,
                            limiter=self.rate_limiter, label="Embedding request", max_wait=MAX_WAIT,
                            before_attempt=BEFORE_ATTEMPT.get())

    def _embed_batch(self, batch, mode):
        """Embed one batch. NVIDIA's endpoint can fail some multi-text requests
        with a 500 every time while each text works alone, so a failing batch is
        split in half (down to single texts) instead of being resent unchanged."""
        if len(batch) > self.batch_size:
            # A smaller size was learned while splitting: don't resend sizes known to fail.
            return [vector for start in range(0, len(batch), self.batch_size)
                    for vector in self._embed_batch(batch[start:start + self.batch_size], mode)]
        kwargs = {"model": self.model, "input": batch, "encoding_format": "float"}
        if self.nvidia:
            kwargs["extra_body"] = {"input_type": mode, "truncate": "NONE"}
        try:
            response = self._create(retry_server_errors=len(batch) == 1, **kwargs)
        except openai.InternalServerError:
            if len(batch) == 1:
                raise
            middle = len(batch) // 2
            self.batch_size = min(self.batch_size, middle)
            self.notify(f"Embedding batch of {len(batch)} failed with a server error; "
                  f"retrying as {middle} + {len(batch) - middle}.")
            return self._embed_batch(batch[:middle], mode) + self._embed_batch(batch[middle:], mode)
        rows = sorted(response.data, key=lambda row: row.index)
        if [r.index for r in rows] != list(range(len(batch))):
            raise ValueError("Embedding response has missing or duplicated entries")
        return [row.embedding for row in rows]

    def _embed(self, texts, mode):
        if any(not isinstance(t, str) for t in texts):
            raise TypeError("Embedding input must contain strings")
        texts = [self.labels.get(mode, "") + text for text in texts]
        vectors, start = [], 0
        while start < len(texts):
            batch = texts[start:start + self.batch_size]
            vectors.extend(self._embed_batch(batch, mode))
            start += len(batch)
        return vectors

    def start(self) -> None:
        """Get a local model loading, without waiting for it. Nothing to do for a remote one."""
        if hasattr(self.client, "start"):
            self.client.start()

    def close(self) -> None:
        self.client.close()

    def embed_documents(self, texts):
        return self._embed(texts, "passage")

    def embed_query(self, text):
        return self._embed([text], "query")[0]


class Mem0EmbeddingAdapter:
    """Adapter for the embedding_model interface in locked Mem0 2.2.1."""
    def __init__(self, embeddings, dimensions, problem=None):
        self.embeddings = embeddings
        self.problem = problem  # why the saved vectors can't be used with this model, or None
        self.dimensions = dimensions

    def embed_batch(self, texts, memory_action=None):
        if self.problem:
            raise ValueError(self.problem)
        mode = "query" if memory_action == "search" else "passage"
        vectors = self.embeddings._embed(list(texts), mode)
        if any(len(v) != self.dimensions for v in vectors):
            raise ValueError("Returned embedding width differs from EMBEDDING_DIMENSIONS. "
                             "Correct the setting and migrate/recreate the memory vector index.")
        return vectors

    def embed(self, text, memory_action=None):
        return self.embed_batch([text], memory_action)[0]
