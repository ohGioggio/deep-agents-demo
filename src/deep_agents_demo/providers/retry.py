"""One retry policy for the HTTP calls the app makes itself (embeddings, decision models).

Chat has its own (the OpenAI client retries inside one call). This one waits what the server
asks (``Retry-After``; 0 means at once) or 2, 4, 8 ... seconds, plus jitter, never longer than ``max_wait``, and
gives up after ``max_retries`` by raising the last error. Each attempt first takes a request
from the shared limiter and then runs ``before_attempt``, which may raise to stop the retries;
it also runs during the waits, so a stop does not sit out a long one.

The backoff base stops at ``BACKOFF_CAP`` (a minute) before jitter. ``max_wait`` is an optional
cap on the whole wait, Retry-After included (``None``: the server's word is honoured in full).
"""
import random
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

BACKOFF_CAP = 60.0  # seconds: the longest backoff step before jitter
STOP_SLICE = 0.1    # seconds: with a ``before_attempt``, a wait is slept in steps no longer than this


def retry_after(headers) -> float | None:
    """Seconds from a Retry-After header, if the server sent one (a date is not understood)."""
    value = headers.get("retry-after") if headers is not None else None
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def _wait(delay: float, sleep: Callable[[float], None], check: Callable[[], None] | None) -> None:
    """``sleep(delay)``; with a ``check``, in short steps with a check before each."""
    if check is None:
        sleep(delay)
        return
    while delay > 0:
        check()
        sleep(min(delay, STOP_SLICE))
        delay -= STOP_SLICE


def with_retries(attempt: Callable[[], T], *, retryable: Callable[[Exception], bool], max_retries: int,
                 sleep: Callable[[float], None], notify: Callable[[str], None], limiter, label: str,
                 max_wait: float | None, before_attempt: Callable[[], None] | None = None,
                 describe: Callable[[Exception], str] | None = None) -> T:
    """Call ``attempt()``; on an error ``retryable`` accepts, wait and call it again.

    The wait comes from the error's ``response.headers`` when it has them. ``notify`` receives
    a line before each wait; ``describe`` names the cause in it (default: a guess at a rate limit)."""
    for number in range(max_retries + 1):
        if limiter is not None:
            limiter.acquire(blocking=True)
        if before_attempt is not None:
            before_attempt()
        try:
            return attempt()
        except Exception as error:
            if number == max_retries or not retryable(error):
                raise
            headers = getattr(getattr(error, "response", None), "headers", None)
            asked = retry_after(headers)  # 0 is an answer ("now"), not a missing header
            delay = (min(BACKOFF_CAP, 2.0 ** (number + 1)) if asked is None else asked) + random.uniform(0, 1)
            if max_wait is not None:
                delay = min(max_wait, delay)
            cause = (f"({describe(error)})" if describe else f"({type(error).__name__}); probably a rate limit")
            notice = f"{label} failed {cause}. Retrying in {delay:.0f}s ({number + 1}/{max_retries})."
        notify(notice)
        # outside the except: a stop raised while waiting must not carry the failed request along
        _wait(delay, sleep, before_attempt)
    raise AssertionError("max_retries must be 0 or more")  # the last attempt returns or raises
