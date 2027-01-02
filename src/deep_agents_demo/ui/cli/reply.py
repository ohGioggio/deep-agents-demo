"""Ctrl+C stops a chat reply: the one place where a press during a reply is handled.

``Replies.run_reply`` runs the reply's turn on a worker thread of its own. The main thread waits
for the worker's requests and its end in 0.1 s slices, under a SIGINT handler that only records a
press, so a press never raises in the middle of the reply's drawing, a library call or a renderer.

Everything that needs the user still runs on the main thread, as before: the worker's approvals
and runners (plans, rooms, swarms) are proxies that post a request and wait for the main thread
to run the real one, with the previous Ctrl+C handling (an approval prompt rejects, a runner
pauses then stops).

A press while the main thread waits stops the reply: its stop event is set (the worker and
everything it runs start nothing new, ``core.turns.STOP``), its events are closed (nothing of it
reaches the recorder or the screen afterwards), the view settles, a message says so, and
``ReplyStopped`` ends the turn, which the run store saves as interrupted. A model call or tool
already running finishes in the background; ``finish`` waits for it before the next line.
"""
import contextvars
import queue
import signal
import threading
import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from deep_agents_demo.core.turns import STOP, stop_requested
from deep_agents_demo.providers.chat import BEFORE_ATTEMPT

STOPPED = "Reply stopped. Send a message to continue, or Ctrl+C again at the prompt to quit."
FINISHING = "Finishing the stopped reply… {seconds} s (Ctrl+C to quit)"
SLICE = 0.1  # the main thread never blocks longer than this at a time


class ReplyStopped(KeyboardInterrupt):
    """The user stopped the reply (a KeyboardInterrupt, so the run store saves the turn as
    interrupted and no ``except Exception`` on the way swallows it)."""


def _raise_if_stopped(*_args) -> None:
    if stop_requested():
        raise ReplyStopped()


class _StopOnToken(BaseCallbackHandler):
    """Ends a model call of a stopped reply at its next token, so nothing the user didn't see is
    saved (in the reply's config: its subagents' calls inherit it)."""
    raise_error = True

    def on_llm_new_token(self, token, **kwargs) -> None:
        _raise_if_stopped()


class _ClosableSink:
    """The reply's events. Each is checked and forwarded under one lock, and ``close`` takes that
    lock: once it returns, nothing of this reply reaches the sink, not even an emit that was in
    progress (``close`` waited for it)."""

    def __init__(self, sink):
        self.sink = sink
        self._lock = threading.Lock()
        self._closed = False

    def emit(self, event) -> None:
        with self._lock:
            if not self._closed:
                self.sink.emit(event)

    def close(self) -> None:
        while not self._lock.acquire(timeout=SLICE):  # in slices: never one long blocking wait
            pass
        try:
            self._closed = True
        finally:
            self._lock.release()


class _Request:
    """A call the worker asks the main thread to make; answered once."""

    def __init__(self, fn, args, kwargs):
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._outcome: tuple[str, Any] | None = None  # ("value", v) | ("error", e) | ("stopped", None)

    def answer(self, kind, value=None) -> None:
        with self._lock:
            if self._outcome is None:
                self._outcome = (kind, value)
                self._done.set()

    def result(self):
        self._done.wait()  # the main thread, or the stop, always answers
        assert self._outcome is not None  # set before the event
        kind, value = self._outcome
        if kind == "stopped":
            raise ReplyStopped()
        if kind == "error":
            raise value
        return value


class _End:
    def __init__(self, outcome):
        self.outcome = outcome  # None, or the exception the turn ended with


class _Requests:
    """What the worker asks the main thread, and how its turn ended, on one queue (``inbox``)."""

    def __init__(self):
        self.inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()  # the stop takes it too
        self._stopped = False
        self._open: list[_Request] = []  # posted and not answered yet

    def proxy(self, fn):
        """``fn`` as the worker calls it: run by the main thread. Called on the main thread it
        runs directly (it would otherwise wait for itself); for a stopped reply it raises
        ReplyStopped at once, without posting."""
        def call(*args, **kwargs):
            if threading.current_thread() is threading.main_thread():
                return fn(*args, **kwargs)
            request = _Request(fn, args, kwargs)
            with self._lock:
                if self._stopped:
                    raise ReplyStopped()
                self._open.append(request)
                self.inbox.put(request)
            return request.result()
        return call

    def answer(self, request, kind, value=None) -> None:
        with self._lock:
            if request in self._open:
                self._open.remove(request)
        request.answer(kind, value)

    def stop(self) -> None:
        """No request of this reply runs any more: the open ones (posted, or taken and not
        answered) are answered "stopped", later ones at once."""
        with self._lock:
            self._stopped = True
            pending, self._open = self._open, []
        for request in pending:
            request.answer("stopped")

    def end(self, outcome) -> None:
        self.inbox.put(_End(outcome))


class _Stop(Exception):
    """A press handled by the main thread: run the stop path."""


class Replies:
    """The chat's replies. ``run_reply`` runs one on a worker thread; ``finish`` waits for a
    stopped one that is still finishing; ``close`` joins it briefly on quit.

    ``say`` prints the stop message; ``view`` (the renderer) shows the stop hint, settles on a
    stop (``stop_reply``) and accepts the next reply (``ready``); ``show`` writes the "Finishing…"
    progress (carriage returns included)."""

    def __init__(self, say, view=None, show=None):
        self.say, self.view = say, view
        self.show = show or (lambda text: print(text, end="", flush=True))
        self.leftover: threading.Thread | None = None  # a stopped reply's worker, maybe still running

    def run_reply(self, turn, config, *, approver, runners=None, sink) -> None:
        """Run ``turn(config, approver=, runners=, sink=, should_stop=)`` on a worker thread and
        wait for it. Its approvals and runners run here (proxied). Ctrl+C meanwhile stops it:
        ReplyStopped. Its own exception is raised here, with its traceback."""
        stop = threading.Event()
        requests = _Requests()
        events = _ClosableSink(sink)
        proxied_approver = _Approver(requests.proxy(approver.decide))
        proxied_runners = {kind: requests.proxy(run) for kind, run in (runners or {}).items()}
        callbacks = config.get("callbacks") or []
        reply_config = {**config, "callbacks": [*callbacks, _StopOnToken()]}

        def work():
            outcome = None
            try:
                turn(reply_config, approver=proxied_approver, runners=proxied_runners, sink=events,
                     should_stop=stop.is_set)
            except BaseException as error:  # SystemExit too: the main thread must hear of it
                outcome = error
            requests.end(outcome)

        # The worker runs in a copy of this context (the turn's usage tally, providers/usage.py),
        # with the reply's stop event and retry check set in that copy only.
        context = contextvars.copy_context()
        context.run(STOP.set, stop)
        context.run(BEFORE_ATTEMPT.set, _raise_if_stopped)
        worker = threading.Thread(target=context.run, args=(work,), name="dad-reply", daemon=True)

        pressed = threading.Event()

        def on_press(_signum, _frame):  # only records: never raises in the main thread's work
            pressed.set()
        previous = signal.getsignal(signal.SIGINT)
        if previous is None:  # not installed from Python: the default
            previous = signal.default_int_handler
        if self.view is not None:
            self.view.stop_hint()
        signal.signal(signal.SIGINT, on_press)
        try:
            worker.start()
            while True:
                try:
                    if pressed.is_set():
                        raise _Stop
                    item = self._next(requests, worker)
                    if pressed.is_set():
                        raise _Stop  # a press with a request: the request is answered "stopped"
                    if item is None:
                        continue
                    if isinstance(item, _End):
                        if item.outcome is not None:
                            raise item.outcome
                        return
                    self._serve(requests, item, previous, on_press)
                except _Stop:
                    signal.signal(signal.SIGINT, on_press)
                    self._stop(stop, requests, events, worker)
        finally:
            requests.stop()  # nothing the worker asks from now on waits for an answer
            signal.signal(signal.SIGINT, previous)

    @staticmethod
    def _next(requests, worker):
        """The worker's next request or its end, or None after one slice of waiting. A worker that
        died without posting its end is an error here, never a wait without end."""
        try:
            return requests.inbox.get(timeout=SLICE)
        except queue.Empty:
            if worker.is_alive():
                return None
        try:
            return requests.inbox.get_nowait()
        except queue.Empty:
            raise RuntimeError("The reply ended without a result: its worker thread died.") from None

    @staticmethod
    def _serve(requests, request, previous, on_press) -> None:
        """Run a request with the previous Ctrl+C handling (an approval prompt rejects, a runner
        pauses or stops). A KeyboardInterrupt that still escapes it is a stop."""
        try:
            signal.signal(signal.SIGINT, previous)
            try:
                value = request.fn(*request.args, **request.kwargs)
            finally:
                signal.signal(signal.SIGINT, on_press)
        except KeyboardInterrupt:
            requests.answer(request, "stopped")
            raise _Stop from None
        except BaseException as error:
            requests.answer(request, "error", error)
        else:
            requests.answer(request, "value", value)

    def _stop(self, stop, requests, events, worker) -> None:
        stop.set()                 # the worker and what it runs start nothing new
        requests.stop()            # no request of this reply runs here
        events.close()             # after this, nothing of the reply reaches the recorder or the screen
        if self.view is not None:
            self.view.stop_reply()  # settle what is on screen
            self.view.ready()       # and accept the next reply
        self.say(STOPPED)
        self.leftover = worker
        raise ReplyStopped()

    def finish(self) -> None:
        """Wait for a stopped reply still finishing (a running tool or model call), showing how
        long; nothing new may touch its chat meanwhile. Ctrl+C here raises KeyboardInterrupt
        (quit)."""
        worker, self.leftover = self.leftover, None
        if worker is None or not worker.is_alive():
            return
        started, shown = time.monotonic(), None
        try:
            while worker.is_alive():
                seconds = int(time.monotonic() - started)
                if seconds != shown:
                    self.show("\r" + FINISHING.format(seconds=seconds))
                    shown = seconds
                worker.join(SLICE)
        except KeyboardInterrupt:
            self.leftover = worker  # still running: close() joins it briefly
            raise
        finally:
            self.show("\n")

    def close(self, timeout: float = 1.0) -> None:
        """On quit: give a stopped reply still running up to ``timeout`` seconds, then go on."""
        worker, self.leftover = self.leftover, None
        deadline = time.monotonic() + timeout
        while worker is not None and worker.is_alive() and time.monotonic() < deadline:
            worker.join(SLICE)


class _Approver:
    """The approver the worker sees: its ``decide`` runs on the main thread."""

    def __init__(self, decide):
        self.decide = decide
