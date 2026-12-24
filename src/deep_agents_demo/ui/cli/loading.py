"""The agent loads on a background thread while the user types the first line (v0.9.5).

``Loader`` runs one load (the heavy imports, ``Resources.open`` and ``build_runtime``) on a thread
of its own and owns what it opens until the main thread takes it: on an error, or when the user
quit first (``cancel``), it closes that itself. One lock decides who closes it, so there is no
moment in which nobody would.

``Notices`` is the ``say``/``warn`` the load is given. Until the first line is handed over it
queues, so nothing is printed in the middle of the prompt; ``release`` prints the queue on the
main thread and from then on it passes through at once, as before (the sandbox's "Connected to …",
a failed agent rebuild and embedding retries call it later, from reply threads).

``wait`` is the main thread's wait for the loader before it acts on the first line: in 0.1 s
slices, with a "Loading… N s" line once it takes longer than 0.3 s, under ``presses_recorded``,
a SIGINT handler that only records a press (a press there quits).
"""
import math
import signal
import sys
import threading
import time
from contextlib import ExitStack

from deep_agents_demo.ui.cli.visible import visible

SLICE = 0.1  # the main thread never blocks longer than this at a time
SHOW_AFTER = 0.3  # a shorter wait shows nothing
LOADING = "Loading… {seconds} s"
QDRANT_LOCK = "already accessed by another instance of Qdrant client"


class Cancelled(Exception):
    """The user quit while loading: the load stops, and it is no error."""


def _shown(message) -> str:
    """A load notice can name files (a skill or agent file that was skipped): strict."""
    return visible(message, strict=True)


class Notices:
    """``say`` (stdout) and ``warn`` (stderr): queued until ``release``, then printed at once."""

    def __init__(self):
        self._lock = threading.Lock()
        self._queue: list[tuple[bool, tuple, dict]] = []
        self._passing = False

    def say(self, *args, **kwargs) -> None:
        with self._lock:
            if not self._passing:
                self._queue.append((False, args, kwargs))
                return
        print(*map(_shown, args), **kwargs)

    def warn(self, message) -> None:
        with self._lock:
            if not self._passing:
                self._queue.append((True, (message,), {}))
                return
        print(_shown(message), file=sys.stderr)

    def release(self) -> None:
        """On the main thread, when the first line is handed over: print what was queued and
        pass everything through from now on."""
        with self._lock:
            queued, self._queue = self._queue, []
            self._passing = True
        for to_stderr, args, kwargs in queued:
            if to_stderr:
                print(*map(_shown, args), file=sys.stderr)
            else:
                print(*map(_shown, args), **kwargs)


class Loader:
    """Runs ``load(stack, cancelled)`` on a daemon thread. ``load`` enters what it opens into
    ``stack`` and returns the value to hand over; it may raise ``Cancelled`` once ``cancelled()``.

    ``ready`` is set when it ended; then ``error`` is its exception, or ``take()`` hands over
    ``(stack, value)``, which the caller closes from then on. ``shutdown`` (on quit, and always at
    the end) sets ``cancel``, closes a result nobody took and joins the thread for up to 1 s."""

    def __init__(self, load):
        self.load = load
        self.ready = threading.Event()
        self.cancel = threading.Event()
        self.result = None  # (stack, value), until taken
        self.error: BaseException | None = None
        self.started = time.monotonic()
        self._lock = threading.Lock()  # decides who closes the stack: the loader, or the taker
        self._shut = False
        self.thread = threading.Thread(target=self._run, name="dad-loader", daemon=True)

    def start(self) -> "Loader":
        self.started = time.monotonic()
        self.thread.start()
        return self

    def _run(self) -> None:
        stack = ExitStack()
        try:
            try:
                value = self.load(stack, self.cancel.is_set)
            except Cancelled:
                _close(stack)
                return
            except BaseException as error:  # kept, and raised on the main thread at the next line
                _close(stack)  # the loader owns what it opened: it closes it itself
                self.error = error
                return
            with self._lock:
                handed = not self.cancel.is_set()
                if handed:
                    self.result = (stack, value)
            if not handed:  # the user quit meanwhile: nobody will take it
                _close(stack)
        finally:
            self.ready.set()  # always: the main thread never waits for a loader that is gone

    def take(self):
        """The loaded ``(stack, value)``, now owned by the caller (None if there is none)."""
        with self._lock:
            result, self.result = self.result, None
        return result

    def shutdown(self, timeout: float = 1.0) -> None:
        """No result is handed over from now on; one handed over but not taken is closed here, and
        the thread gets up to ``timeout`` seconds to finish (it closes its own on the way)."""
        with self._lock:
            if self._shut:
                return
            self._shut = True
            self.cancel.set()
            result, self.result = self.result, None
        if result is not None:
            result[0].close()
        deadline = time.monotonic() + timeout
        while self.thread.is_alive() and time.monotonic() < deadline:
            self.thread.join(SLICE)

    def wait(self, pressed: threading.Event, show=None) -> bool:
        """Wait for the load in slices, showing "Loading… N s" once it takes over 0.3 s. Returns
        False when ``pressed`` (Ctrl+C, see ``presses_recorded``) is set meanwhile: the caller
        quits."""
        show = show or (lambda text: print(text, end="", flush=True))
        began, shown = time.monotonic(), None
        try:
            while not self.ready.wait(SLICE):
                if pressed.is_set():
                    return False
                if time.monotonic() - began > SHOW_AFTER:
                    seconds = max(1, math.ceil(time.monotonic() - self.started))
                    if seconds != shown:
                        show("\r" + LOADING.format(seconds=seconds))
                        shown = seconds
        finally:
            if shown is not None:
                show("\n")
        return not pressed.is_set()


class presses_recorded:
    """A SIGINT handler that only records a press, and the previous one back on exit. Off the main
    thread (where signal.signal can't be called) it records nothing."""

    def __enter__(self):
        self.pressed = threading.Event()
        self.previous = None
        if threading.current_thread() is threading.main_thread():
            self.previous = signal.getsignal(signal.SIGINT)
            if self.previous is None:  # not installed from Python: the default
                self.previous = signal.default_int_handler
            signal.signal(signal.SIGINT, lambda _signum, _frame: self.pressed.set())
        return self.pressed

    def __exit__(self, *exc):
        if self.previous is not None:
            signal.signal(signal.SIGINT, self.previous)
        return False


def _close(stack: ExitStack) -> None:
    """The loader closes what it opened; a failure to close is not raised on its thread (the load's
    own error, if any, is the one the user hears of)."""
    try:
        stack.close()
    except BaseException:  # noqa: BLE001 - nothing on this thread could report it
        pass


def start_problem(error: BaseException) -> str:
    """The one-line reason for "Couldn't start: …"."""
    text = str(error)
    if isinstance(error, RuntimeError) and QDRANT_LOCK in text:
        return "the document index is in use by another copy of the app"
    first = text.strip().splitlines()[0] if text.strip() else ""
    return first or type(error).__name__
