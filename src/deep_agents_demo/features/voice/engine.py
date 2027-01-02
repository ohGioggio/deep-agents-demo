"""TinyASR, the speech recognizer, run as WebAssembly: it reaches its own memory and a clock, no file
and no network. Sound is 16,000 samples a second, one channel, 32-bit floats, as bytes."""
from __future__ import annotations

import importlib
import json
import threading
import time
from collections.abc import Callable
from typing import Any

from deep_agents_demo.features.voice import VoiceError

RATE = 16_000
SECOND = RATE * 4  # bytes
_ERROR = 512       # bytes the engine may write a reason in


class _Program:
    """The WebAssembly program: its functions, and bytes in and out of its memory."""

    def __init__(self, code: bytes):
        wasmtime: Any = importlib.import_module("wasmtime")
        engine = wasmtime.Engine()
        self._store = wasmtime.Store(engine)
        module = wasmtime.Module(engine, code)
        asked = [(item.module, item.name) for item in module.imports]
        if asked != [("env", "now")]:  # a clock is all it gets
            raise VoiceError("the speech program asks for more than a clock")
        clock = wasmtime.Func(self._store, wasmtime.FuncType([], [wasmtime.ValType.f64()]), time.perf_counter)
        self._exports = wasmtime.Instance(self._store, module, [clock]).exports(self._store)
        self._memory = self._exports["memory"]

    def call(self, name: str, *arguments) -> Any:
        return self._exports[f"tinyasr_{name}"](self._store, *arguments)

    def write(self, at: int, data: bytes) -> None:
        self._memory.write(self._store, data, at)

    def read(self, at: int) -> bytes:
        """The bytes from ``at`` up to the first zero."""
        found = b""
        while True:
            piece = bytes(self._memory.read(self._store, at, min(at + 4096, self._memory.data_len(self._store))))
            end = piece.find(b"\0")
            if end >= 0 or not piece:
                return found + piece[:max(end, 0)]
            found, at = found + piece, at + len(piece)


def _joined(words: list[dict]) -> str:
    return "".join(("" if at == 0 or word.get("join") else " ") + word["text"] for at, word in enumerate(words))


class Engine:
    """One loaded recognizer. Calls from several threads wait for each other."""

    def __init__(self, code: bytes, detector: bytes, pack: bytes, program: Callable[[bytes], Any] = _Program):
        self._lock = threading.RLock()
        try:
            self._program = program(code)
        except ImportError:
            raise VoiceError("the voice extra is not installed") from None
        except VoiceError:
            raise
        except Exception as error:
            raise VoiceError(f"the speech program can't start ({type(error).__name__})") from None
        self._model = self._create("load", pack, None, detector, None)

    # ---- memory: everything put in is given back ----
    def _call(self, name: str, *arguments) -> Any:
        """One call; ``bytes`` arguments are copied in for its duration (a ``None`` after them is their length)."""
        placed: list[tuple[int, int]] = []
        real: list[Any] = []
        with self._lock:
            try:
                for argument in arguments:
                    if isinstance(argument, bytes):
                        at = self._program.call("alloc", len(argument))
                        placed.append((at, len(argument)))
                        self._program.write(at, argument)
                        real.append(at)
                    else:
                        real.append(placed[-1][1] if argument is None else argument)
                return self._program.call(name, *real)
            except VoiceError:
                raise
            except Exception as error:  # a trap: the program stopped inside the call
                raise VoiceError(f"the speech program failed ({type(error).__name__})") from None
            finally:
                for at, size in placed:
                    try:
                        self._program.call("dealloc", at, size)
                    except Exception:  # after a trap nothing of it is used again
                        break

    def _create(self, name: str, *arguments) -> int:
        """A call that makes something, or writes why it can't."""
        with self._lock:
            reason = self._call("alloc", _ERROR)
            try:
                self._program.write(reason, bytes(_ERROR))
                made = self._call(name, *arguments, reason, _ERROR)
                if not made:
                    why = self._program.read(reason).decode("utf-8", "replace")
                    raise VoiceError(f"the speech program refused: {why or name}")
                return made
            finally:
                self._call("dealloc", reason, _ERROR)

    def _json(self, at: int) -> list[dict]:
        return json.loads(self._program.read(at)) if at else []

    # ---- recognizing ----
    def idle(self) -> bool:
        """Whether a call would start at once, not wait for another thread's."""
        free = self._lock.acquire(blocking=False)
        if free:
            self._lock.release()
        return free

    def transcribe(self, samples: bytes, language: str, wanted: Callable[[], bool] = lambda: True) -> str:
        """The text of a whole recording; it stops early once ``wanted`` says no."""
        words: list[dict] = []
        with self._lock:
            file = self._create("file_new", self._model, language.encode() + b"\0", 0)

            def drain() -> None:
                while wanted() and (at := self._call("file_next", file)):
                    words.extend(self._json(at))
            try:
                for start in range(0, len(samples), 5 * SECOND):
                    if not wanted():
                        break
                    piece = samples[start:start + 5 * SECOND]
                    self._call("file_push", file, piece, len(piece) // 4)
                    drain()
                if wanted():
                    self._call("file_finish", file)
                    drain()
            finally:
                self._call("file_free", file)
        return _joined(words)

    def live(self, language: str) -> Live:
        return Live(self, language)


class Live:
    """One recording, recognized while it is spoken. Every answer is the whole text so far; its last
    words can still change."""

    def __init__(self, engine: Engine, language: str):
        self._engine = engine
        self._said: list[dict] = []
        self._open: list[dict] = []
        # no clock, the default search, low CPU: the same mistakes for half the work
        self._session = engine._create("session_new", engine._model, language.encode() + b"\0", 0, 0, 1)

    def push(self, samples: bytes) -> str:
        return self._heard("session_push", samples, len(samples) // 4)

    def finish(self) -> str:
        return self._heard("session_finish")

    def _heard(self, name: str, *arguments) -> str:
        with self._engine._lock:
            for event in self._engine._json(self._engine._call(name, self._session, *arguments)):
                if event["type"] == "commit":
                    self._said += event["words"]
                    self._open = []
                elif event["type"] == "partial":
                    self._open = event["open"] + event["tail"]
                elif event["type"] == "replace":
                    self._said = event["words"]
        return _joined(self._said + self._open)

    def close(self) -> None:
        session, self._session = self._session, 0
        if session:
            self._engine._call("session_free", session)
