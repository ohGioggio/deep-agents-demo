"""One dictation at a time: its state, its thread and its text. No terminal code: the input box draws
what it finds here (ui/cli/richui/voice_keys.py)."""
from __future__ import annotations

import importlib.util
import threading
import time
import unicodedata
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from deep_agents_demo.config import VOICE_LANGUAGES as LANGUAGES
from deep_agents_demo.features.voice import VoiceError
from deep_agents_demo.features.voice.download import SETUP, missing, read
from deep_agents_demo.features.voice.engine import SECOND, Engine
from deep_agents_demo.features.voice.microphone import Recorder

LIMIT = 120.0   # seconds: then a recording stops by itself
BEHIND = 3.0    # seconds of sound waiting: then the text comes at the end only
CATCH_UP = 1.0  # seconds of sound that may still wait at F2; with more, the whole recording is quicker
SILENT = 3.0    # seconds without any sound data: the microphone is gone
STEP = 0.1
INSTALL = "uv sync --locked --extra voice"

READY, STARTING, RECORDING, WRITING = "ready", "starting", "recording", "writing"


def installed() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("wasmtime", "sounddevice"))


def clean(text: str) -> str:
    """One line with no control or hidden character: what is heard is typed, never obeyed."""
    shown = "".join(" " if c.isspace() else c for c in text if c.isspace() or unicodedata.category(c)[0] != "C")
    return " ".join(shown.split())


class _Take:
    """One press of F2 and what became of it."""

    def __init__(self, language: str, deliver: Callable[[str, Callable[[], bool]], None], recorder: Any):
        self.language, self.deliver, self.recorder = language, deliver, recorder
        self.stop, self.cancelled = threading.Event(), threading.Event()
        self.thread: threading.Thread | None = None


class Dictation:
    """``changed`` is called (on any thread) when something to draw changed. Its methods are for one
    thread, the box's."""

    def __init__(self, folder: Path, language: str = "en", engine: Callable[[], Any] | None = None,
                 recorder: Callable[[], Any] = Recorder, is_installed: Callable[[], bool] = installed):
        self.language = language
        self.state, self.message, self.heard = READY, "", ""
        self.seconds = 0.0
        self.changed: Callable[[], None] = lambda: None
        self._folder, self._recorder = folder, recorder
        self._make_engine = engine or self._load
        self._needs_files = engine is None
        self._engine: Any = None
        self._engine_lock = threading.Lock()
        self._lock = threading.Lock()  # the state below and _take change together
        self._take: _Take | None = None
        self.installed = is_installed()

    @property
    def busy(self) -> bool:
        return self.state != READY

    # ---- keys ----
    def press(self, deliver: Callable[[str, Callable[[], bool]], None]) -> None:
        """F2: start, or stop and write. ``deliver`` gets the text on the dictation's thread, and a
        function that says whether it is still wanted when the box's thread puts it in."""
        with self._lock:
            if self._take is not None:
                if self.state != WRITING:
                    self.state = WRITING
                    self._take.recorder.mute()  # what is said after F2 is not written
                    self._take.stop.set()
                return
            self.message = self._problem()
            if self.message:
                return
            take = self._take = _Take(self.language, deliver, self._recorder())
            self.state, self.heard, self.seconds = STARTING, "", 0.0
        take.thread = threading.Thread(target=self._run, args=(take,), name="dictation", daemon=True)
        take.thread.start()

    def _problem(self) -> str:
        if not self.installed:
            return f"voice is not installed: {INSTALL}"
        if self._needs_files and self._engine is None and missing(self._folder):
            return f"the voice files are missing: {SETUP}"
        return ""

    def switch(self) -> None:
        """F3: the other language, between recordings."""
        if not self.busy:
            self.language = LANGUAGES[(LANGUAGES.index(self.language) + 1) % len(LANGUAGES)]
            self.message = ""

    def cancel(self, wait: float = 0.0) -> None:
        """Esc, or the box closes: nothing of this recording is written any more."""
        with self._lock:
            take, self._take = self._take, None
            self.state, self.heard, self.message = READY, "", ""
        if take is not None:
            take.recorder.mute()
            take.cancelled.set()
            take.stop.set()
            if take.thread is not None and wait:
                take.thread.join(wait)  # the microphone closes before anything else happens

    def clear_message(self) -> None:
        self.message = ""

    # ---- the dictation's thread ----
    def _load(self) -> Engine:
        code, detector, pack = read(self._folder)
        return Engine(code, detector, pack)

    def _ready_engine(self) -> Any:
        with self._engine_lock:
            if self._engine is None:
                self._engine = self._make_engine()
            return self._engine

    def _show(self, take: _Take, **values) -> None:
        """Change what is drawn, unless this recording was cancelled meanwhile."""
        with self._lock:
            different = self._take is take and any(getattr(self, name) != value for name, value in values.items())
            if different:
                for name, value in values.items():
                    setattr(self, name, value)
        if different:
            self.changed()

    def _end(self, take: _Take, message: str = "") -> None:
        with self._lock:
            ours = self._take is take
            if ours:
                self.state, self.heard, self.message, self._take = READY, "", message, None
        if ours:
            self.changed()

    def _run(self, take: _Take) -> None:
        recorder = take.recorder
        live = None
        try:
            try:
                recorder.start()
                with self._lock:
                    if self._take is take and self.state == STARTING:
                        self.state = RECORDING
                self.changed()
                sound, live, note = self._listen(take, recorder)
            finally:
                recorder.stop()
            if take.cancelled.is_set():
                return
            self._show(take, state=WRITING)
            text = ""
            if live is not None:
                text = live.finish()
            elif sound:
                text = self._ready_engine().transcribe(sound, take.language, lambda: not take.cancelled.is_set())
            text = clean(text)
            if text and not take.cancelled.is_set():
                take.deliver(text, lambda: not take.cancelled.is_set())
            if not text and not note:
                note = (f"nothing heard (listening for {take.language.upper()})" if any(sound) or not sound else
                        "the microphone gives only silence: is the terminal allowed to use it?")
            self._end(take, note)
        except VoiceError as error:
            self._engine = None  # it may be the one that broke: loaded again next time
            self._end(take, clean(str(error)))
        except Exception as error:  # the chat goes on without this recording
            self._engine = None
            self._end(take, f"dictation failed ({type(error).__name__})")
        finally:
            if live is not None:
                try:
                    live.close()
                except VoiceError:
                    self._engine = None

    def _listen(self, take: _Take, recorder: Any) -> tuple[bytes, Any, str]:
        """Until F2, the limit or a lost microphone: (all the sound, the live session or None, a note)."""
        sound = bytearray()
        engine: list[Any] = []
        failed: list[Exception] = []

        def load() -> None:
            try:
                engine.append(self._ready_engine())
            except Exception as error:
                failed.append(error)
        threading.Thread(target=load, name="dictation-load", daemon=True).start()  # recording goes on meanwhile
        live, keeps_up, done, note, last = None, True, 0, "", time.monotonic()
        try:
            while True:
                stopping = take.stop.wait(STEP)
                new = recorder.take()
                sound += new
                if take.cancelled.is_set():
                    break
                if failed:
                    raise failed[0]
                if new:
                    last = time.monotonic()
                elif time.monotonic() - last > SILENT:
                    stopping, note = True, "the microphone stopped"
                if len(sound) >= LIMIT * SECOND:
                    stopping, note = True, f"stopped after {LIMIT / 60:.0f} minutes"
                if stopping:
                    recorder.stop()
                    sound += recorder.take()
                self._show(take, seconds=float(int(len(sound) / SECOND)))
                waiting = (len(sound) - done) / SECOND
                # The whole recording takes about a tenth of its length, live text about half of what waits.
                if stopping and (live is None or waiting > CATCH_UP + len(sound) / SECOND / 10):
                    keeps_up = False
                # A dropped recording may still be ending in the engine: this one goes on listening meanwhile.
                if engine and keeps_up and (live is not None or engine[0].idle()):
                    if live is None:
                        live = engine[0].live(take.language)
                    started = time.monotonic()
                    while done < len(sound) and (stopping or not take.stop.is_set()):
                        piece = bytes(sound[done:done + SECOND // 2])
                        done += len(piece)
                        self._show(take, heard=clean(live.push(piece)))
                        if not stopping and time.monotonic() - started > BEHIND:
                            keeps_up = False  # as long to hear as it took to say: give up on live text
                            break
                if not keeps_up and live is not None:
                    slow, live = live, None
                    slow.close()
                    self._show(take, heard="")
                if stopping:
                    break
        except BaseException:
            if live is not None:
                with suppress(VoiceError):
                    live.close()
            raise
        return bytes(sound), live, note
