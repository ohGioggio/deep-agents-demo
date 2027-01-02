"""The microphone, through sounddevice (PortAudio). Sound stays in memory until it is taken."""
from __future__ import annotations

import importlib
import threading
from typing import Any

from deep_agents_demo.features.voice import VoiceError
from deep_agents_demo.features.voice.engine import RATE, SECOND


class Recorder:
    """One recording from the system's default microphone. Start and stop it on the same thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._new: list[bytes] = []
        self._bytes = 0
        self._stream: Any = None
        self._muted = False

    @property
    def seconds(self) -> float:
        return self._bytes / SECOND

    def start(self) -> None:
        try:
            sound: Any = importlib.import_module("sounddevice")
        except ImportError:
            raise VoiceError("the voice extra is not installed") from None
        except OSError:  # Linux: the package has no PortAudio of its own
            raise VoiceError("PortAudio is missing (on Debian or Ubuntu: sudo apt install libportaudio2)") from None
        try:
            if not any(device["max_input_channels"] for device in sound.query_devices()):
                raise VoiceError("no microphone found")
            self._stream = sound.RawInputStream(samplerate=RATE, channels=1, dtype="float32", callback=self._heard)
            self._stream.start()
        except sound.PortAudioError:
            self.stop()
            raise VoiceError("the microphone can't be opened: is it allowed, and free?") from None

    def _heard(self, samples, _frames, _time, _status) -> None:
        if self._muted:
            return
        piece = bytes(samples)  # PortAudio's own buffer: copied before it is used again
        with self._lock:
            self._new.append(piece)
            self._bytes += len(piece)

    def mute(self) -> None:
        """Hear nothing more, from any thread and at once; ``stop`` then closes the device."""
        self._muted = True

    def take(self) -> bytes:
        """What was heard since the last time."""
        with self._lock:
            new, self._new = self._new, []
        return b"".join(new)

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close(ignore_errors=True)
            except Exception:  # unplugged meanwhile: there is nothing left to close
                pass
