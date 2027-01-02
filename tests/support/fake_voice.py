"""A microphone and a recognizer that need no device, no package and no file."""
import threading
import time

from deep_agents_demo.features.voice import VoiceError
from deep_agents_demo.features.voice.dictation import Dictation
from deep_agents_demo.features.voice.engine import SECOND

LOUD = b"\1\2\3\4"


class Microphone:
    """Hands over ``pieces`` of sound (seconds), one each time it is asked, then ``then`` for ever."""

    def __init__(self, pieces=(0.5, 0.5), then=0.01, error=None, sample=LOUD):
        self.pieces, self.then, self.error, self.sample = list(pieces), then, error, sample
        self.open = self.opened = self.total = self.muted = 0

    def start(self):
        if self.error:
            raise self.error
        self.open = self.opened = 1
        self.muted = 0

    def take(self):
        # ``pieces`` were heard before any mute; only ``then`` is still being said
        seconds = 0 if not self.open else self.pieces.pop(0) if self.pieces else 0 if self.muted else self.then
        self.total += seconds
        return self.sample * int(seconds * SECOND / 4)

    def mute(self):
        self.muted = 1

    def stop(self):
        self.open = 0


class Recognizer:
    """Hears ``words``: live, one more with each piece; whole, all of them."""

    def __init__(self, words="ciao a tutti", whole=None, delay=0.0, error=None):
        self.words, self.whole_text, self.delay, self.error = words.split(), whole or words, delay, error
        self.live_open, self.languages, self.whole_calls = 0, [], 0

    def idle(self):
        return True

    def live(self, language):
        self.languages.append(language)
        self.live_open += 1
        self.pushed = 0
        return self

    def push(self, samples):
        if self.error:
            raise self.error
        time.sleep(self.delay)
        self.pushed += 1
        return " ".join(self.words[:self.pushed])

    def finish(self):
        return " ".join(self.words)

    def close(self):
        self.live_open -= 1

    def transcribe(self, samples, language, wanted=None):
        self.languages.append(language)
        self.whole_calls += 1
        return self.whole_text


def dictation(microphone=None, recognizer=None, language="en", **values):
    microphone, recognizer = microphone or Microphone(), recognizer or Recognizer()
    made = Dictation(None, language, engine=lambda: recognizer, recorder=lambda: microphone,
                     is_installed=lambda: True, **values)
    return made, microphone, recognizer


def until(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("it never happened")
        time.sleep(0.005)


__all__ = ["Microphone", "Recognizer", "VoiceError", "dictation", "threading", "until"]
