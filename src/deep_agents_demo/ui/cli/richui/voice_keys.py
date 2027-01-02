"""Dictation in the input box: its keys, the grey text while speaking and the line in the frame."""
from __future__ import annotations

import time

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.utils import get_cwidth

from deep_agents_demo.features.voice.dictation import READY, RECORDING, STARTING, Dictation

FRAME = 6         # cells of the lower edge around its text
HEARD_ROWS = 3    # of grey text, the newest words
ALT = 0.1         # seconds: Alt+Enter arrives as Esc and Enter together
HINT_COLUMNS = 60  # a narrower terminal doesn't show the keys at rest


def voice_keys(dictation: Dictation, buffer: Buffer) -> KeyBindings:
    """F2 speaks and stops, F3 changes the language; Esc drops a recording, and Enter waits for its end."""
    keys = KeyBindings()
    busy = Condition(lambda: dictation.busy)
    dropped = [float("-inf")]  # when Esc last dropped a recording
    unsent = Condition(lambda: dictation.busy or time.monotonic() - dropped[0] < ALT)

    @keys.add("f2")
    def _(event):
        app = event.app

        def deliver(text, wanted) -> None:  # on the dictation's thread
            _on_box(app, lambda: put(buffer, text) if wanted() else None)
        dictation.press(deliver)

    @keys.add("f3")
    def _(event):
        dictation.switch()

    @keys.add("escape", filter=busy, eager=True)
    def _(event):
        dictation.cancel()
        dropped[0] = time.monotonic()

    @keys.add("enter", filter=unsent)
    @keys.add("c-o", filter=unsent)  # the line editor's "send and get the next one"
    def _(event):
        pass  # half a message is never sent

    return keys


def _on_box(app: Application, action) -> None:
    """Run ``action`` on the box's thread; nothing once the box is gone."""
    loop = app.loop
    if loop is not None and app.is_running:
        try:
            loop.call_soon_threadsafe(action)
        except RuntimeError:  # closed between the two lines
            pass


def watch(dictation: Dictation, app: Application) -> None:
    """Draw the box again when the dictation changes; the next key clears its last message."""
    dictation.changed = lambda: _on_box(app, app.invalidate)
    app.key_processor.before_key_press += lambda _sender: dictation.clear_message()


def put(buffer: Buffer, text: str) -> None:
    """Type ``text`` at the cursor. It never starts a command: only a typed "/" does."""
    before, after = buffer.document.text_before_cursor, buffer.document.text_after_cursor
    if not before.strip():
        text = text.lstrip("/ ")
    if text:
        lead = " " if before and not before[-1].isspace() else ""
        tail = " " if after and not after[0].isspace() else ""
        buffer.insert_text(lead + text + tail)


def status(dictation: Dictation | None, columns: int) -> str:
    """The text in the frame's lower edge, "" for none."""
    if dictation is None:
        return ""
    language = dictation.language.upper()
    if dictation.state == READY:
        if dictation.message:
            return "" if _long_message(dictation, columns) else dictation.message
        return f"F2 speak · {language} · F3 language" if dictation.installed and columns >= HINT_COLUMNS else ""
    if dictation.state == STARTING:
        return "starting… · Esc cancel"
    if dictation.state == RECORDING:
        minutes, seconds = divmod(int(dictation.seconds), 60)
        return f"● {minutes}:{seconds:02} · {language} · F2 stop · Esc cancel"
    return "writing… · Esc cancel"


def above(dictation: Dictation | None, columns: int) -> list[str]:
    """The grey rows above the line: what is heard so far, or a message too long for the frame."""
    if dictation is None:
        return []
    return heard_rows(dictation.heard if dictation.busy else _long_message(dictation, columns), columns - 4)


def _long_message(dictation: Dictation, columns: int) -> str:
    return dictation.message if get_cwidth(dictation.message) > columns - FRAME else ""


def heard_rows(text: str, width: int) -> list[str]:
    """``text`` in rows of ``width`` cells, the last ones only."""
    rows = [""]
    for word in text.split():
        while get_cwidth(word) > width > 0:  # longer than a row: cut
            part = ""
            while word and get_cwidth(part + word[0]) <= width:
                part, word = part + word[0], word[1:]
            if not part:  # a wide character in a one-cell row
                return []
            rows += [part]
        if not rows[-1] or get_cwidth(rows[-1]) + 1 + get_cwidth(word) > width:
            rows.append(word)
        else:
            rows[-1] += f" {word}"
    return [row for row in rows if row][-HEARD_ROWS:]
