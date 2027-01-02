"""The framed input box with the Codex-style / menu above it (prompt_toolkit, not full screen)."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from prompt_toolkit.application import Application, get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
from prompt_toolkit.layout import (
    BufferControl,
    ConditionalContainer,
    FormattedTextControl,
    HSplit,
    Layout,
    VSplit,
    Window,
)
from prompt_toolkit.layout.processors import Processor, Transformation
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from rich.text import Text

from deep_agents_demo.ui.cli.richui.box_state import FILE_COMMANDS, BoxState
from deep_agents_demo.ui.cli.richui.menu import (
    LABEL_COLUMN,
    MIN_DETAIL,
    MenuItem,
    command_items,
    cut,
    fit_row,
    footer,
    pad,
    window,
)
from deep_agents_demo.ui.cli.richui.voice_keys import heard_rows, status, voice_keys, watch
from deep_agents_demo.ui.cli.visible import masked, one_row, visible

if TYPE_CHECKING:
    from deep_agents_demo.features.voice.dictation import Dictation

STYLE = Style.from_dict({
    "frame": "#6366f1", "box": "#475569", "label": "#ffa657", "ghost": "#4b5563",
    "cmd": "#22d3ee", "arg": "#7d8590", "desc": "#9aa4b2", "match": "#facc15",
    "selected": "bg:#312e81", "selected.desc": "#e0e7ff",
})
TYPING_ROOM = 16  # cells a long chat name leaves for what is typed


def input_prefix_width(label: str) -> int:
    """Terminal cells taken by the box's left edge and the "label › " prompt."""
    return get_cwidth(f"│ {label} › ")


def fitted_label(label: str, columns: int) -> str:
    """``label`` cut with "…" when the box would have no room left to type in."""
    around = input_prefix_width("") + 1  # plus the right edge
    return cut(label, max(1, columns - around - TYPING_ROOM))


class _Ghost(Processor):
    """The rest of the selected item, grey, after the text (only with the cursor at the end)."""

    def __init__(self, ghost):
        self.ghost = ghost

    def apply_transformation(self, ti):
        text = self.ghost()
        if text and ti.lineno == 0:
            return Transformation(ti.fragments + [("class:ghost", text)])
        return Transformation(ti.fragments)


class _Masked(Processor):
    """What is in the box, as shown: a file name put there from the menu (or a recalled line) can
    carry a bidi control or, after /attach or /image, a character nobody sees. One "\ufffd" each,
    so the cursor stays where it is."""

    def apply_transformation(self, ti):
        line = "".join(text for _style, text, *_rest in ti.fragments)
        shown = masked(line, strict=line.startswith(tuple(f"{c} " for c in FILE_COMMANDS)))  # same length
        fragments: list[Any] = []
        at = 0
        for style, text, *rest in ti.fragments:
            fragments.append((style, shown[at:at + len(text)], *rest))
            at += len(text)
        return Transformation(fragments)


def _columns() -> int:
    return get_app().output.get_size().columns


def _ghost(state: BoxState, buffer: Buffer) -> str:
    return state.ghost(buffer.text, buffer.cursor_position == len(buffer.text))


def _keys(state: BoxState, buffer: Buffer) -> KeyBindings:
    """What each key does: the state decides, the buffer changes."""
    keys = KeyBindings()
    is_open = Condition(lambda: state.menu(buffer.text) is not None)

    def put(text: str) -> None:
        buffer.text = text
        buffer.cursor_position = len(text)

    @keys.add("enter")
    def _(event):
        text, sent = state.entered(buffer.text)
        if text != buffer.text:
            put(text)
        if sent:
            buffer.validate_and_handle()

    @keys.add("tab", filter=is_open)
    @keys.add("right", filter=is_open & Condition(lambda: _ghost(state, buffer) != ""))
    def _(event):
        put(state.completed(buffer.text))

    @keys.add("tab", filter=~is_open)
    def _(event):
        pass  # no tab characters in the box

    @keys.add("escape", filter=is_open, eager=True)  # no wait for an Alt chord
    def _(event):
        state.dismiss()

    @keys.add("up")
    def _(event):
        if not state.move(buffer.text, -1):
            with state.recalling():
                buffer.history_backward()

    @keys.add("down")
    def _(event):
        if not state.move(buffer.text, 1):
            with state.recalling():
                buffer.history_forward()

    @keys.add("c-d")
    def _(event):
        if buffer.text:
            buffer.delete()
        else:
            event.app.exit(exception=EOFError)

    @keys.add("c-c")
    def _(event):
        event.app.exit(exception=KeyboardInterrupt)

    return keys


class InputBox:
    """Reads a line in a framed box; typing ``/`` opens a filtering menu of commands (and of
    chats, agents or images once a command that needs one is typed).

    ``commands`` is the repl registry (name -> method with ``.command``); the providers are
    called when a menu needs them (chats: objects with name/turns/updated/first; agents:
    (name, description) pairs) and their answers kept for one ``read``. With a Rich
    ``console``, the sent line stays on screen as "label › text" once the box is gone. With a
    ``dictation``, F2 speaks into the box (voice_keys.py).
    """

    def __init__(self, commands, chats_provider, agents_provider, history_path, prompt_label,
                 cwd=None, console=None, dictation: Dictation | None = None):
        self.commands = command_items(commands)
        self.chats_provider, self.agents_provider = chats_provider, agents_provider
        self.prompt_label = prompt_label
        self.cwd = Path(cwd or ".")
        self.console = console
        self.dictation = dictation
        path = Path(history_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.history = FileHistory(str(path))

    def read(self, prompt_label: str | None = None) -> str:
        """The line typed (raises EOFError on Ctrl+D, KeyboardInterrupt on Ctrl+C, like input())."""
        label = prompt_label or self.prompt_label
        state = BoxState(self.commands, self.chats_provider, self.agents_provider, self.cwd)

        def accepted(b) -> bool:
            get_app().exit(result=b.text)
            return False  # the box is emptied

        buffer = Buffer(history=self.history, multiline=False, on_text_changed=lambda _buffer: state.changed(),
                        accept_handler=accepted)
        app: Application[str] = Application(
            layout=self._layout(state, buffer, label), key_bindings=self._all_keys(state, buffer), style=STYLE,
            full_screen=False, erase_when_done=True)
        app.ttimeoutlen = 0.1  # a lone Esc is recognised after 0.1 s (arrow keys arrive whole)
        if self.dictation is not None:
            watch(self.dictation, app)
        try:
            line = app.run()   # Ctrl+C / Ctrl+D raise: nothing was sent, nothing is echoed
        finally:
            if self.dictation is not None:
                self.dictation.cancel(wait=1.0)  # the microphone never stays open behind the chat
        self.echo(label, line)
        return line

    def _all_keys(self, state: BoxState, buffer: Buffer):
        keys = _keys(state, buffer)  # the last one that matches a key acts: dictation first
        return keys if self.dictation is None else merge_key_bindings([keys, voice_keys(self.dictation, buffer)])

    def _heard(self) -> list[str]:
        """The grey rows: what is heard so far, not in the box yet."""
        spoken = self.dictation
        return heard_rows(spoken.heard, _columns() - 4) if spoken is not None and spoken.busy else []

    def _heard_lines(self) -> StyleAndTextTuples:
        lines: StyleAndTextTuples = []
        for at, row in enumerate(self._heard()):
            lines += [("", "\n" if at else ""), ("class:box", "│ "), ("class:ghost", pad(row, max(0, _columns() - 4))),
                      ("class:box", " │")]
        return lines

    def _bottom(self) -> StyleAndTextTuples:
        """The lower edge, with what dictation says in it."""
        columns = _columns()
        said = cut(one_row(status(self.dictation, columns)), max(0, columns - 6))
        edge = f"╰─ {said} " if said else "╰"
        return [("class:box", edge + "─" * max(0, columns - get_cwidth(edge) - 1) + "╯")]

    def _layout(self, state: BoxState, buffer: Buffer, label: str) -> Layout:
        """The menu (when one is open) above the framed line."""
        def shown() -> str:  # at each draw: the terminal can be resized
            return fitted_label(label, _columns())

        def border(left, right):
            return lambda: [("class:box", left + "─" * max(0, _columns() - 2) + right)]

        menu_window = ConditionalContainer(
            Window(FormattedTextControl(lambda: self._menu_lines(state, buffer.text)),
                   dont_extend_height=True, wrap_lines=False),
            filter=Condition(lambda: state.menu(buffer.text) is not None))
        input_row = VSplit([
            Window(FormattedTextControl(lambda: [("class:box", "│ "), ("class:label", f"{shown()} › ")]),
                   width=lambda: input_prefix_width(shown()), dont_extend_width=True),
            Window(BufferControl(buffer, input_processors=[_Masked(), _Ghost(lambda: _ghost(state, buffer))]),
                   height=1),
            Window(FormattedTextControl(lambda: [("class:box", "│")]), width=1, dont_extend_width=True),
        ], height=1)
        return Layout(HSplit([
            menu_window,
            Window(FormattedTextControl(border("╭", "╮")), height=1),
            ConditionalContainer(Window(FormattedTextControl(self._heard_lines), dont_extend_height=True),
                                 filter=Condition(lambda: bool(self._heard()))),
            input_row,
            Window(FormattedTextControl(self._bottom), height=1),
        ]), focused_element=buffer)

    def _menu_lines(self, state: BoxState, text: str) -> StyleAndTextTuples:
        """The open menu, framed: at most five rows around the selected one."""
        menu, selected = state.menu(text), state.row(text)
        if menu is None:
            return []
        width = _columns()
        start, end = window(menu.items, selected)
        top = f"╭─ {menu.title} "
        lines: StyleAndTextTuples = [("class:frame", top + "─" * max(0, width - len(top) - 1) + "╮\n")]
        for index in range(start, end):
            lines += self._row(menu.items[index], index == selected, menu.typed, width - 2)
        tail = f" {footer(selected, len(menu.items))} ─╯"
        lines.append(("class:frame", "╰" + "─" * max(0, width - len(tail) - 1) + tail))
        return lines

    def echo(self, label: str, line: str) -> None:
        """The sent line, kept on screen (the box erases itself when done)."""
        if self.console is not None:
            self.console.print(Text.assemble((f"{label} › ", "prompt"),
                                             visible(line, strict=line.split(" ")[0] in FILE_COMMANDS)))

    @staticmethod
    def _row(item: MenuItem, selected: bool, typed: str, inner: int) -> StyleAndTextTuples:
        """One framed row: the name (first word cyan, the usage grey, the match yellow), the description."""
        label, detail = one_row(item.label), one_row(item.detail)  # chat, agent and file text
        text = pad(fit_row(label, detail, inner), inner)
        base = "class:selected " if selected else ""
        has_detail = bool(detail) and inner - LABEL_COLUMN - 1 >= MIN_DETAIL
        name_part, desc_part = (text[:LABEL_COLUMN], text[LABEL_COLUMN:]) if has_detail else (text, "")
        word, _, usage = name_part.lstrip().partition(" ")
        lead = name_part[:len(name_part) - len(name_part.lstrip())]
        hit = word.lower().find(typed.lower()) if typed else -1
        if selected and lead:   # a marker that shows without colour (NO_COLOR), same width
            lead = "›" + lead[1:]
        fragments: StyleAndTextTuples = [("class:frame", "│"), (base + "class:cmd", lead)]
        if hit >= 0:
            fragments += [(base + "class:cmd", word[:hit]),
                          (base + "class:match", word[hit:hit + len(typed)]),
                          (base + "class:cmd", word[hit + len(typed):])]
        else:
            fragments.append((base + "class:cmd", word))
        fragments.append((base + "class:arg", (" " + usage) if usage else ""))
        fragments.append((base + ("class:selected.desc" if selected else "class:desc"), desc_part))
        fragments += [("class:frame", "│"), ("", "\n")]
        return fragments
