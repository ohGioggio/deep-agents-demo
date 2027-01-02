"""What the input box knows while one line is typed: which menu is open, the selected row and what
each key does to the line. No terminal I/O: input_box.py draws it and passes the keys on."""
from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from deep_agents_demo.ui.cli.richui.menu import (
    NEEDS_ARGUMENT,
    MenuItem,
    argument_items,
    filter_items,
    ghost_text,
)
from deep_agents_demo.ui.cli.visible import one_row

FILE_COMMANDS = ("/attach", "/image")  # their argument is a path: shown strictly
ARGUMENT_LINE = re.compile(r"^(/\w+) (.*)$")


class Menu(NamedTuple):
    title: str
    items: list[MenuItem]
    typed: str           # the part of the box this menu completes
    command: str | None  # the command whose argument it completes (None: the command name itself)


class BoxState:
    """The state of one ``read``. ``commands`` are menu items; the providers are called when a menu
    needs them and their answers kept. Every method takes the text that is in the box now."""

    def __init__(self, commands: list[MenuItem], chats_provider: Callable, agents_provider: Callable, cwd: Path):
        self.commands, self.cwd = commands, cwd
        self._providers = {"chats": chats_provider, "agents": agents_provider}
        self._provided: dict[str, list] = {}
        self._built: dict[str, Menu | None] = {}  # the last text's menu: a key press asks for it several times
        self._selected = 0
        self._dismissed = False
        self._recalling = False

    # ---- what is open ----
    def menu(self, text: str) -> Menu | None:
        """The open menu, or None: closed with Esc, or nothing to choose from."""
        if self._dismissed:
            return None
        if text not in self._built:
            found = self._build(text)
            self._built = {text: found if found and found.items else None}
        return self._built[text]

    def _build(self, text: str) -> Menu | None:
        if text.startswith("/") and " " not in text:
            return Menu("commands", filter_items(self.commands, text), text, None)
        argument = ARGUMENT_LINE.match(text)
        if not argument or argument.group(1) not in NEEDS_ARGUMENT or argument.group(1) == "/rename":
            return None
        command, rest = argument.groups()
        if command == "/room":
            if " -- " in text:
                return None
            rest = rest.rsplit(" ", 1)[-1]  # complete the word being typed
        title, items = argument_items(command, rest,
                                      self._ask("chats") if command in ("/switch", "/delete") else [],
                                      self._ask("agents") if command == "/room" else [], self.cwd)
        return Menu(title, items, rest, command)

    def _ask(self, what: str) -> list:
        if what not in self._provided:
            self._provided[what] = self._providers[what]()
        return self._provided[what]

    def row(self, text: str) -> int:
        """The selected row of the open menu."""
        menu = self.menu(text)
        if menu is not None:
            self._selected = min(self._selected, len(menu.items) - 1)
        return self._selected

    def selected(self, text: str) -> tuple[Menu, MenuItem] | None:
        """The open menu and its selected item."""
        menu = self.menu(text)
        return None if menu is None else (menu, menu.items[self.row(text)])

    def ghost(self, text: str, at_end: bool) -> str:
        """The grey rest of the selected item, only with the cursor at the end of the line."""
        chosen = self.selected(text)
        if chosen is None or not at_end:
            return ""
        menu, item = chosen
        return one_row(ghost_text(menu.typed, item), strict=menu.command in FILE_COMMANDS)

    # ---- what a key does ----
    def completed(self, text: str) -> str:
        """Tab and Right: the line with the selected item put where it was being typed."""
        chosen = self.selected(text)
        if chosen is None:
            return text
        menu, item = chosen
        return _filled(text, menu, item, space=menu.command is None and item.value in NEEDS_ARGUMENT)

    def entered(self, text: str) -> tuple[str, bool]:
        """Enter: the new line, and whether it is sent (else it waits for an argument or the next word)."""
        chosen = self.selected(text)
        if chosen is None:
            return text, True
        menu, item = chosen
        waits = menu.command is None and item.value in NEEDS_ARGUMENT or menu.command == "/room"
        return _filled(text, menu, item, space=waits), not waits

    def move(self, text: str, step: int) -> bool:
        """Up and Down: another row of the open menu. False when none is open."""
        menu = self.menu(text)
        if menu is None:
            return False
        self._selected = max(0, min(len(menu.items) - 1, self.row(text) + step))
        return True

    def dismiss(self) -> None:
        """Esc: closed until the text changes."""
        self._dismissed = True

    def changed(self) -> None:
        """The text changed: from the first row again, open unless the line was recalled."""
        self._selected = 0
        self._dismissed = self._recalling

    @contextmanager
    def recalling(self):
        """A line recalled from the history inside the block starts with its menu closed."""
        self._recalling = True
        try:
            yield
        finally:
            self._recalling = False


def _filled(text: str, menu: Menu, item: MenuItem, space: bool) -> str:
    return text[:len(text) - len(menu.typed)] + item.value + (" " if space else "")
