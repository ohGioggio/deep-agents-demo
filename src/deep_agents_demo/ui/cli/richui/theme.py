"""The Rich theme (palette) and the console factory."""
from rich.console import Console
from rich.segment import Segment
from rich.theme import Theme

from deep_agents_demo.ui.cli.visible import masked

THEME = Theme({
    "agent": "#a78bfa",
    "subagent": "#f0abfc",
    "step": "#38bdf8",
    "tool": "#22d3ee",
    "ok": "#7ee787",
    "error": "#ff7b72",
    "approval": "#fbbf24",
    "muted": "#7d8590",
    "file": "#7ee787",
    "prompt": "#ffa657",   # the input box's "label ›" (its prompt_toolkit colour)
})


class _Console(Console):
    """A backstop for every renderable: no hidden character in any text Rich lays out. Outside
    text is cleaned where it is put into a renderable (``visible``); this catches what Rich
    makes itself, such as an HTML entity that Markdown decodes. Rich's own colour and cursor
    codes are not text segments, so they stay."""

    def render(self, renderable, options=None):
        for segment in super().render(renderable, options):
            yield segment if segment.control else Segment(masked(segment.text), segment.style)


def make_console(file=None, width=None, force_terminal=None, record: bool = False) -> Console:
    """A themed console; Rich itself honours ``NO_COLOR``."""
    return _Console(file=file, width=width, force_terminal=force_terminal, theme=THEME, record=record)
