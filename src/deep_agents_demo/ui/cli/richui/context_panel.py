"""/context in the Rich UI: one bar for the whole window, and a legend with its parts."""
from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from deep_agents_demo.core.context import ContextLimits, ContextUse
from deep_agents_demo.ui.cli.visible import one_row, visible

MESSAGES, FIXED, FREE, RESERVE, BORDER = "#a78bfa", "#38bdf8", "#8b949e", "#fbbf24", "#3d444d"
GOOD, NEAR, FULL, DIM = "#7ee787", "#fbbf24", "#ff7b72", "#7d8590"
WIDEST = 64  # cells of the bar


def _cells(parts: list[int], width: int) -> list[int]:
    """``parts`` as whole cells that add up to ``width``; a part that isn't empty keeps one cell."""
    total = sum(parts) or 1
    cells = [max(1, round(width * part / total)) if part > 0 else 0 for part in parts]
    while sum(cells) != width:
        largest = cells.index(max(cells))
        cells[largest] += 1 if sum(cells) < width else -1
    return cells


def context_panel(chat: str, use: ContextUse | None, limits: ContextLimits, width: int, utf8: bool = True) -> Panel:
    """``use`` is None for a chat with no messages. ``width``: of the terminal."""
    marks = "█▓░▒" if utf8 else "#=-."  # the parts differ without colours too
    whole = limits.window or limits.starts
    used = use.tokens if use else 0
    text = use.text if use else 0
    until = max(0, limits.starts - used)
    reserve = max(0, whole - max(used, limits.starts))
    share = used / limits.starts
    colour = FULL if share >= 1 else NEAR if share >= 0.75 else GOOD

    head = Text()
    head.append(f"{'' if use is None or use.counted else 'about '}{used:,}", style=f"bold {colour}")
    head.append(" tokens", style="bold")
    head.append(f"   {used / whole:.0%} of " + (f"{whole:,}" if limits.window else f"the {whole:,} where a summary starts"),
                style=DIM)

    parts = [(text, MESSAGES), (used - text, FIXED), (until, FREE), (reserve, RESERVE)]
    bar = Text(no_wrap=True)
    cells = _cells([tokens for tokens, _ in parts], max(12, min(WIDEST, width - 6)))
    for mark, count, (_, style) in zip(marks, cells, parts, strict=True):
        bar.append(mark * count, style=style)

    legend = Table.grid(padding=(0, 2))
    legend.add_column(no_wrap=True)
    legend.add_column(justify="right", no_wrap=True)
    legend.add_column(style=DIM)

    def row(index: int, name: str, tokens: str, note: str = "") -> None:
        legend.add_row(Text.assemble((marks[index] * 2, parts[index][1]), "  ", name), tokens, Text(note))

    if use is not None:
        row(0, "Messages", f"~{text:,}", f"{use.messages}, with tool results")
        images = f"{use.images_sent} of {use.images} images sent" if use.images else ""
        row(1, "Instructions, tools, images" if use.images else "Instructions and tools",
            f"~{used - text:,}" if use.counted else "?", images if use.counted else "not counted")
    row(2, "Free before a summary", f"{until:,}")
    if limits.window:
        row(3, "Kept free", f"{reserve:,}", "for the answer")

    facts = Table.grid(padding=(0, 2))
    facts.add_column(style=DIM, no_wrap=True)
    facts.add_column()
    facts.add_row("Window", Text(f"{limits.window:,} tokens, from {limits.source}") if limits.window else
                  Text("unknown: set MODEL_CONTEXT_WINDOW in .env", style=NEAR))
    facts.add_row("Summary", Text(f"starts at {limits.starts:,}, keeps {limits.keeps}"))
    if use is not None and use.summarized:
        facts.add_row("So far", Text(f"the first {use.summarized} messages are summarized"))
        if use.history:
            facts.add_row("Full text", Text(visible(use.history), style=DIM))
    else:
        facts.add_row("So far", Text("no summary yet" if use else "no messages yet"))

    title = Text.assemble(("Context", f"bold {MESSAGES}"), "  ", (one_row(chat), "bold default"))
    return Panel(Group(head, "", bar, "", legend, "", facts), title=title, title_align="left", box=box.ROUNDED,
                 border_style=BORDER, padding=(1, 2), width=min(width, WIDEST + 6))
