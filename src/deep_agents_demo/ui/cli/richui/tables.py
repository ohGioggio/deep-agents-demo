"""The /threads, /files and /agents listings as Rich tables (same columns as the text ones)."""
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from deep_agents_demo.core.results import format_size
from deep_agents_demo.persistence.chats import shorten
from deep_agents_demo.ui.cli.render import (
    calls_text,
    decision_answer,
    local_time,
    run_part_line,
    run_part_rows,
    run_totals_line,
    run_when,
    shown_path,
)
from deep_agents_demo.ui.cli.richui.interaction import diff_view
from deep_agents_demo.ui.cli.visible import shown_name, visible

AGENT_COLOUR = "#a78bfa"
FILE_COLOUR = "#7ee787"
DIM = "#7d8590"


def _table(*headers: str) -> Table:
    table = Table(box=box.SIMPLE_HEAD, header_style="bold", show_edge=False, pad_edge=False)
    for header in headers:
        table.add_column(header, no_wrap=header in {"CHAT", "FILE", "AGENT"})
    return table


def chats_table(chats, current: str | None = None) -> Table:
    table = _table("", "CHAT", "TURNS", "LAST USED", "LAST MESSAGE")
    table.columns[2].justify = "right"
    for c in chats:
        when = local_time(c.updated) if c.updated else "-"
        table.add_row("*" if c.name == current else "", Text(visible(c.name)), str(c.turns),
                      Text(visible(when), style=DIM), Text(shorten(visible(c.last), 48)))
    return table


def files_table(files, folder=None) -> Table:
    table = _table("FILE", "VERSION", "SIZE", "SAVED", "CAPTION")
    for f in files:
        table.add_row(Text(shown_name(f.name), style=FILE_COLOUR), f"v{f.version}", format_size(f.bytes),
                      Text(local_time(f.saved_at), style=DIM), Text(shorten(visible(f.caption), 48)))
    return table


def agents_table(rows) -> Table:
    table = _table("AGENT", "TOOLS", "MODEL", "SOURCE", "DESCRIPTION")
    for r in rows:
        overrides = f" (overrides {r['overrides']})" if r["overrides"] else ""
        table.add_row(Text(visible(r["name"]), style=AGENT_COLOUR), Text(visible(r["tools"])),
                      Text(visible(r["model"])), Text(shown_name(r["source"] + overrides)),  # file paths
                      Text(visible(r.get("description", "")), style=DIM))
    return table


def runs_table(runs) -> Table:
    table = _table("ID", "WHEN", "CHAT", "PROMPT", "CALLS", "IN", "OUT", "TIME", "STATUS")
    table.columns[0].no_wrap = True
    for column in (4, 5, 6, 7):
        table.columns[column].justify = "right"
    for r in runs:
        status = Text(visible(r.status), style="ok" if r.status == "done" else "error")
        table.add_row(Text(r.id, style=DIM), Text(run_when(r.started_at), style=DIM), Text(visible(r.chat)),
                      Text(shorten(visible(r.prompt), 40)), str(r.model_calls), f"{r.input_tokens:,}",
                      f"{r.output_tokens:,}", f"{r.seconds:.1f} s", status)
    return table


def decisions_table(rows) -> Table:
    table = _table("WHEN", "SOURCE", "QUESTION", "STATE", "ANSWER", "TIME")
    for column in (4, 5):
        table.columns[column].justify = "right"
    for r in rows:
        table.add_row(Text(run_when(r.at), style=DIM), Text(visible(r.source)), Text(shorten(visible(r.question), 30)),
                      Text(shorten(visible(r.state), 30)), Text(decision_answer(r)), f"{r.latency_ms} ms")
    return table


def run_tree(run) -> Tree:
    """The run's parts as a tree (one line per part, nested under its parent)."""
    root = Tree(Text("Parts", style=DIM))
    nodes: dict = {}
    for _depth, part in run_part_rows(run):
        parent = nodes.get(part.parent, root)  # a part whose parent is missing hangs off the root
        nodes[part.part] = parent.add(Text(run_part_line(part)))
    return root


class RichTables:
    """Prints the three listings to a Rich console; empty lists are plain sentences."""

    def __init__(self, console: Console | None = None):
        self.console = console or Console()

    def threads(self, chats, current: str | None) -> None:
        if not chats:
            self.console.print("No chats yet. Start one with: uv run deep-agents-demo --thread <name>")
        else:
            self.console.print(chats_table(chats, current))

    def files(self, files, folder: Path | None) -> None:
        if not files:
            self.console.print("No files delivered in this chat yet.")
            return
        self.console.print(files_table(files, folder))
        if folder is not None:
            self.console.print(Text(f"In {shown_name(shown_path(str(folder)))}", style=DIM))

    def diff(self, text: str) -> None:
        self.console.print(diff_view(text))

    def agents(self, rows) -> None:
        self.console.print(agents_table(rows))

    def context(self, chat: str, use, limits) -> None:
        from deep_agents_demo.ui.cli.richui.context_panel import context_panel
        self.console.print(context_panel(chat, use, limits, self.console.width,
                                         utf8=self.console.encoding.lower().startswith("utf")))

    def runs(self, runs, totals: dict) -> None:
        if not runs:
            self.console.print("No runs yet. A run is saved for each chat turn.")
            return
        self.console.print(runs_table(runs))
        self.console.print(Text(run_totals_line(totals), style=DIM))

    def decisions(self, rows) -> None:
        if not rows:
            self.console.print("No decisions yet. One is logged for each question the decision model answers.")
            return
        self.console.print(decisions_table(rows))

    def run(self, run) -> None:
        self.console.print(Text(f"Run {run.id}  {run.status}  {run_when(run.started_at)}  "
                                f"chat {visible(run.chat)}  model {visible(run.model)}", style="bold"))
        self.console.print(Text(f"Prompt: {visible(run.prompt)}"))
        self.console.print(Text(f"Total: {calls_text(run.model_calls)} · {run.input_tokens:,} in / "
                                f"{run.output_tokens:,} out · {run.seconds:.1f} s", style=DIM))
        if run.parts:
            self.console.print(run_tree(run))
        else:
            self.console.print(Text("No parts recorded for this run.", style=DIM))
