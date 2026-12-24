"""How the CLI shows things: the engine's events, chat tables, transcripts."""
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from deep_agents_demo.models.events import (
    FileEvent,
    FinalAnswerEvent,
    MessageEvent,
    NoticeEvent,
    StepFinished,
    StepStarted,
    TodosEvent,
)
from deep_agents_demo.persistence.chats import ChatInfo, shorten
from deep_agents_demo.ui.cli.visible import one_row, shown_name, visible

STOP_HINT = "(Ctrl+C to stop)"


def one_line(error) -> str:
    """An error as one line: the first non-empty line of its message, else its type."""
    line = next((part.strip() for part in str(error).splitlines() if part.strip()), "") or type(error).__name__
    return line if len(line) <= 300 else line[:299] + "…"


def format_table(chats: list[ChatInfo], current: str | None = None, width: int = 48) -> str:
    if not chats:
        return "No chats yet. Start one with: uv run deep-agents-demo --thread <name>"
    rows = [("", "CHAT", "TURNS", "LAST USED", "LAST MESSAGE")]
    for c in chats:
        when = local_time(c.updated) if c.updated else "-"
        rows.append(("*" if c.name == current else "", visible(c.name), str(c.turns), visible(when),
                     shorten(one_row(c.last), width)))
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    return "\n".join("  ".join([r[0].ljust(widths[0]), r[1].ljust(widths[1]), r[2].rjust(widths[2]),
                                r[3].ljust(widths[3]), r[4]]).rstrip() for r in rows)


def format_transcript(lines: list[tuple[str, str]], width: int = 400) -> str:
    if not lines:
        return "(empty chat)"
    return "\n".join(f"{who}: {shorten(one_row(text), width)}" for who, text in lines)


def size(count: int) -> str:
    if count < 1024:
        return f"{count} B"
    if count < 1024 * 1024:
        return f"{count / 1024:.1f} KB"
    return f"{count / 1024 / 1024:.1f} MB"


def shown_path(path: str) -> str:
    """Relative to the current folder when it is under it (with "/"), else as given."""
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path


def local_time(stamp: str) -> str:
    """An ISO timestamp (UTC, as the stores keep it) as local "YYYY-MM-DD HH:MM", like /runs shows."""
    try:
        when = datetime.fromisoformat(stamp)
    except ValueError:
        return stamp[:16].replace("T", " ")
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone().strftime("%Y-%m-%d %H:%M")


def pipeline_step_line(event, seen: dict) -> str | None:
    """The line a pipeline node's start or finish prints (``None`` for other kinds of step). ``seen`` holds
    each started node's "N/T name", so its finish line can repeat it."""
    if getattr(event, "kind", "") != "pipeline":
        return None
    if isinstance(event, StepStarted):
        seen[event.run_id] = (f"{event.number}/{event.total}", event.agent.split(" ")[0])
        return f"[pipeline] {event.number}/{event.total} {event.agent}"
    place, name = seen.pop(event.run_id, (str(event.number), event.run_id.split(":", 1)[-1]))
    timing = f" {event.duration:.1f}s" if event.status in ("ok", "failed") else ""
    return f"[pipeline] {place} {name} {event.status}{timing}"


def format_files(files, folder=None) -> str:
    """The files delivered in a chat (``OutputFile``s), as a table."""
    if not files:
        return "No files delivered in this chat yet."
    rows = [("FILE", "VERSION", "SIZE", "SAVED", "CAPTION")]
    rows += [(shown_name(f.name), f"v{f.version}", size(f.bytes), local_time(f.saved_at), shorten(one_row(f.caption), 48))
             for f in files]
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    table = "\n".join("  ".join([*(r[i].ljust(widths[i]) for i in range(4)), r[4]]).rstrip() for r in rows)
    return table + (f"\nIn {shown_name(shown_path(str(folder)))}" if folder is not None else "")


def _strict_calls(event: MessageEvent) -> str:
    """The printed message with its tool calls' arguments strict, as an approval shows them; the
    text before them is prose."""
    if not event.tool_calls:
        return event.pretty
    text, found, calls = event.pretty.partition("Tool Calls:\n")
    return text + found + visible(calls, strict=True)


class CliRenderer:
    """An ``EventSink`` that prints events as the CLI always has. ``write`` receives
    each printed line (default ``print``); a test passes a list's ``append``."""

    def __init__(self, write: Callable[[str], None] | None = None):
        # print is looked up at each call, not bound once (stdout can be redirected).
        out = write or (lambda line: print(line))
        self.write = lambda line: out(visible(line))
        self._pipeline_nodes: dict = {}

    def emit(self, event) -> None:
        if isinstance(event, MessageEvent):
            self.write(f"\n[{event.label} / {event.node}]")
            self.write(_strict_calls(event))
        elif isinstance(event, FileEvent):
            self.write(f"[file] {shown_name(event.name)}  v{event.version}  {size(event.bytes)}  ->  "
                       f"{shown_name(shown_path(event.path))}")
        elif isinstance(event, (StepStarted, StepFinished)):
            line = pipeline_step_line(event, self._pipeline_nodes)
            if line:
                self.write(line)
        elif isinstance(event, TodosEvent):
            self.write("[todos] " + json.dumps(list(event.todos), ensure_ascii=False))
        elif isinstance(event, (NoticeEvent, FinalAnswerEvent)):
            self.write(event.text)

    def stop_hint(self) -> None:
        """A reply that Ctrl+C stops starts: say so, once."""
        self.write(STOP_HINT)

    def showed(self, error: BaseException) -> bool:
        """Plain output prints no run errors: the chat loop says them."""
        return False

    def stop_reply(self) -> None:
        """Nothing to settle: plain output is printed as it comes."""

    def ready(self) -> None:
        """Nothing to reset."""


def run_when(started_at: float) -> str:
    return datetime.fromtimestamp(started_at).strftime("%Y-%m-%d %H:%M")


def calls_text(count: int) -> str:
    """"1 call", or "N calls" for any other count (zero included)."""
    return f"{count} call" if count == 1 else f"{count} calls"


def run_totals_line(totals: dict) -> str:
    return (f"Today: {calls_text(totals['model_calls'])} · {totals['input_tokens']:,} in / "
            f"{totals['output_tokens']:,} out")


def run_part_line(part) -> str:
    return (f"{part.kind}: {shorten(one_row(part.label), 60)}  ·  {calls_text(part.model_calls)} · {part.input_tokens:,} in / "
            f"{part.output_tokens:,} out · {part.seconds:.1f} s · {part.status}")


def run_part_rows(run) -> list[tuple[int, object]]:
    """The run's parts in tree order as (depth, part). A part whose parent is missing is a root."""
    known = {part.part for part in run.parts}
    children: dict = {}
    for part in run.parts:
        children.setdefault(part.parent if part.parent in known else None, []).append(part)
    rows: list[tuple[int, object]] = []

    def walk(parent, depth):
        for part in children.get(parent, []):
            rows.append((depth, part))
            walk(part.part, depth + 1)

    walk(None, 0)
    return rows


def format_runs(runs, totals: dict) -> str:
    """The user's recent runs (``Run``s, newest first) and today's totals, as plain text."""
    if not runs:
        return "No runs yet. A run is saved for each chat turn."
    rows = [("ID", "WHEN", "CHAT", "PROMPT", "CALLS", "IN", "OUT", "TIME", "STATUS")]
    rows += [(r.id, run_when(r.started_at), visible(r.chat), shorten(one_row(r.prompt), 40), str(r.model_calls),
              f"{r.input_tokens:,}", f"{r.output_tokens:,}", f"{r.seconds:.1f} s", r.status) for r in runs]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]) - 1)]
    lines = ["  ".join([*(row[i].ljust(widths[i]) for i in range(len(widths))), row[-1]]).rstrip()
             for row in rows]
    return "\n".join([*lines, run_totals_line(totals)])


def decision_answer(row) -> str:
    """A decision's answer in a few characters: the probability, the choice or the score."""
    try:
        answer = json.loads(row.answer_json).get("answer") or {}
    except ValueError:
        return "?"
    for field, show in (("noul", lambda v: f"{v:.3f}"), ("choice", str), ("score", lambda v: f"{v:.2f}")):
        if field in answer:
            return visible(show(answer[field]))
    return "?"


def format_decisions(rows) -> str:
    """The user's recent decisions (newest first) as plain text."""
    if not rows:
        return "No decisions yet. One is logged for each question the decision model answers."
    table = [("WHEN", "SOURCE", "QUESTION", "STATE", "ANSWER", "TIME")]
    table += [(run_when(r.at), visible(r.source), shorten(one_row(r.question), 30), shorten(one_row(r.state), 30),
               decision_answer(r),
               f"{r.latency_ms} ms") for r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]) - 1)]
    return "\n".join("  ".join([*(row[i].ljust(widths[i]) for i in range(len(widths))), row[-1]]).rstrip()
                     for row in table)


def format_run(run) -> str:
    """One run: its header, then its parts as an indented list."""
    lines = [f"Run {run.id}  {run.status}  {run_when(run.started_at)}  chat {visible(run.chat)}  "
             f"model {visible(run.model)}",
             f"Prompt: {one_row(run.prompt)}",
             f"Total: {calls_text(run.model_calls)} · {run.input_tokens:,} in / {run.output_tokens:,} out · "
             f"{run.seconds:.1f} s"]
    if not run.parts:
        return "\n".join([*lines, "No parts recorded for this run."])
    lines += ["", *("  " * depth + "- " + run_part_line(part) for depth, part in run_part_rows(run))]
    return "\n".join(lines)
