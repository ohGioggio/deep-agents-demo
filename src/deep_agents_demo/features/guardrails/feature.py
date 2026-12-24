"""Guardrails: risky actions pause for the user's yes or no.

- ``execute``: only shell commands that match a danger pattern (recursive or forced
  deletes, history-rewriting Git, piping a download into a shell, disk tools, ...).
  Ordinary commands run freely.
- ``delete``: removing a file or folder always asks.
- ``forget``: deleting one of the user's memories always asks.

The pause uses the same approval step as skill changes (LangChain's
HumanInTheLoopMiddleware via ``Feature.approvals``), so subagents inherit it and a
one-shot ``--prompt`` run refuses these actions. ``preview`` describes a paused call
for the approval prompt, including why it was flagged.
"""
import json
import re
from dataclasses import dataclass, field

from deep_agents_demo.core.feature import Feature
from deep_agents_demo.features.guardrails.patterns import risky_command
from deep_agents_demo.models.approvals import ApprovalRequest


# What str.splitlines() (and so a terminal) may take for the end of a line.
_LINE_BREAKS = re.compile("[\\n\\r\\x0b\\x0c\\x1c\\x1d\\x1e\\x85\\u2028\\u2029]")
_COMMAND_BREAKS = re.compile(f"\\r\\n|{_LINE_BREAKS.pattern}")
# Characters that draw nothing without being Unicode spaces (the emoji joiners are not among them).
_UNDRAWN = "\\u2800\\u3164\\u115f\\u1160\\uffa0\\u200b\\u2060-\\u2064\\ufeff\\u00ad\\u180e"
_BLANK_LINE = re.compile(f"[\\s{_UNDRAWN}]*")
_BLANK_RUN = re.compile(f"[\\s{_UNDRAWN}]{{9,}}")
MAX_FIELD = 500      # characters of a one-line field
MAX_INDENT = 40      # columns of a command line's indentation shown as written
MAX_BLANK_LINES = 2


def unbroken(text) -> str:
    """``text`` with its line breaks shown as ``\n`` and so on, so it stays one line."""
    return _LINE_BREAKS.sub(lambda found: found.group().encode("unicode_escape").decode(), str(text))


def collapsed(text) -> str:
    """``unbroken``, with a long run of blank characters counted instead of shown."""
    def count(run):
        kind = "spaces" if run.group().isspace() else "blank characters"
        return f"[{len(run.group())} {kind}]"
    return _BLANK_RUN.sub(count, unbroken(text))


def one_line(text) -> str:
    """The rule for a one-line field of an approval: no line break, no screenful of blanks, no
    more than ``MAX_FIELD`` characters. What it hides must be in the request's full text."""
    text = collapsed(text)
    more = len(text) - MAX_FIELD
    return text if more <= 0 else f"{text[:MAX_FIELD]}… [{more} more characters; see the full text]"


def _command_line(line: str) -> str:
    indent = len(line) - len(line.lstrip(" \t"))
    if len(line[:indent].expandtabs()) > MAX_INDENT:
        indent = 0
    return line[:indent] + collapsed(line[indent:])


def command_lines(command: str) -> str:
    """A command for an approval, whole: every line after the first starts with ``  | ``, so none
    reads as part of the prompt, and many blank lines are counted."""
    first, *rest = _COMMAND_BREAKS.split(command)
    shown, blank = [_command_line(first)], []
    for line in [*rest, None]:
        if line is not None and _BLANK_LINE.fullmatch(line):
            blank.append(line)
            continue
        if len(blank) > MAX_BLANK_LINES:
            shown.append(f"  | ({len(blank)} blank lines left out)")
        else:
            shown += [f"  | {_command_line(empty)}" for empty in blank]
        blank = []
        if line is not None:
            shown.append(f"  | {_command_line(line)}")
    return "\n".join(shown)


def _execute_is_risky(request) -> bool:
    """HumanInTheLoopMiddleware ``when`` predicate: pause only risky commands."""
    return bool(risky_command(str(request.tool_call.get("args", {}).get("command", ""))))


@dataclass
class RiskyAction:
    """A paused risky call, as shown in the approval prompt."""
    name: str
    args: dict
    target: str                      # the command, path or memory being acted on
    reasons: list = field(default_factory=list)
    errors: list = field(default_factory=list)  # never auto-rejected: the user decides

    def summary(self) -> str:
        lines = [f"Risky action requested: {one_line(self.name)}", f"  {self.target}"]
        lines += [f"  Why it's flagged: {one_line(reason)}" for reason in self.reasons]
        return "\n".join(lines)

    def diff(self) -> str:
        return json.dumps(self.args, indent=2, ensure_ascii=False)

    full = diff

    def as_request(self) -> ApprovalRequest:
        return ApprovalRequest(title=self.name, summary=self.summary(), diff=self.diff(),
                               full=self.full(), errors=tuple(self.errors))


class Guardrails:
    """Builds the guardrail feature and describes paused risky calls.

    ``describe_memory(memory_id)`` (optional) turns a memory id into its text, so
    the prompt for ``forget`` shows what would be forgotten.
    """

    def __init__(self, describe_memory=None):
        self.describe_memory = describe_memory

    def preview(self, name: str, args: dict) -> RiskyAction | None:
        if name == "execute":
            command = str(args.get("command", ""))
            reasons = risky_command(command)
            return RiskyAction(name, args, f"Command: {command_lines(command)}", reasons) if reasons else None
        if name == "delete":
            return RiskyAction(name, args, f"Path: {one_line(args.get('file_path', '?'))}",
                               ["deletes a file or folder"])
        if name == "forget":
            memory_id = str(args.get("memory_id", "?"))
            text = self.describe_memory(memory_id) if self.describe_memory else None
            return RiskyAction(name, args, f"Memory: {one_line(text)}" if text else f"Memory id: {one_line(memory_id)}",
                               ["permanently deletes one of your memories"])
        return None

    @staticmethod
    def feature() -> Feature:
        prompt = ("Some actions pause for the user's yes or no: shell commands that delete "
                  "files, rewrite Git history, push, run downloaded scripts or change the "
                  "system; deleting files; forgetting memories. If one is rejected, don't "
                  "retry it or work around it; ask the user what they want instead. ")
        return Feature(name="guardrails", prompt=prompt,
                       approvals=(("execute", _execute_is_risky), "delete", "forget"))
