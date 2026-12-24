"""The op catalog: every node type a pipeline can use."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class NodeFailed(Exception):
    """A node that can't finish: a short ``code`` and a message for the run's log."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(frozen=True)
class Op:
    id: str
    description: str
    kind: str  # "local" | "model" | "effect"
    args: dict[str, dict]
    output: dict | Callable[[dict], dict | None]  # None: what the args say about it is wrong
    run: Callable[["OpContext", dict], dict]
    needs: frozenset[str] = frozenset()
    example: dict | None = None
    # A rule about this op's arguments. It is called for each argument of a node, in place of the
    # validator's usual check, as check(checker, node, name, value, path): most call
    # checker.walk_arg(node, name, value, path), which checks types and references, and then add
    # their own diagnostics with checker.add (checker.condition for a condition). Without walk_arg
    # the argument's references go unchecked. A new diagnostic code goes in docs.ERRORS too.
    check: Callable[..., None] | None = None


@dataclass
class OpContext:
    run_id: str
    node_id: str
    model: object
    folder: object  # a ChatFolder
    deliver: Callable[..., dict]
    attachments: object
    chat: str
    # The run store's note for this node (the runner sets them): an op that does something it can't
    # repeat records what it chose before doing it, and finds it again if the node runs a second time.
    memo_set: Callable[[dict], object] | None = None
    memo_get: Callable[[], dict | None] | None = None
    # The decision model, and who is asking and from where (the runner sets the last two per node):
    # the decision log records them.
    decider: object = None
    decision_source: str | None = None
    user: str | None = None

    def remember(self, memo: dict) -> None:
        if self.memo_set is not None:
            self.memo_set(memo)

    def recalled(self) -> dict | None:
        return self.memo_get() if self.memo_get is not None else None


CATALOG: dict[str, Op] = {}


def register(op: Op) -> Op:
    CATALOG[op.id] = op
    return op


def catalog_view(op_id: str | None = None) -> list[dict]:
    ops = [CATALOG[op_id]] if op_id is not None else list(CATALOG.values())
    view = []
    for op in ops:
        entry: dict[str, Any] = {
            "id": op.id,
            "description": op.description,
            "kind": op.kind,
            "args": op.args,
            "output": op.output if isinstance(op.output, dict) else "computed from the node's args",
            "needs": sorted(op.needs),
        }
        if op.example is not None:
            entry["example"] = op.example
        view.append(entry)
    return view


def capabilities(settings, decider: bool = False) -> frozenset[str]:
    """What this process can do. ``decider`` says a decision model is open (it is not read from settings)."""
    caps = {"model"}
    if decider:
        caps.add("decider")
    if settings.file_output != "never" and "send_file" not in settings.disabled_tools:
        caps.add("file_output")
    return frozenset(caps)


from . import data  # noqa: E402,F401
from . import decide  # noqa: E402,F401
from . import files  # noqa: E402,F401
from . import llm  # noqa: E402,F401
