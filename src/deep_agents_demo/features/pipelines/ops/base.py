"""What an op is, what it gets when it runs, and the catalog it registers in."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from collections.abc import Callable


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
    run: Callable[[OpContext, dict], dict]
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
    deliver: Callable[..., Any]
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
