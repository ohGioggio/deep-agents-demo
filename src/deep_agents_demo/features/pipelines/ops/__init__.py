"""The op catalog: every node type a pipeline can use."""
from __future__ import annotations

from typing import Any

from . import data, decide, files, llm  # noqa: F401  (importing one registers its ops)
from .base import CATALOG, NodeFailed, Op, OpContext, register  # noqa: F401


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
