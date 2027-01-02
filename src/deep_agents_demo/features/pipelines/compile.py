"""Definition to LangGraph: one graph node per definition node, a switch decides by its stored result."""
from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from .definition import Definition


def merge_disjoint(left: dict | None, right: dict | None) -> dict:
    """Merge node results; a key written twice is a bug (ids are unique), so it raises."""
    merged = dict(left or {})
    for key, value in (right or {}).items():
        if key in merged:
            raise ValueError(f"node '{key}' wrote its result twice")
        merged[key] = value
    return merged


class PipelineState(TypedDict):
    inputs: dict
    results: Annotated[dict, merge_disjoint]


def compile_pipeline(definition: Definition, *, catalog: dict, run_node: Callable[[str, dict], dict],
                     checkpointer):
    """``run_node(node_id, state)`` runs one node and returns its result; a switch's is ``{"go_to": ID}``."""
    graph = StateGraph(PipelineState)

    def handler(node_id: str) -> Callable[[dict], dict]:
        def run(state: dict) -> dict:
            return {"results": {node_id: run_node(node_id, state)}}
        return run

    for node in definition.nodes.values():
        if node.op != "switch" and node.op not in catalog:
            raise ValueError(f"node '{node.id}': unknown op {node.op!r}")
        graph.add_node(node.id, handler(node.id))  # type: ignore[call-overload]
    graph.add_edge(START, definition.start)

    joined = {src for sources, _ in definition.after_all for src in sources}
    for source, targets in definition.next.items():
        for target in targets:
            graph.add_edge(source, target)
    for sources, target in definition.after_all:
        graph.add_edge(list(sources), target)

    for node in definition.nodes.values():
        if node.op == "switch":
            dests = {route.get("go_to") or route["otherwise"] for route in node.routes}

            def decide(state: dict, _id: str = node.id) -> str:
                return state["results"][_id]["go_to"]
            graph.add_conditional_edges(node.id, decide, {d: d for d in dests})
        elif node.id not in definition.next and node.id not in joined:
            graph.add_edge(node.id, END)
    return graph.compile(checkpointer=checkpointer)
