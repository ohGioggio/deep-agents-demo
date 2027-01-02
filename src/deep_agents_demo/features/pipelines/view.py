"""A readable description of a pipeline definition, for the approval prompt and for listings."""
from __future__ import annotations

import json


def _show(value) -> str:
    if isinstance(value, dict) and set(value) == {"$ref"}:
        return str(value["$ref"])
    return json.dumps(value, ensure_ascii=False)


def condition_text(cond) -> str:
    """A switch condition in one line: ``a eq "x"``, ``any of (...)``, ``not (...)``."""
    if not isinstance(cond, dict):
        return _show(cond)
    for key in ("all", "any"):
        if key in cond and isinstance(cond[key], list):
            return f"{key} of (" + "; ".join(condition_text(c) for c in cond[key]) + ")"
    if "not" in cond:
        return f"not ({condition_text(cond['not'])})"
    if "op" in cond:
        parts = [_show(cond.get("left")), str(cond["op"])]
        if "right" in cond:
            parts.append(_show(cond["right"]))
        return " ".join(parts)
    return _show(cond)


def _kind(op_id: str) -> str:
    from .ops import CATALOG
    op = CATALOG.get(op_id)
    return op.kind if op is not None else "?"


def _order(nodes: list[dict], raw: dict) -> list[str]:
    """Node ids in reading order: the start first, then each node after what leads to it."""
    ids = [n["id"] for n in nodes]
    control = raw.get("control") or {}
    preds: dict[str, set] = {i: set() for i in ids}
    for src, targets in (control.get("next") or {}).items():
        for t in targets:
            if t in preds and src in preds:
                preds[t].add(src)
    for entry in control.get("after_all") or []:
        if entry.get("to") in preds:
            preds[entry["to"]].update(f for f in entry.get("from", []) if f in preds)
    for node in nodes:
        for route in node.get("routes") or []:
            t = route.get("go_to", route.get("otherwise"))
            if t in preds:
                preds[t].add(node["id"])
    start = control.get("start")
    order: list[str] = []
    left = list(ids)
    if start is not None and start in left:
        order.append(start)
        left.remove(start)
    while left:
        ready = [i for i in left if preds[i] <= set(order)]
        pick = ready[0] if ready else left[0]  # a cycle (invalid anyway) must not hang
        order.append(pick)
        left.remove(pick)
    return order


def describe(raw: dict) -> str:
    lines: list[str] = []
    if raw.get("description"):
        lines += [str(raw["description"]), ""]
    inputs = raw.get("inputs") or {}
    if inputs:
        lines.append("Inputs:")
        for name, spec in inputs.items():
            spec = spec if isinstance(spec, dict) else {}
            text = f"  {name}: {spec.get('type', '?')}"
            if spec.get("required"):
                text += ", required"
            if "default" in spec:
                text += f", default {json.dumps(spec['default'], ensure_ascii=False)}"
            if spec.get("description"):
                text += f" - {spec['description']}"
            lines.append(text)
        lines.append("")
    nodes = [n for n in raw.get("nodes") or [] if isinstance(n, dict) and isinstance(n.get("id"), str)]
    by_id = {n["id"]: n for n in nodes}
    order = _order(nodes, raw)
    lines.append("Nodes:")
    for node_id in order:
        op = str(by_id[node_id].get("op", "?"))
        kind = _kind(op)
        tag = f"  [{kind}]" if kind in ("model", "effect") else ""
        lines.append(f"  {node_id}  {op}{tag}")
    control = raw.get("control") or {}
    edges: list[str] = []
    nxt = control.get("next") or {}
    for node_id in order:
        node = by_id[node_id]
        if node.get("op") == "switch":
            parts = []
            for route in node.get("routes") or []:
                if "otherwise" in route:
                    parts.append(f"otherwise -> {route['otherwise']}")
                else:
                    parts.append(f"{condition_text(route.get('when'))} -> {route.get('go_to')}")
            edges.append(f"switch {node_id}: " + " | ".join(parts))
        elif nxt.get(node_id):
            edges.append(f"{node_id} -> {', '.join(nxt[node_id])}")
    for entry in control.get("after_all") or []:
        edges.append(f"after all of {', '.join(entry.get('from', []))} -> {entry.get('to')}")
    if edges:
        lines += ["", "Edges:", *[f"  {e}" for e in edges]]
    return "\n".join(lines).rstrip() + "\n"
