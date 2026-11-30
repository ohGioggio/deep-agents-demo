"""Local data ops: filter, merge and report rendering."""
from __future__ import annotations

import json
from typing import Any

from ..conditions import evaluate
from . import Op, register


def _item_resolver(item: Any):
    def resolve_operand(operand: Any) -> Any:
        if (isinstance(operand, dict) and set(operand) == {"$ref"} and isinstance(operand["$ref"], str)
                and operand["$ref"].startswith("item.")):
            value = item
            for part in operand["$ref"][len("item."):].split("."):
                value = value.get(part) if isinstance(value, dict) else None
            return value
        return operand
    return resolve_operand


def _filter(ctx, args: dict) -> dict:
    kept = [i for i in args["items"] if evaluate(args["where"], _item_resolver(i))]
    return {"items": kept, "count": len(kept)}


def _merge(ctx, args: dict) -> dict:
    return dict(args["values"])


def _cell(v: Any) -> str:
    if v is None:
        return "—"
    text = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _block(value: Any) -> str:
    if isinstance(value, dict):
        return _table(["Field", "Value"], [[_cell(k), _cell(v)] for k, v in value.items()])
    if isinstance(value, list):
        if not value:
            return "(none)"
        if all(isinstance(v, dict) for v in value):
            cols: list[str] = []
            for row in value:
                cols += [k for k in row if k not in cols]
            return _table([_cell(c) for c in cols], [[_cell(r.get(c)) for c in cols] for r in value])
        return "\n".join(f"- {_cell(v)}" for v in value)
    return "—" if value is None else str(value)


def _render(ctx, args: dict) -> dict:
    fmt, title, sections = args["format"], args["title"], args["sections"]
    if fmt == "json":
        content = json.dumps({"title": title, "sections": {s["heading"]: s["value"] for s in sections}},
                             indent=2, ensure_ascii=False)
    else:
        blocks = [f"# {title}"]
        for s in sections:
            blocks += [f"## {s['heading']}", _block(s["value"])]
        content = "\n\n".join(blocks) + "\n"
    return {"content": content, "format": fmt}


register(Op(
    id="data.filter@1",
    description="Keep the items of a list that match a condition; operands {\"$ref\": \"item.FIELD\"} read the item.",
    kind="local",
    args={"items": {"type": "array", "required": True},
          "where": {"type": "object", "required": True}},
    output={"type": "object", "properties": {"items": {"type": "array"}, "count": {"type": "integer"}}},
    run=_filter,
    example={"items": {"$ref": "nodes.extract.items"},
             "where": {"left": {"$ref": "item.urgency"}, "op": "eq", "right": "high"}},
))
register(Op(
    id="data.merge@1",
    description="Build one object from several values: {name: value}.",
    kind="local",
    args={"values": {"type": "object", "required": True}},
    output={"type": "object"},
    run=_merge,
    example={"values": {"summary": {"$ref": "nodes.sum.text"}}},
))
register(Op(
    id="report.render@1",
    description="Render sections as Markdown (string: paragraph, list: bullets or table, object: table) or JSON.",
    kind="local",
    args={"format": {"type": "string", "enum": ["markdown", "json"], "required": True},
          "title": {"type": "string", "required": True},
          "sections": {"type": "array", "required": True,
                       "items": {"type": "object", "properties": {"heading": {"type": "string"}, "value": {}}}}},
    output={"type": "object", "properties": {"content": {"type": "string"}, "format": {"type": "string"}}},
    run=_render,
    example={"format": "markdown", "title": "Report", "sections": [{"heading": "Summary", "value": {"$ref": "nodes.sum.text"}}]},
))
