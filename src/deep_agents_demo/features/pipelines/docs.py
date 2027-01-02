"""Pipeline docs generated from the code: the node reference and the error table.

``refresh(path)`` rewrites the blocks between ``<!-- generated:NAME -->`` and ``<!-- /generated:NAME -->``
in a Markdown file. Run ``uv run python -m deep_agents_demo.features.pipelines.docs`` to refresh the
committed guide files.
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from .ops import CATALOG, Op

EXAMPLES = Path(__file__).resolve().parents[4] / "examples" / "pipelines"
FILES = ("GUIDE.md", "PIPELINE-LLM.md")
# The blocks each file needs. PIPELINE-LLM.md is pasted into a model, so it uses the compact blocks:
# no examples, and errors as short fixes.
REQUIRED = {"GUIDE.md": ("ops", "switch", "errors"),
            "PIPELINE-LLM.md": ("ops-compact", "switch-compact", "errors-compact")}
COMMAND = "uv run python -m deep_agents_demo.features.pipelines.docs"

# code -> (what it means, how to fix it): every code definition.py, checker.py, validate.py and the ops' checks can emit.
ERRORS: dict[str, tuple[str, str]] = {
    "barrier_across_branches": (
        "an `after_all` barrier waits for nodes that never all run on one path (they sit on different "
        "`switch` branches, or only some of them run)",
        "put the barrier after the branches have joined, and wait only for nodes that always run together"),
    "capability_unavailable": (
        "the node's op needs something this chat does not have, such as file output",
        "enable it (for example `FILE_OUTPUT`, or `DECIDER_ENABLED` for the `decide.*` ops), or leave that op out"),
    "condition_too_deep": (
        "a condition nests `any`, `all` and `not` more than 4 levels deep",
        "flatten it: put several tests in one `any` or `all` list"),
    "cycle": (
        "the control graph loops back to a node it already passed",
        "remove the edge that goes back; pipelines have no loops"),
    "duplicate_node": (
        "two nodes have the same `id`",
        "give every node its own id"),
    "invalid_condition": (
        "a condition is malformed: it is not an object, an `any`/`all` list is empty, or `left`, `op` or "
        "`right` is missing, unknown or extra",
        "write `{\"left\": ..., \"op\": ..., \"right\": ...}` with a known op (`is_null` and `not_null` take "
        "no `right`), or one `any`, `all` or `not`"),
    "invalid_control": (
        "a barrier in `control.after_all` lists no `from` node",
        "list at least one node in `from`"),
    "invalid_default": (
        "an input's `default` does not fit its own type or limits, or it is on a `file` input",
        "give a default of the right type within the limits, or remove it (a file input has none)"),
    "invalid_finish": (
        "a `finish` entry has a bad `status` or `outputs`",
        "use `status` `completed` or `needs_input`, and make `outputs` an object"),
    "invalid_input_type": (
        "an input has a `type` that does not exist",
        "use one of the input types the hint lists (for example `string`, `integer`, `enum`, `file`)"),
    "invalid_limit": (
        "a limit such as `max_chars` is negative",
        "give a positive number, or leave the argument out"),
    "invalid_json": (
        "the file is not valid JSON, or it holds values JSON cannot store",
        "fix the syntax the message points at (quotes, commas, brackets)"),
    "invalid_name": (
        "an input name is not a valid name",
        "use letters, digits and underscores, starting with a letter or underscore"),
    "invalid_route": (
        "a `switch` route is malformed, `routes` is on a node that is not a `switch`, or `control.next` "
        "starts from a `switch`",
        "write routes as `{\"when\": condition, \"go_to\": ID}` ending with `{\"otherwise\": ID}`, and let a "
        "switch continue only through its routes"),
    "invalid_schema": (
        "the `schema` argument of `llm.extract` or `llm.write` breaks the supported schema subset",
        "fix what the message says: use only the supported types and keys, and stay within 3 levels"),
    "invalid_section": (
        "a `report.render` section lacks `heading` or `value`",
        "give every section both"),
    "duplicate_heading": (
        "two sections of a JSON report have the same heading, and it keeps one value per heading",
        "rename one"),
    "reserved_name": (
        "a node id or a `llm.classify` label field uses a name the app needs for itself",
        "node ids have no `:` or `|` and are not `__start__` or `__end__`; label fields are not `reason`, `confidence` or start with `_`"),
    "one_of_incomplete": (
        "a `one_of` without `else` has a path on which none of its alternatives runs",
        "add an alternative for every branch, or an `else` value"),
    "invalid_template": (
        "a `$template` string is malformed",
        "write `{\"$template\": \"text {nodes.a.field}\"}` with references that exist"),
    "invalid_type": (
        "a value has the wrong JSON type, for example `nodes` is not a list",
        "use the type the message names"),
    "invalid_value": (
        "a value has the right type but a wrong shape, for example a `$ref` with other keys beside it",
        "keep each special form alone: `$ref` only, `$template` only, `one_of` with a list of node references"),
    "join_not_exclusive": (
        "two `next` edges from branches that can run together lead into one node, so it would run twice",
        "join them with `after_all` instead"),
    "missing_arg": (
        "a node leaves out a required argument",
        "add the argument; the reference lists which ones each op requires"),
    "missing_field": (
        "a required field is missing from the definition, a node, an input or the control block",
        "add the field the path points at"),
    "no_terminal": (
        "no path from `start` ends at a terminal node",
        "make at least one node have no outgoing edge; this usually means a cycle or a missing last node"),
    "not_ready": (
        "a value uses a node that has not surely run by then on every path",
        "wrap it in `one_of` with the alternatives that could have run, plus `else` if none may have, or use a node that always runs earlier"),
    "not_supported": (
        "the definition uses something this version does not have, such as `for_each`",
        "remove it; use `data.filter` or write the steps out"),
    "not_terminal": (
        "a `finish` entry names a node that has outgoing edges, or a `switch`",
        "put `finish` on a node where a path ends"),
    "one_of_not_exclusive": (
        "a `one_of` lists nodes that can run on the same path, or lists a node twice",
        "list only nodes that can never run together (usually different branches of a `switch`); one alternative with `else` is fine"),
    "switch_without_otherwise": (
        "the last route of a `switch` is not `{\"otherwise\": ID}`",
        "end the routes with an `otherwise` route"),
    "too_complex": (
        "the graph has too many `switch` paths (more than 10,000) to check",
        "split the pipeline or use fewer switches in a row"),
    "too_large": (
        "the definition is larger than 64 KB",
        "shorten it: fewer nodes, shorter text, smaller examples"),
    "too_many_inputs": (
        "the definition has more than 20 inputs",
        "remove inputs or group them"),
    "too_many_nodes": (
        "the definition has more than 50 nodes",
        "remove nodes or split the pipeline"),
    "type_mismatch": (
        "a value has a type the place does not accept: an argument, a condition or a `$template`",
        "pass a value of the expected type; read the message for the two types (a `schema` must be written out, not referenced)"),
    "unknown_arg": (
        "a node passes an argument its op does not have (or a `switch` has `args`)",
        "use the argument names in the reference"),
    "unknown_field": (
        "a field is not part of the format",
        "remove it or fix its spelling"),
    "unknown_node": (
        "a node id in `control`, a route or `finish` does not exist",
        "use the id of a node in `nodes`"),
    "unknown_op": (
        "a node's `op` is not in the catalog",
        "use an op from the reference, with its version (for example `llm.summarize@1`)"),
    "unknown_ref": (
        "a `$ref` points at an input, node or field that does not exist, or at a switch",
        "refer to `inputs.NAME`, or `nodes.ID.FIELD` of a node that has that output field"),
    "unreachable": (
        "a node can never run, because no path leads to it",
        "connect it from `start` or another node, or delete it"),
    "unsupported_schema_version": (
        "`schema_version` is not a version this app reads",
        "set `schema_version` to 1"),
}

_KINDS = {"model": "model", "effect": "changes files", "local": "plain code"}

# Wording for ops whose output is computed from the node's arguments.
_COMPUTED = {
    "llm.extract@1": "the object described by its `schema` argument",
    "llm.write@1": "the object described by its `schema` argument; without `schema`, an object with one "
                   "field `text`",
    "decide.classify@1": "one object per field of `labels`: `label` (always one of its labels, never null: "
                         "add an `other` label), `probabilities` (a number per label) and `confidence` (0–1)",
    "decide.score@1": "`score` (a number) and `probabilities` (a number per level, keyed \"0\", \"1\", ...)",
    "llm.classify@1": "one field per label (one of its values, or null), plus `confidence` (0–1) and "
                      "`reason`",
}

_SWITCH_OPERATORS = (
    ("eq", "left equals right (numbers compare as numbers; other types must match exactly)"),
    ("ne", "left does not equal right"),
    ("lt", "left is less than right (numbers or strings)"),
    ("lte", "left is less than or equal to right"),
    ("gt", "left is greater than right"),
    ("gte", "left is greater than or equal to right"),
    ("in", "left is one of the items of the list on the right"),
    ("not_in", "left is none of the items of the list on the right"),
    ("is_null", "left is null (takes no `right`)"),
    ("not_null", "left is not null (takes no `right`)"),
)


def _type(spec: dict) -> str:
    if "enum" in spec:
        return "one of " + ", ".join(spec["enum"])
    return spec.get("type", "any")


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _fields(schema: dict, prefix: str = "") -> list[tuple[str, str]]:
    rows = []
    for name, sub in schema.get("properties", {}).items():
        rows.append((prefix + name, _type(sub)))
        if sub.get("type") == "object" and "properties" in sub:
            rows += _fields(sub, prefix + name + ".")
    return rows


def _arg_notes(spec: dict, op_id: str = "", name: str = "") -> str:
    notes = [_NOTES[(op_id, name)]] if (op_id, name) in _NOTES else []
    if spec.get("type") == "file":
        notes.append("an attachment id such as `a1`, a chat file path, or an input of type `file`")
    items = spec.get("items")
    if isinstance(items, dict) and items.get("type"):
        notes.append("items: " + _type(items))
    return "; ".join(notes)


_NOTES = {
    ("decide.classify@1", "labels"): "{field: [labels]}; every field needs a non-empty list of strings; a label "
                                     "used in a `$ref` must have no space, dot or brace",
    ("decide.score@1", "levels"): "2 to 10 strings, lowest first; `probabilities` is keyed \"0\", \"1\", ...",
    ("llm.classify@1", "labels"): "{field: [allowed values]}, for example {\"urgency\": [\"high\", \"low\"]}; "
                                  "a field can't be named `reason` or `confidence`",
    ("report.render@1", "sections"): "items are {\"heading\": string, \"value\": any}; a null shows as a dash, an empty list as (none)",
    ("file.deliver@1", "name"): "ends in .md .txt .csv .html .tex .svg .json .png .jpg .jpeg .docx .xlsx .pptx or .pdf; "
                                ".json, .csv, .svg and .html content must be valid",
}


def _render_op(op: Op, compact: bool = False) -> str:
    out = [f"### {op.id}", "", f"*{_KINDS.get(op.kind, op.kind)}*. {op.description}", ""]
    if op.needs:
        out += ["Needs: " + ", ".join(f"`{n}`" for n in sorted(op.needs)) + ".", ""]
    out += ["| Argument | Type | Required | Default | Notes |", "| --- | --- | --- | --- | --- |"]
    for name, spec in op.args.items():
        default = f"`{json.dumps(spec['default'])}`" if "default" in spec else ""
        out.append(f"| `{name}` | {_cell(_type(spec))} | {'yes' if spec.get('required') else 'no'} | "
                   f"{default} | {_cell(_arg_notes(spec, op.id, name))} |")
    out += ["", "Output:", ""]
    if callable(op.output):
        out.append(_COMPUTED.get(op.id, "computed from the node's arguments"))
    else:
        rows = _fields(op.output)
        if rows:
            out += ["| Field | Type |", "| --- | --- |"]
            out += [f"| `{name}` | {_cell(kind)} |" for name, kind in rows]
        else:
            out.append("an object with the names you give it in its arguments")
    if op.example is not None and not compact:
        node = {"id": "NAME", "op": op.id, "args": op.example}
        out += ["", "Example:", "", "```json", json.dumps(node, indent=2, ensure_ascii=False), "```"]
    return "\n".join(out)


def render_op(op_id: str, compact: bool = False) -> str:
    return _render_op(CATALOG[op_id], compact)


def render_ops(compact: bool = False) -> str:
    return "\n\n".join(_render_op(op, compact) for op in CATALOG.values())


def render_errors(compact: bool = False) -> str:
    if compact:
        return "\n".join(f"- `{code}`: {ERRORS[code][1]}" for code in sorted(ERRORS))
    lines = ["| Code | What it means | How to fix it |", "| --- | --- | --- |"]
    for code in sorted(ERRORS):
        cause, fix = ERRORS[code]
        lines.append(f"| `{code}` | {_cell(cause)} | {_cell(fix)} |")
    return "\n".join(lines)


def render_switch(compact: bool = False) -> str:
    example = {"id": "route", "op": "switch", "routes": [
        {"when": {"left": {"$ref": "nodes.classify.urgency"}, "op": "eq", "right": "high"}, "go_to": "urgent"},
        {"otherwise": "normal"}]}
    out = [
        "### switch",
        "",
        "*control*. Chooses the next node. It is a node with `\"op\": \"switch\"` and `routes` instead of "
        "`args`; it has no output, so nothing can reference it.",
        "",
        "| Field | Type | Required | Notes |",
        "| --- | --- | --- | --- |",
        "| `id` | string | yes | the node's name |",
        "| `op` | string | yes | always `\"switch\"` |",
        "| `routes` | list | yes | `when` routes in order, then one final `otherwise` route |",
        "",
        "Routes, tried in order:",
        "",
        "- `{\"when\": CONDITION, \"go_to\": NODE_ID}`: the first route whose condition is true is taken.",
        "- `{\"otherwise\": NODE_ID}`: taken when no condition is true. It must be the last route.",
        "",
        "A condition is `{\"left\": VALUE, \"op\": OPERATOR, \"right\": VALUE}`. Operators:",
        "",
        "| Operator | True when |",
        "| --- | --- |",
    ]
    out += [f"| `{op}` | {text} |" for op, text in _SWITCH_OPERATORS]
    out += [
        "",
        "Combine conditions with `{\"any\": [...]}` (at least one is true), `{\"all\": [...]}` (all are true) "
        "and `{\"not\": CONDITION}`. They can nest up to 4 levels.",
        "",
        "Comparison is typed: numbers compare with numbers and strings with strings. `lt`, `lte`, `gt` and "
        "`gte` accept only numbers or strings, and `in` and `not_in` need a list on the right. A "
        "comparison between types that cannot match is rejected when the pipeline is checked "
        "(`type_mismatch`).",
    ]
    if not compact:
        out += ["", "Example:", "", "```json", json.dumps(example, indent=2), "```"]
    return "\n".join(out)


_BLOCKS = {"ops": render_ops, "switch": render_switch, "errors": render_errors,
           "ops-compact": lambda: render_ops(True), "switch-compact": lambda: render_switch(True),
           "errors-compact": lambda: render_errors(True)}


def _fill(text: str, required: tuple[str, ...] = ()) -> str:
    """Render every generated block into LF ``text``; a block in ``required`` that is missing is an error."""
    for name, render in _BLOCKS.items():
        pattern = re.compile(rf"(<!-- generated:{name} -->)[ \t]*\n?.*?\n?(<!-- /generated:{name} -->)", re.S)
        body = render()
        text, count = pattern.subn(lambda m, body=body: f"{m.group(1)}\n{body}\n{m.group(2)}", text)  # type: ignore[misc]
        if count == 0 and name in required:
            raise ValueError(f"the block generated:{name} could not be refreshed")
    return text


@lru_cache(maxsize=1)
def llm_guide() -> str:
    """The instructions for an LLM that writes pipelines: the packaged template with the compact blocks filled.

    One source for ``examples/pipelines/PIPELINE-LLM.md`` and the pipeline-designer agent's prompt.
    """
    template = files("deep_agents_demo.features.pipelines").joinpath("llm_guide.md").read_text(encoding="utf-8")
    return _fill(template.replace("\r\n", "\n"), REQUIRED["PIPELINE-LLM.md"])


def refresh(path: Path, required: tuple[str, ...] = REQUIRED["GUIDE.md"]) -> bool:
    """Rewrite the generated blocks of ``path``; True when the file changed.

    Every block in ``required`` must be present as a balanced marker pair, or ValueError names the file.
    The file keeps its line-ending style.
    """
    path = Path(path)
    with open(path, encoding="utf-8", newline="") as handle:
        raw = handle.read()
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    for name in required:
        opens, closes = text.count(f"<!-- generated:{name} -->"), text.count(f"<!-- /generated:{name} -->")
        if opens != 1 or closes != 1:
            raise ValueError(f"{path.name}: needs exactly one <!-- generated:{name} --> and one "
                             f"<!-- /generated:{name} --> (found {opens} and {closes})")
        if text.index(f"<!-- generated:{name} -->") > text.index(f"<!-- /generated:{name} -->"):
            raise ValueError(f"{path.name}: the markers of generated:{name} are in the wrong order")
    before = text
    text = _fill(text, required)
    if text == before:
        return False
    out = text.replace("\n", "\r\n") if crlf else text
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(out)
    return True


def write_llm_guide(path: Path) -> bool:
    """Write ``llm_guide()`` to ``path``, keeping the file's line-ending style; True when it changed."""
    path = Path(path)
    old = path.read_bytes() if path.exists() else b""
    text = llm_guide()
    new = (text.replace("\n", "\r\n") if b"\r\n" in old else text).encode("utf-8")
    if new == old:
        return False
    path.write_bytes(new)
    return True


def main() -> None:
    changed = []
    for name in FILES:
        path = EXAMPLES / name
        if name == "PIPELINE-LLM.md":
            if write_llm_guide(path):
                changed.append(name)
        elif refresh(path, REQUIRED[name]):
            changed.append(name)
    sys.stdout.write(("updated: " + ", ".join(changed) if changed else "nothing changed") + "\n")


if __name__ == "__main__":
    main()
