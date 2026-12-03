"""The pipeline definition (schema_version 1): its dataclasses and a shape-only parser.

Graph rules and op checks belong to the validator, not here.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}\Z")
INPUT_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
SCHEMA_VERSION = 1
MAX_NODES = 50
MAX_INPUTS = 20
MAX_JSON = 64 * 1024

INPUT_TYPES = ("string", "integer", "number", "boolean", "enum", "list", "file")
_TOP_KEYS = {"schema_version", "description", "inputs", "nodes", "control", "outputs", "finish"}
_NODE_KEYS = {"id", "op", "args", "routes"}
_CONTROL_KEYS = {"start", "next", "after_all"}
_INPUT_KEYS = {"type", "required", "default", "minimum", "maximum", "min_length", "max_length",
               "values", "items", "max_items", "description"}


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


MISSING: Any = _Missing()


@dataclass(frozen=True)
class Diagnostic:
    code: str
    path: str
    message: str
    hint: str = ""
    node: str | None = None


class DefinitionError(ValueError):
    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = list(diagnostics)
        super().__init__("; ".join(f"{d.path or '$'}: {d.message}" for d in self.diagnostics))


@dataclass(frozen=True)
class InputSpec:
    name: str
    type: str
    required: bool = False
    default: Any = MISSING
    minimum: float | None = None
    maximum: float | None = None
    min_length: int | None = None
    max_length: int | None = None
    values: tuple = ()
    items: str | None = None
    max_items: int | None = None
    description: str = ""


@dataclass(frozen=True)
class NodeSpec:
    id: str
    op: str
    args: dict
    routes: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Definition:
    raw: dict
    description: str
    inputs: dict[str, InputSpec]
    nodes: dict[str, NodeSpec]
    start: str
    next: dict[str, tuple[str, ...]]
    after_all: tuple[tuple[tuple[str, ...], str], ...]
    outputs: dict
    finish: dict[str, dict]


def canonical_json(raw: dict) -> str:
    return json.dumps(raw, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


class _Diags:
    def __init__(self) -> None:
        self.items: list[Diagnostic] = []

    def add(self, code: str, path: str, message: str, hint: str = "", node: str | None = None):
        self.items.append(Diagnostic(code, path, message, hint, node))

    def raise_if_any(self) -> None:
        if self.items:
            raise DefinitionError(self.items)


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def parse_definition(source: dict | str) -> Definition:
    diags = _Diags()
    if isinstance(source, str):
        if len(source.encode("utf-8")) > MAX_JSON:
            diags.add("too_large", "", f"the definition is larger than {MAX_JSON} bytes")
            diags.raise_if_any()
        try:
            raw = json.loads(source)
        except ValueError as exc:
            diags.add("invalid_json", "", f"not valid JSON: {exc}")
            diags.raise_if_any()
    else:
        raw = source
        try:
            size = len(json.dumps(raw, ensure_ascii=False).encode("utf-8"))
        except (TypeError, ValueError) as exc:
            diags.add("invalid_json", "", f"not JSON-serialisable: {exc}")
            diags.raise_if_any()
        if size > MAX_JSON:
            diags.add("too_large", "", f"the definition is larger than {MAX_JSON} bytes")
            diags.raise_if_any()
    if not isinstance(raw, dict):
        diags.add("invalid_type", "", "the definition must be a JSON object")
        diags.raise_if_any()

    for key in raw:
        if key not in _TOP_KEYS:
            diags.add("unknown_field", str(key), f"unknown top-level field '{key}'",
                      hint="allowed: " + ", ".join(sorted(_TOP_KEYS)))
    for key in ("schema_version", "nodes", "control"):
        if key not in raw:
            diags.add("missing_field", key, f"missing '{key}'")
    version = raw.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION or isinstance(version, bool):
        diags.add("unsupported_schema_version", "schema_version",
                  f"schema_version must be {SCHEMA_VERSION}, got {version!r}")

    description = raw.get("description", "")
    if not isinstance(description, str):
        diags.add("invalid_type", "description", "description must be a string")
        description = ""

    inputs = _parse_inputs(raw.get("inputs", {}), diags)
    nodes = _parse_nodes(raw.get("nodes", []), diags)
    start, nxt, after_all = _parse_control(raw.get("control", {}), diags) \
        if "control" in raw else ("", {}, ())

    outputs = raw.get("outputs", {})
    if not isinstance(outputs, dict):
        diags.add("invalid_type", "outputs", "outputs must be an object")
        outputs = {}
    finish = raw.get("finish", {})
    if not isinstance(finish, dict):
        diags.add("invalid_type", "finish", "finish must be an object")
        finish = {}
    else:
        for node_id, entry in finish.items():
            if not isinstance(entry, dict):
                diags.add("invalid_type", f"finish.{node_id}", "a finish entry must be an object")

    diags.raise_if_any()
    return Definition(raw=raw, description=description, inputs=inputs, nodes=nodes, start=start,
                      next=nxt, after_all=after_all, outputs=outputs, finish=finish)


def _parse_inputs(value: Any, diags: _Diags) -> dict[str, InputSpec]:
    if not isinstance(value, dict):
        diags.add("invalid_type", "inputs", "inputs must be an object")
        return {}
    if len(value) > MAX_INPUTS:
        diags.add("too_many_inputs", "inputs", f"at most {MAX_INPUTS} inputs, got {len(value)}")
    out: dict[str, InputSpec] = {}
    for name, spec in value.items():
        path = f"inputs.{name}"
        if not INPUT_NAME_RE.fullmatch(str(name)):
            diags.add("invalid_name", path, f"'{name}' is not a valid input name",
                      hint="letters, digits and underscores, not starting with a digit")
        if not isinstance(spec, dict):
            diags.add("invalid_type", path, "an input must be an object")
            continue
        for key in spec:
            if key not in _INPUT_KEYS:
                diags.add("unknown_field", f"{path}.{key}", f"unknown input field '{key}'")
        if "type" not in spec:
            diags.add("missing_field", f"{path}.type", "missing 'type'")
            continue
        if spec["type"] not in INPUT_TYPES:
            diags.add("invalid_input_type", f"{path}.type", f"unknown input type {spec['type']!r}",
                      hint="one of: " + ", ".join(INPUT_TYPES))
            continue
        if not _check_input_fields(path, spec, diags):
            continue
        item = InputSpec(
            name=name, type=spec["type"], required=spec.get("required", False),
            default=spec.get("default", MISSING), minimum=spec.get("minimum"),
            maximum=spec.get("maximum"), min_length=spec.get("min_length"),
            max_length=spec.get("max_length"), values=tuple(spec.get("values", ())),
            items=spec.get("items"), max_items=spec.get("max_items"),
            description=spec.get("description", ""))
        if item.default is not MISSING:
            _check_default(path, item, diags)
        out[name] = item
    return out


def _parse_nodes(value: Any, diags: _Diags) -> dict[str, NodeSpec]:
    if not isinstance(value, list):
        diags.add("invalid_type", "nodes", "nodes must be a list")
        return {}
    if len(value) > MAX_NODES:
        diags.add("too_many_nodes", "nodes", f"at most {MAX_NODES} nodes, got {len(value)}")
    out: dict[str, NodeSpec] = {}
    for i, node in enumerate(value):
        path = f"nodes[{i}]"
        if not isinstance(node, dict):
            diags.add("invalid_type", path, "a node must be an object")
            continue
        if "for_each" in node:
            diags.add("not_supported", f"{path}.for_each", "for_each is not supported",
                      hint="release 1 has no loops", node=node.get("id") if isinstance(node.get("id"), str) else None)
        for key in node:
            if key not in _NODE_KEYS and key != "for_each":
                diags.add("unknown_field", f"{path}.{key}", f"unknown node field '{key}'")
        ok = True
        for key in ("id", "op"):
            if key not in node:
                diags.add("missing_field", f"{path}.{key}", f"missing '{key}'")
                ok = False
            elif not isinstance(node[key], str) or not node[key]:
                diags.add("invalid_type", f"{path}.{key}", f"'{key}' must be a non-empty string")
                ok = False
        args = node.get("args", {})
        if not isinstance(args, dict):
            diags.add("invalid_type", f"{path}.args", "args must be an object")
            ok = False
        routes = node.get("routes", [])
        if not isinstance(routes, list) or not all(isinstance(r, dict) for r in routes):
            diags.add("invalid_type", f"{path}.routes", "routes must be a list of objects")
            ok = False
        if not ok:
            continue
        if node["id"] in out:
            diags.add("duplicate_node", f"{path}.id", f"duplicate node id '{node['id']}'",
                      node=node["id"])
            continue
        out[node["id"]] = NodeSpec(node["id"], node["op"], args, tuple(routes))
    return out


def _parse_control(value: Any, diags: _Diags):
    if not isinstance(value, dict):
        diags.add("invalid_type", "control", "control must be an object")
        return "", {}, ()
    for key in value:
        if key not in _CONTROL_KEYS:
            diags.add("unknown_field", f"control.{key}", f"unknown control field '{key}'")
    start = value.get("start", "")
    if "start" not in value:
        diags.add("missing_field", "control.start", "missing 'start'")
    elif not isinstance(start, str) or not start:
        diags.add("invalid_type", "control.start", "start must be a node id")
        start = ""
    nxt: dict[str, tuple[str, ...]] = {}
    raw_next = value.get("next", {})
    if not isinstance(raw_next, dict):
        diags.add("invalid_type", "control.next", "next must be an object")
    else:
        for src, targets in raw_next.items():
            if not _is_str_list(targets):
                diags.add("invalid_type", f"control.next.{src}", "targets must be a list of node ids")
                continue
            nxt[src] = tuple(targets)
    after: list[tuple[tuple[str, ...], str]] = []
    raw_after = value.get("after_all", [])
    if not isinstance(raw_after, list):
        diags.add("invalid_type", "control.after_all", "after_all must be a list")
    else:
        for i, entry in enumerate(raw_after):
            path = f"control.after_all[{i}]"
            if not isinstance(entry, dict):
                diags.add("invalid_type", path, "a barrier must be an object")
                continue
            for key in entry:
                if key not in ("from", "to"):
                    diags.add("unknown_field", f"{path}.{key}", f"unknown barrier field '{key}'")
            for key in ("from", "to"):
                if key not in entry:
                    diags.add("missing_field", f"{path}.{key}", f"missing '{key}'")
            if "from" in entry and "to" in entry:
                if not _is_str_list(entry["from"]) or not isinstance(entry["to"], str):
                    diags.add("invalid_type", path, "'from' must be a list and 'to' a node id")
                else:
                    after.append((tuple(entry["from"]), entry["to"]))
    return start, nxt, tuple(after)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_input_fields(path: str, spec: dict, diags: _Diags) -> bool:
    ok = True

    def bad(key: str, want: str) -> None:
        nonlocal ok
        ok = False
        diags.add("invalid_type", f"{path}.{key}", f"'{key}' must be {want}")

    if "required" in spec and not isinstance(spec["required"], bool):
        bad("required", "true or false")
    if "description" in spec and not isinstance(spec["description"], str):
        bad("description", "a string")
    for key in ("minimum", "maximum"):
        if key in spec and (isinstance(spec[key], bool) or not isinstance(spec[key], (int, float))):
            bad(key, "a number")
    for key in ("min_length", "max_length", "max_items"):
        if key in spec and (not _is_int(spec[key]) or spec[key] < 0):
            bad(key, "a non-negative integer")
    if "values" in spec and not isinstance(spec["values"], list):
        bad("values", "a list")
    if spec["type"] == "enum" and not spec.get("values"):
        ok = False
        diags.add("missing_field", f"{path}.values", "an enum input needs 'values'")
    if "items" in spec and spec["items"] not in ("string", "integer", "number", "boolean"):
        bad("items", "one of string, integer, number, boolean")
    if spec["type"] == "list" and "items" not in spec:
        ok = False
        diags.add("missing_field", f"{path}.items", "a list input needs 'items'")
    return ok


def _check_default(path: str, item: InputSpec, diags: _Diags) -> None:
    from .values import InputError, check_input
    if item.type == "file":
        diags.add("invalid_default", f"{path}.default", "a file input cannot have a default")
        return
    try:
        check_input(item, item.default)
    except InputError as exc:
        diags.add("invalid_default", f"{path}.default", str(exc))
