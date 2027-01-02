"""What the validator's rules work with: the diagnostics so far, and the checks of one reference,
value or condition, with the types they compare.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .conditions import _BINARY, _COMPARE, _UNARY
from .definition import Definition, Diagnostic, InputSpec
from .values import ValueResolutionError, ref_target, template_refs

MAX_CONDITION_DEPTH = 4
_NUMERIC = ("integer", "number")


def _literal_type(v: Any) -> str | None:
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return None


def _compatible(have: str | None, want: str | None) -> bool:
    if have is None or want is None or have == want:
        return True
    if have == "integer" and want == "number":
        return True
    return {have, want} == {"file", "string"}


def _comparable(a: str | None, b: str | None) -> bool:
    return a is None or b is None or a == b or {a, b} <= set(_NUMERIC) or {a, b} == {"file", "string"}


def _input_schema(spec: InputSpec) -> dict:
    if spec.type == "enum":
        return {"type": "string"}
    if spec.type == "list":
        return {"type": "array", "items": {"type": spec.items}}
    return {"type": spec.type}


@dataclass
class _Use:
    kind: str  # "node" | "end" | "finish"
    consumer: str | None
    target: str
    path: str
    alt: bool = False


@dataclass
class _OneOf:
    path: str
    kind: str  # "node" | "end" | "finish", as in _Use
    consumer: str | None
    names: list[str]
    covering: bool  # it has no else, so one alternative must have run
    unless: tuple[str, ...]  # inside an else: read only when none of these ran


class _Checker:
    def __init__(self, d: Definition, catalog: dict) -> None:
        self.d = d
        self.catalog = catalog
        self.diags: list[Diagnostic] = []
        self.uses: list[_Use] = []
        self.one_ofs: list[_OneOf] = []
        self.unless: tuple[str, ...] = ()  # the alternatives of the one_ofs whose else we are in
        self.index = {n: i for i, n in enumerate(d.nodes)}

    def add(self, code, path, message, hint="", node=None):
        self.diags.append(Diagnostic(code, path, message, hint, node))

    # -- references

    def node_output(self, node_id: str) -> dict | None:
        node = self.d.nodes[node_id]
        op = self.catalog.get(node.op)
        if op is None:
            return None
        out = op.output
        if callable(out):
            try:
                return out(node.args)
            except Exception:  # noqa: BLE001 - an op's output function must not break validation
                return None
        return out

    def ref(self, text: Any, path: str, ctx: tuple, allow_item: bool, alt: bool = False,
            template: bool = False) -> str | None:
        """Check one reference; return its type (None when unknown)."""
        consumer_kind, consumer, node = ctx
        if isinstance(text, str) and text.startswith("item."):
            if not allow_item:
                self.add("unknown_ref", path, f"'{text}' is only valid in a data.filter 'where' condition",
                         node=node)
            return None
        try:
            target = ref_target({"$ref": text})
        except ValueResolutionError as exc:
            self.add("unknown_ref", path, str(exc), node=node)
            return None
        assert target is not None  # it is a $ref
        kind, name, fields = target
        if kind == "inputs":
            spec = self.d.inputs.get(name)
            if spec is None:
                self.add("unknown_ref", path, f"no input '{name}'",
                         hint="inputs: " + (", ".join(self.d.inputs) or "none"), node=node)
                return None
            if fields:
                self.add("unknown_ref", path, f"input '{name}' is a plain value and has no fields", node=node)
                return None
            schema: dict | None = _input_schema(spec)
        else:
            if name not in self.d.nodes:
                self.add("unknown_ref", path, f"no node '{name}'", hint="nodes: " + ", ".join(self.d.nodes),
                         node=node)
                return None
            if self.d.nodes[name].op == "switch":
                self.add("unknown_ref", path, f"'{name}' is a switch and has no result", node=node)
                return None
            self.uses.append(_Use(consumer_kind, consumer, name, path, alt))
            schema = self.node_output(name)
            walked: list[str] = []
            for f in fields:
                if schema is None or not schema:
                    schema = None
                    break
                if schema.get("type") != "object":
                    self.add("unknown_ref", path,
                             f"nodes.{name}{''.join('.' + w for w in walked)} is not an object, so it has no field '{f}'",
                             node=node)
                    return None
                props = schema.get("properties")
                if props is None:
                    schema = None
                    break
                if f not in props:
                    self.add("unknown_ref", path, f"nodes.{name}{''.join('.' + w for w in walked)} has no field '{f}'",
                             hint="fields: " + (", ".join(props) or "none"), node=node)
                    return None
                schema = props[f]
                walked.append(f)
        kind_ = schema.get("type") if isinstance(schema, dict) and not schema.get("any_use") else None
        if template and kind_ in ("object", "array"):
            self.add("type_mismatch", path, f"only scalars can be interpolated into a $template, '{text}' is an {kind_}",
                     node=node)
        return kind_

    # -- values

    def check_type(self, have: str | None, want: dict | None, path: str, node: str | None) -> None:
        wtype = want.get("type") if isinstance(want, dict) else None
        if not _compatible(have, wtype):
            self.add("type_mismatch", path, f"expected {wtype}, got {have}", node=node)

    def walk(self, value: Any, want: dict | None, path: str, ctx: tuple, allow_item: bool = False) -> str | None:
        node = ctx[2]
        if isinstance(value, dict):
            keys = set(value)
            if "$ref" in value:
                if keys != {"$ref"}:
                    self.add("invalid_value", path, "a $ref takes nothing else", node=node)
                    return None
                have = self.ref(value["$ref"], path, ctx, allow_item)
                self.check_type(have, want, path, node)
                return have
            if "$template" in value:
                text = value["$template"]
                if keys != {"$template"} or not isinstance(text, str):
                    self.add("invalid_value", path, "a $template takes one string and nothing else", node=node)
                    return "string"
                try:
                    refs = template_refs(text)
                except ValueResolutionError as exc:
                    self.add("invalid_template", path, str(exc), node=node)
                    return "string"
                for kind, name, fields in refs:
                    self.ref(".".join((kind, name) + fields), path, ctx, allow_item, template=True)
                self.check_type("string", want, path, node)
                return "string"
            if "one_of" in value:
                return self.one_of(value, want, path, ctx)
            wtype = want.get("type") if isinstance(want, dict) else None
            if not _compatible("object", wtype):
                self.add("type_mismatch", path, f"expected {wtype}, got object", node=node)
            props = want.get("properties") if isinstance(want, dict) else None
            for k, v in value.items():
                self.walk(v, props.get(k) if isinstance(props, dict) else None, f"{path}.{k}", ctx, allow_item)
            return "object"
        if isinstance(value, list):
            wtype = want.get("type") if isinstance(want, dict) else None
            if not _compatible("array", wtype):
                self.add("type_mismatch", path, f"expected {wtype}, got array", node=node)
            items = want.get("items") if isinstance(want, dict) else None
            for i, v in enumerate(value):
                self.walk(v, items if isinstance(items, dict) else None, f"{path}[{i}]", ctx, allow_item)
            return "array"
        have = _literal_type(value)
        self.check_type(have, want, path, node)
        if isinstance(want, dict) and "enum" in want and value not in want["enum"]:
            self.add("type_mismatch", path, f"must be one of {want['enum']}, got {value!r}", node=node)
        return have

    def one_of(self, value: dict, want: dict | None, path: str, ctx: tuple) -> str | None:
        node = ctx[2]
        alts = value["one_of"]
        if set(value) - {"one_of", "else"} or not isinstance(alts, list) or not alts:
            self.add("invalid_value", path, "one_of takes a list of node references and an optional else", node=node)
            return None
        names: list[str] = []
        types: list[str | None] = []
        for i, alt in enumerate(alts):
            apath = f"{path}.one_of[{i}]"
            try:
                target = ref_target(alt)
            except ValueResolutionError as exc:
                self.add("unknown_ref", apath, str(exc), node=node)
                continue
            if target is None or target[0] != "nodes":
                self.add("invalid_value", apath, "every one_of alternative must be a $ref to a node", node=node)
                continue
            have = self.ref(alt["$ref"], apath, ctx, False, alt=True)
            self.check_type(have, want, apath, node)
            types.append(have)
            if target[1] in self.d.nodes:
                names.append(target[1])
        covering = "else" not in value and len(names) == len(alts)
        self.one_ofs.append(_OneOf(path, ctx[0], ctx[1], names, covering, self.unless))
        if "else" in value:
            outer, self.unless = self.unless, self.unless + tuple(names)
            types.append(self.walk(value["else"], want, f"{path}.else", ctx))
            self.unless = outer
        return types[0] if types and all(t == types[0] for t in types) else None

    # -- arguments

    def walk_arg(self, node, name: str, value: Any, path: str) -> None:
        """The usual check of an argument: its value against what the node's op declares for it."""
        self.walk(value, self.catalog[node.op].args[name], path, ("node", node.id, node.id))

    # -- conditions

    def condition(self, cond: Any, path: str, ctx: tuple, allow_item: bool) -> None:
        node = ctx[2]
        if _depth(cond) > MAX_CONDITION_DEPTH:
            self.add("condition_too_deep", path, f"conditions can nest at most {MAX_CONDITION_DEPTH} levels",
                     hint="flatten it with any / all", node=node)
            return
        self._condition(cond, path, ctx, allow_item)

    def _condition(self, cond: Any, path: str, ctx: tuple, allow_item: bool) -> None:
        node = ctx[2]
        if not isinstance(cond, dict):
            self.add("invalid_condition", path, "a condition must be an object", node=node)
            return
        for combinator in ("any", "all"):
            if combinator in cond:
                items = cond[combinator]
                if set(cond) != {combinator} or not isinstance(items, list) or not items:
                    self.add("invalid_condition", path, f"'{combinator}' takes a non-empty list and nothing else",
                             node=node)
                    return
                for i, sub in enumerate(items):
                    self._condition(sub, f"{path}.{combinator}[{i}]", ctx, allow_item)
                return
        if "not" in cond:
            if set(cond) != {"not"}:
                self.add("invalid_condition", path, "'not' takes one condition and nothing else", node=node)
                return
            self._condition(cond["not"], f"{path}.not", ctx, allow_item)
            return
        op = cond.get("op")
        extra = set(cond) - {"left", "op", "right"}
        if "left" not in cond or op not in _UNARY + _BINARY or extra:
            self.add("invalid_condition", path, "a condition needs left, a known op, and right when the op takes one",
                     hint="ops: " + ", ".join(_BINARY + _UNARY), node=node)
            return
        if op in _UNARY:
            self.walk(cond["left"], None, f"{path}.left", ctx, allow_item)
            if "right" in cond:
                self.add("invalid_condition", path, f"'{op}' takes no right operand", node=node)
            return
        if "right" not in cond:
            self.add("invalid_condition", path, f"'{op}' needs a right operand", node=node)
            return
        left = self.walk(cond["left"], None, f"{path}.left", ctx, allow_item)
        right = self.walk(cond["right"], None, f"{path}.right", ctx, allow_item)
        if op in _COMPARE:
            for side, t in (("left", left), ("right", right)):
                if t is not None and t not in _NUMERIC and t != "string":
                    self.add("type_mismatch", f"{path}.{side}", f"'{op}' compares numbers or strings, got {t}", node=node)
            if not (left is None or right is None or (left in _NUMERIC and right in _NUMERIC) or left == right):
                self.add("type_mismatch", path, f"cannot compare {left} {op} {right}", node=node)
        elif op in ("in", "not_in"):
            if right is not None and right != "array":
                self.add("type_mismatch", f"{path}.right", f"'{op}' needs a list on the right, got {right}", node=node)
            elif isinstance(cond["right"], list):
                kinds = {_literal_type(v) for v in cond["right"]} - {None}
                if left is not None and kinds and not all(_comparable(left, k) for k in kinds):
                    self.add("type_mismatch", path, f"cannot look up a {left} in a list of {', '.join(sorted(map(str, kinds)))}",
                             node=node)
        elif not _comparable(left, right):
            self.add("type_mismatch", path, f"cannot compare {left} {op} {right}", node=node)


def _depth(cond: Any) -> int:
    if not isinstance(cond, dict):
        return 1
    for combinator in ("any", "all"):
        if isinstance(cond.get(combinator), list):
            return 1 + max((_depth(c) for c in cond[combinator]), default=0)
    if "not" in cond:
        return 1 + _depth(cond["not"])
    return 1
