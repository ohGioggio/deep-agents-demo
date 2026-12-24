"""The pipeline validator: every save-time and run-time rule of the design (section 4).

`validate()` returns a list of Diagnostics (empty when the definition is good). `paths()` lists
the execution paths of a definition and is shared with the compiler.

A *path* here is one scenario: the nodes that run when each switch takes one of its branches
(parallel branches all run). Readiness rules ("has the producer surely run?") are judged over
all such scenarios.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .conditions import _BINARY, _COMPARE, _UNARY
from .definition import (Definition, DefinitionError, Diagnostic, InputSpec,
                         parse_definition)
from .rules import is_special, labels_problem, levels_problem, reserved_label
from .schema import check_schema
from .values import ValueResolutionError, ref_target, template_refs

MAX_PATHS = 10_000
MAX_CONDITION_DEPTH = 4
_FINISH_STATUSES = ("completed", "needs_input")
_FINISH_KEYS = {"status", "outputs"}
_LITERAL_SCHEMA_OPS = ("llm.extract@1", "llm.write@1")
# (op id, arg name) pairs whose value is a condition rather than a plain value
_CONDITION_ARGS = {("data.filter@1", "where")}
_LIMIT_ARGS = {("llm.summarize@1", "max_chars"), ("llm.write@1", "max_chars")}
_CLASSIFY_OPS = ("llm.classify@1", "decide.classify@1")
_SCALARS = ("string", "integer", "number", "boolean", "file")
_NUMERIC = ("integer", "number")


class TooComplex(ValueError):
    pass


# ---------------------------------------------------------------- scenarios


def _edges(d: Definition) -> list[tuple[tuple[str, ...], str, str | None]]:
    """(sources, target, switch) - `switch` is set for a route edge, which fires only when chosen."""
    edges: list = []
    for src, targets in d.next.items():
        if src in d.nodes and d.nodes[src].op != "switch":
            for t in dict.fromkeys(targets):
                if t in d.nodes:
                    edges.append(((src,), t, None))
    for node in d.nodes.values():
        if node.op == "switch":
            for t in _switch_targets(d, node.id):
                edges.append(((node.id,), t, node.id))
    for froms, to in d.after_all:
        if froms and to in d.nodes and all(f in d.nodes for f in froms):
            edges.append((tuple(dict.fromkeys(froms)), to, None))
    return edges


def _switch_targets(d: Definition, node_id: str) -> list[str]:
    targets: list[str] = []
    for route in d.nodes[node_id].routes:
        t = route.get("go_to", route.get("otherwise"))
        if isinstance(t, str) and t in d.nodes and t not in targets:
            targets.append(t)
    return targets


def _has_cycle(d: Definition) -> list[str] | None:
    succ: dict[str, list[str]] = {n: [] for n in d.nodes}
    for srcs, tgt, _ in _edges(d):
        for s in srcs:
            succ[s].append(tgt)
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(n: str) -> list[str] | None:
        state[n] = 1
        stack.append(n)
        for m in succ[n]:
            if state.get(m) == 1:
                return stack[stack.index(m):] + [m]
            if m not in state:
                found = visit(m)
                if found:
                    return found
        stack.pop()
        state[n] = 2
        return None

    for n in d.nodes:
        if n not in state:
            found = visit(n)
            if found:
                return found
    return None


class _Graph:
    """The node graph indexed for fast scenario building (nodes are bit positions)."""

    def __init__(self, d: Definition) -> None:
        self.names = list(d.nodes)
        self.idx = {n: i for i, n in enumerate(self.names)}
        n = len(self.names)
        self.start = self.idx[d.start]
        self.is_switch = [d.nodes[x].op == "switch" for x in self.names]
        self.targets: list[list[int]] = [[] for _ in range(n)]  # switch routes
        self.plain: list[list[int]] = [[] for _ in range(n)]  # next / route children, no barriers
        self.barrier_to = [self.idx[to] for froms, to in d.after_all
                           if froms and to in d.nodes and all(f in d.nodes for f in froms)]
        self.incoming: list[list[tuple[int, tuple[int, ...], int]]] = [[] for _ in range(n)]
        succ: list[set[int]] = [set() for _ in range(n)]
        indeg = [0] * n
        for srcs, tgt, sw in _edges(d):
            si = tuple(self.idx[s] for s in srcs)
            ti = self.idx[tgt]
            mask = 0
            for s in si:
                mask |= 1 << s
                if ti not in succ[s]:
                    succ[s].add(ti)
                    indeg[ti] += 1
            self.incoming[ti].append((mask, si, self.idx[sw] if sw is not None else -1))
            if sw is not None:
                self.targets[self.idx[sw]].append(ti)
        for src, targets in d.next.items():
            if src in d.nodes and not self.is_switch[self.idx[src]]:
                self.plain[self.idx[src]] = [self.idx[t] for t in dict.fromkeys(targets) if t in d.nodes]
        for i in range(n):
            if self.is_switch[i]:
                self.plain[i] = list(self.targets[i])
        self.order: list[int] = []
        ready = [i for i in range(n) if indeg[i] == 0]
        while ready:
            i = ready.pop()
            self.order.append(i)
            for t in succ[i]:
                indeg[t] -= 1
                if indeg[t] == 0:
                    ready.append(t)


@dataclass
class _Scenario:
    reached: int  # bit mask of the nodes that run
    anc: list  # per node: bit mask of the nodes that surely ran before it
    multi: list  # nodes started by more than one fired edge
    chosen: dict  # switch bit position -> the target it took


def _count_bound(g: _Graph) -> int:
    """An upper bound on the number of scenarios, by a DP over the DAG (no enumeration)."""
    memo: dict[int, int] = {}

    def count(i: int) -> int:
        if i in memo:
            return memo[i]
        kids = g.plain[i]
        if not kids:
            r = 1
        elif g.is_switch[i]:
            r = sum(count(k) for k in kids)
        else:
            r = 1
            for k in kids:
                r *= count(k)
        memo[i] = r
        return r

    total = count(g.start)
    for to in set(g.barrier_to):  # a barrier's target counts once, not once per source
        total *= count(to)
    return total


def _scenarios(d: Definition, cap: int = MAX_PATHS) -> tuple[_Graph, list[_Scenario]]:
    """Every scenario, each built in one topological pass. Raises TooComplex above the cap.

    The cheap bound is only an upper bound, so it is a fast path for the clearly small; above the
    cap the scenarios are counted exactly (the loop below stops at cap + 1)."""
    g = _Graph(d)
    out: list[_Scenario] = []
    prefix: list[list[int]] = []  # decisions [chosen option, option count], replayed depth first
    n = len(g.names)
    while True:
        reached = 1 << g.start
        anc = [0] * n
        multi: list[int] = []
        chosen: dict[int, int] = {}
        pos = 0
        for i in g.order:
            if i != g.start:
                fired = 0
                a = 0
                for srcmask, srcs, sw in g.incoming[i]:
                    if srcmask & ~reached:
                        continue
                    if sw >= 0 and chosen.get(sw) != i:
                        continue
                    fired += 1
                    a |= srcmask
                    for s in srcs:
                        a |= anc[s]
                if not fired:
                    continue
                reached |= 1 << i
                anc[i] = a
                if fired > 1:
                    multi.append(i)
            if g.is_switch[i]:
                options = g.targets[i] or [-1]
                if pos < len(prefix):
                    k = prefix[pos][0]
                else:
                    prefix.append([0, len(options)])
                    k = 0
                pos += 1
                chosen[i] = options[k]
        del prefix[pos:]
        out.append(_Scenario(reached, anc, multi, chosen))
        if len(out) > cap:
            raise TooComplex(f"more than {cap} paths")
        while prefix and prefix[-1][0] + 1 == prefix[-1][1]:
            prefix.pop()
        if not prefix:
            return g, out
        prefix[-1][0] += 1



def paths(definition: Definition) -> list[tuple[str, ...]]:
    """Every start-to-terminal path, choosing one branch per switch.

    A path lists the nodes that run in that scenario in an order that respects the edges
    (parallel branches all appear). Raises ValueError for a cyclic definition and TooComplex
    (a ValueError) above 10,000 paths.
    """
    if definition.start not in definition.nodes:
        return []
    if _has_cycle(definition):
        raise ValueError("the definition has a cycle")
    g, scenarios = _scenarios(definition)
    result: list[tuple[str, ...]] = []
    seen: set = set()
    for scn in scenarios:
        members = [i for i in range(len(g.names)) if scn.reached >> i & 1]
        members.sort(key=lambda i: (bin(scn.anc[i]).count("1"), i))
        path = tuple(g.names[i] for i in members)
        if path not in seen:
            seen.add(path)
            result.append(path)
    return result



# ---------------------------------------------------------------- types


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
            if node.op in _LITERAL_SCHEMA_OPS and isinstance(node.args.get("schema"), dict) \
                    and check_schema(node.args["schema"]):
                return None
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
                    self.add("type_mismatch", path, f"cannot look up a {left} in a list of {', '.join(sorted(kinds))}",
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


# ---------------------------------------------------------------- the rules


def validate(source: dict | str, *, catalog: dict | None = None,
             capabilities: frozenset[str] | None = None) -> list[Diagnostic]:
    if catalog is None:
        from .ops import CATALOG
        catalog = CATALOG
    try:
        d = parse_definition(source)
    except DefinitionError as exc:
        return list(exc.diagnostics)
    chk = _Checker(d, catalog)
    _check_control(chk)
    for node in d.nodes.values():
        _check_node(chk, node, capabilities)
    _check_end(chk)
    _check_graph(chk)
    return chk.diags


def _check_control(chk: _Checker) -> None:
    d = chk.d
    if d.start not in d.nodes:
        chk.add("unknown_node", "control.start", f"start '{d.start}' is not a node")
    for src, targets in d.next.items():
        if src not in d.nodes:
            chk.add("unknown_node", f"control.next.{src}", f"'{src}' is not a node")
        elif d.nodes[src].op == "switch":
            chk.add("invalid_route", f"control.next.{src}", f"'{src}' is a switch: it continues through its routes",
                    node=src)
        for t in targets:
            if t not in d.nodes:
                chk.add("unknown_node", f"control.next.{src}", f"'{t}' is not a node", node=src)
    for i, (froms, to) in enumerate(d.after_all):
        path = f"control.after_all[{i}]"
        if not froms:
            chk.add("invalid_control", path, "a barrier needs at least one 'from' node")
        for n in (*froms, to):
            if n not in d.nodes:
                chk.add("unknown_node", path, f"'{n}' is not a node")


def _check_node(chk: _Checker, node, capabilities) -> None:
    d = chk.d
    base = f"nodes[{chk.index[node.id]}]"
    ctx = ("node", node.id, node.id)
    if ":" in node.id or "|" in node.id or node.id in ("__start__", "__end__"):
        chk.add("reserved_name", f"{base}.id", f"'{node.id}' can't be a node id: rename it (no ':' or '|', "
                "and not __start__ or __end__)", node=node.id)
    if node.op == "switch":
        _check_switch(chk, node, base, ctx)
        return
    if node.routes:
        chk.add("invalid_route", f"{base}.routes", "only a switch has routes", node=node.id)
    op = chk.catalog.get(node.op)
    if op is None:
        chk.add("unknown_op", f"{base}.op", f"unknown op '{node.op}'",
                hint="ops: " + ", ".join(sorted(chk.catalog)) + ", switch", node=node.id)
        return
    if capabilities is not None and op.needs - capabilities:
        missing = sorted(op.needs - capabilities)
        if any(c in _CAPABILITY_PHRASES for c in missing):
            what = ", ".join(_CAPABILITY_PHRASES.get(c, c) for c in missing)
            chk.add("capability_unavailable", f"{base}.op", f"'{node.op}' needs {what}",
                    hint="enable it, or remove the node", node=node.id)
        else:
            chk.add("capability_unavailable", f"{base}.op",
                    f"'{node.op}' needs {', '.join(missing)}, which is not available here",
                    hint="enable it, or remove the node", node=node.id)
    for name in node.args:
        if name not in op.args:
            chk.add("unknown_arg", f"{base}.args.{name}", f"'{node.op}' has no argument '{name}'",
                    hint="arguments: " + ", ".join(op.args), node=node.id)
    for name, spec in op.args.items():
        if spec.get("required") and name not in node.args:
            chk.add("missing_arg", f"{base}.args", f"'{node.op}' needs argument '{name}'", node=node.id)
    for name, value in node.args.items():
        if name not in op.args:
            continue
        path = f"{base}.args.{name}"
        if (node.op, name) in _CONDITION_ARGS:
            chk.condition(value, path, ctx, allow_item=True)
        elif node.op in _LITERAL_SCHEMA_OPS and name == "schema":
            if not isinstance(value, dict):
                chk.add("type_mismatch", path, "the schema must be written out in the definition, not referenced",
                        node=node.id)
            else:
                for err in check_schema(value):
                    chk.add("invalid_schema", path, err, node=node.id)
        else:
            chk.walk(value, op.args[name], path, ctx)
        if node.op in _CLASSIFY_OPS and name == "labels":
            problem = labels_problem(value, written=True)
            if problem:
                chk.add("invalid_value", path, problem, node=node.id)
            elif node.op == "llm.classify@1" and reserved_label(value):
                chk.add("reserved_name", path, reserved_label(value), node=node.id)
        elif node.op == "decide.score@1" and name == "levels":
            problem = levels_problem(value, written=True)
            if problem:
                chk.add("invalid_value", path, problem, node=node.id)
        elif (node.op, name) in _LIMIT_ARGS and isinstance(value, int) and value < 0:
            chk.add("invalid_limit", path, f"{name} can't be negative; give a positive number or leave it out",
                    node=node.id)
        elif node.op == "report.render@1" and name == "sections" and isinstance(value, list):
            _check_sections(chk, node, value, path)


def _check_sections(chk: _Checker, node, sections: list, path: str) -> None:
    """A report's written-out sections: heading and value each, and no heading twice in JSON."""
    seen: set[str] = set()
    for i, section in enumerate(sections):
        if not isinstance(section, dict) or is_special(section):
            continue  # a type mismatch already, or only known at run time
        missing = [key for key in ("heading", "value") if key not in section]
        if missing:
            chk.add("invalid_section", f"{path}[{i}]", f"a report section needs 'heading' and 'value'; add "
                    f"{' and '.join(repr(m) for m in missing)}", node=node.id)
        heading = section.get("heading")
        if node.args.get("format") == "json" and isinstance(heading, str):
            if heading in seen:
                chk.add("duplicate_heading", f"{path}[{i}].heading", f"two sections are headed '{heading}' and a "
                        "JSON report keeps one value per heading; rename one", node=node.id)
            seen.add(heading)


# How a capability is named in the "needs" message, where "which is not available here" is not enough.
_CAPABILITY_PHRASES = {"decider": "a decision model (set DECIDER_ENABLED=true)"}


def _check_switch(chk: _Checker, node, base: str, ctx: tuple) -> None:
    routes = node.routes
    if node.args:
        chk.add("unknown_arg", f"{base}.args", "a switch takes no args, only routes", node=node.id)
    last = len(routes) - 1
    for j, route in enumerate(routes):
        rpath = f"{base}.routes[{j}]"
        if "otherwise" in route:
            if set(route) != {"otherwise"} or not isinstance(route["otherwise"], str):
                chk.add("invalid_route", rpath, "an otherwise route is {\"otherwise\": ID}", node=node.id)
                continue
            if j != last:
                chk.add("invalid_route", rpath, "the otherwise route must be the last", node=node.id)
            target = route["otherwise"]
        elif set(route) == {"when", "go_to"} and isinstance(route["go_to"], str):
            chk.condition(route["when"], f"{rpath}.when", ctx, allow_item=False)
            target = route["go_to"]
        else:
            chk.add("invalid_route", rpath, "a route is {\"when\": condition, \"go_to\": ID} or {\"otherwise\": ID}",
                    node=node.id)
            continue
        if target not in chk.d.nodes:
            chk.add("unknown_node", rpath, f"'{target}' is not a node", node=node.id)
    if not routes or "otherwise" not in routes[-1]:
        chk.add("switch_without_otherwise", f"{base}.routes", "the last route of a switch must be {\"otherwise\": ID}",
                node=node.id)


def _check_end(chk: _Checker) -> None:
    d = chk.d
    for name, value in d.outputs.items():
        chk.walk(value, None, f"outputs.{name}", ("end", None, None))
    for t, entry in d.finish.items():
        path = f"finish.{t}"
        if t not in d.nodes:
            chk.add("unknown_node", path, f"'{t}' is not a node")
            continue
        succ = any(t in srcs for srcs, _, _ in _edges(d))
        if succ or d.nodes[t].op == "switch":
            chk.add("not_terminal", path, f"'{t}' is not a terminal node", node=t)
        for key in entry:
            if key not in _FINISH_KEYS:
                chk.add("unknown_field", f"{path}.{key}", f"unknown finish field '{key}'", node=t)
        if entry.get("status", "completed") not in _FINISH_STATUSES:
            chk.add("invalid_finish", f"{path}.status", f"status must be one of {', '.join(_FINISH_STATUSES)}", node=t)
        outs = entry.get("outputs", {})
        if not isinstance(outs, dict):
            chk.add("invalid_finish", f"{path}.outputs", "outputs must be an object", node=t)
            continue
        for name, value in outs.items():
            chk.walk(value, None, f"{path}.outputs.{name}", ("finish", t, t))


def _check_graph(chk: _Checker) -> None:
    d = chk.d
    if d.start not in d.nodes:
        return
    edges = _edges(d)
    reach = {d.start}
    changed = True
    while changed:
        changed = False
        for srcs, tgt, _ in edges:
            if tgt not in reach and all(s in reach for s in srcs):
                reach.add(tgt)
                changed = True
    for n in d.nodes:
        if n not in reach:
            chk.add("unreachable", f"nodes[{chk.index[n]}]", f"node '{n}' can never run",
                    hint="connect it with next, a switch route or after_all, or remove it", node=n)
    has_succ = {s for srcs, _, _ in edges for s in srcs}
    if not any(n not in has_succ for n in reach):
        chk.add("no_terminal", "control", "no path ends at a terminal node")
    cycle = _has_cycle(d)
    if cycle:
        chk.add("cycle", "control", "the graph has a cycle: " + " -> ".join(cycle),
                hint="release 1 has no loops", node=cycle[0])
        return
    try:
        g, scenarios = _scenarios(d)
    except TooComplex:
        chk.add("too_complex", "control", f"the definition has more than {MAX_PATHS} paths",
                hint="split it into smaller pipelines")
        return
    _check_barriers(chk, g, scenarios)
    _check_joins(chk, g, scenarios)
    _check_one_ofs(chk, g, scenarios)
    _check_ready(chk, g, scenarios)


def _popcount(x: int) -> int:
    return bin(x).count("1")


def _check_barriers(chk: _Checker, g: _Graph, scenarios: list[_Scenario]) -> None:
    for i, (froms, to) in enumerate(chk.d.after_all):
        if not froms or to not in chk.d.nodes or not all(f in chk.d.nodes for f in froms):
            continue
        mask = 0
        for f in froms:
            mask |= 1 << g.idx[f]
        whole = _popcount(mask)
        counts = {_popcount(s.reached & mask) for s in scenarios}
        if whole not in counts:
            chk.add("barrier_across_branches", f"control.after_all[{i}]",
                    "these nodes can never all run on one path (they lie on different switch branches)",
                    hint="put the barrier after the switch's branches have joined", node=to)
        elif any(0 < c < whole for c in counts):
            chk.add("barrier_across_branches", f"control.after_all[{i}]",
                    f"on some paths only part of {list(froms)} runs, so '{to}' would wait forever",
                    hint="wait only for nodes that always run together", node=to)


def _check_joins(chk: _Checker, g: _Graph, scenarios: list[_Scenario]) -> None:
    flagged: set = set()
    for scn in scenarios:
        flagged.update(scn.multi)
    for i in sorted(flagged):
        tgt = g.names[i]
        chk.add("join_not_exclusive", f"nodes[{chk.index[tgt]}]",
                f"'{tgt}' has several incoming edges that can run together, so it would run more than once",
                hint="join parallel branches with control.after_all, not several next edges", node=tgt)


def _possible(d: Definition, g: _Graph, scenarios: list[_Scenario]) -> list[_Scenario]:
    """The scenarios that can happen: switches with the same conditions take the same route."""
    same: dict[str, dict] = {}  # conditions -> {switch: {target: the routes that lead to it}}
    for node in d.nodes.values():
        whens = json.dumps([r["when"] for r in node.routes if "when" in r], sort_keys=True)
        if node.op != "switch" or "one_of" in whens:  # a one_of can read differently later in a run
            continue
        routes = same.setdefault(whens, {}).setdefault(g.idx[node.id], {})
        for i, route in enumerate(node.routes):
            target = route.get("go_to", route.get("otherwise"))
            if isinstance(target, str) and target in g.idx:
                routes.setdefault(g.idx[target], set()).add(i)

    def agree(s: _Scenario, group: dict) -> bool:
        taken = [routes.get(s.chosen[i], set()) for i, routes in group.items() if i in s.chosen]
        return not taken or bool(set.intersection(*taken))

    return [s for s in scenarios if all(agree(s, group) for group in same.values())]


def _check_one_ofs(chk: _Checker, g: _Graph, scenarios: list[_Scenario]) -> None:
    possible = {s.reached for s in _possible(chk.d, g, scenarios)}
    reached_sets = {s.reached for s in scenarios}  # scenarios often share a node set
    for one in chk.one_ofs:
        path, names = one.path, one.names
        consumer = one.consumer if one.kind == "node" else None
        mask = 0
        for nm in names:
            mask |= 1 << g.idx[nm]
        both = next((r & mask for r in reached_sets if (r & mask) & ((r & mask) - 1)), None)
        if both is not None:
            clash = [g.names[i] for i in range(len(g.names)) if both >> i & 1][:2]
            chk.add("one_of_not_exclusive", path,
                    f"'{clash[0]}' and '{clash[1]}' can both run, so one_of cannot choose between them",
                    hint="one_of is for alternatives on different branches of one switch", node=consumer)
        elif len(set(names)) < len(names) and any(r & mask for r in reached_sets):
            chk.add("one_of_not_exclusive", path, "the same node is listed twice", node=consumer)
        elif one.covering:
            unless = 0
            for nm in one.unless:
                unless |= 1 << g.idx[nm]
            reader = 0 if one.consumer is None else 1 << g.idx[one.consumer]
            if any(not r & mask and not r & unless and r & reader == reader for r in possible):
                chk.add("one_of_incomplete", path, "on some paths none of the alternatives runs; add an "
                        "alternative for every branch, or an 'else' value", node=consumer)


def _check_ready(chk: _Checker, g: _Graph, scenarios: list[_Scenario]) -> None:
    pending = {}
    for use in chk.uses:
        pending.setdefault((use.path, use.target), use)
    for scn in scenarios:
        if not pending:
            break
        reached, anc = scn.reached, scn.anc
        for key, use in list(pending.items()):
            t = g.idx[use.target]
            tbit = 1 << t
            if use.kind == "end":
                bad = not reached & tbit and not use.alt
            else:
                c = g.idx[use.consumer]
                if not reached >> c & 1 or (use.alt and not reached & tbit):
                    bad = False
                else:
                    bad = not anc[c] & tbit and not (use.kind == "finish" and t == c)
            if bad:
                del pending[key]
                where = "at the end" if use.kind == "end" else f"before '{use.consumer}'"
                chk.add("not_ready", use.path,
                        f"node '{use.target}' has not surely run {where} on every path",
                        hint="wrap it in one_of with its sibling branches, or reference a node that always runs earlier",
                        node=use.consumer if use.kind != "end" else None)
