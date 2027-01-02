"""The pipeline validator: every save-time and run-time rule of the design (section 4).

`validate()` returns a list of Diagnostics (empty when the definition is good). The graph and
its scenarios are in `graph.py`; what the rules check with is in `checker.py`.

Readiness rules ("has the producer surely run?") are judged over all scenarios.
"""
from __future__ import annotations

from typing import Any

from .checker import _Checker
from .definition import DefinitionError, Diagnostic, parse_definition
from .graph import (
    MAX_PATHS,
    TooComplex,
    _edges,
    _Graph,
    _has_cycle,
    _possible,
    _Scenario,
    _scenarios,
)

_FINISH_STATUSES = ("completed", "needs_input")
_FINISH_KEYS = {"status", "outputs"}
_SCALARS = ("string", "integer", "number", "boolean", "file")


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
        if name in op.args:
            check = op.check or _Checker.walk_arg
            check(chk, node, name, value, f"{base}.args.{name}")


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
    pending: dict[tuple, Any] = {}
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
