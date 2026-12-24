"""A definition's graph: its edges, its cycles and its scenarios.

A *path* here is one scenario: the nodes that run when each switch takes one of its branches
(parallel branches all run). `paths()` lists the execution paths of a definition and is shared
with the compiler.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .definition import Definition

MAX_PATHS = 10_000


class TooComplex(ValueError):
    pass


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
