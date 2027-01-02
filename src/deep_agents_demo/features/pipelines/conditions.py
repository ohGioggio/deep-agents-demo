"""Conditions: {left, op, right} combined with any / all / not."""
from __future__ import annotations

from typing import Any
from collections.abc import Callable


class ConditionError(ValueError):
    pass


_COMPARE = {"lt": lambda a, b: a < b, "lte": lambda a, b: a <= b,
            "gt": lambda a, b: a > b, "gte": lambda a, b: a >= b}
_UNARY = ("is_null", "not_null")
_BINARY = ("eq", "ne", "in", "not_in") + tuple(_COMPARE)


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _equal(a: Any, b: Any) -> bool:
    if _number(a) and _number(b):
        return a == b
    if type(a) is not type(b):
        return False
    return a == b


def _ordered(op: str, a: Any, b: Any) -> bool:
    if (_number(a) and _number(b)) or (isinstance(a, str) and isinstance(b, str)):
        return _COMPARE[op](a, b)
    raise ConditionError(f"cannot compare {_kind(a)} {op} {_kind(b)}")


def _kind(v: Any) -> str:
    return "null" if v is None else type(v).__name__


def evaluate(condition: dict, resolve_operand: Callable[[Any], Any]) -> bool:
    if not isinstance(condition, dict):
        raise ConditionError("a condition must be an object")
    for combinator in ("any", "all"):
        if combinator in condition:
            items = condition[combinator]
            if set(condition) != {combinator} or not isinstance(items, list):
                raise ConditionError(f"'{combinator}' takes a list and nothing else")
            results = (evaluate(c, resolve_operand) for c in items)
            return any(results) if combinator == "any" else all(results)
    if "not" in condition:
        if set(condition) != {"not"}:
            raise ConditionError("'not' takes one condition and nothing else")
        return not evaluate(condition["not"], resolve_operand)
    op = condition.get("op")
    if "left" not in condition or op not in _UNARY + _BINARY:
        raise ConditionError(f"bad condition {condition!r}: need left and a known op")
    left = resolve_operand(condition["left"])
    if op in _UNARY:
        if "right" in condition:
            raise ConditionError(f"'{op}' takes no right operand")
        return (left is None) == (op == "is_null")
    if "right" not in condition:
        raise ConditionError(f"'{op}' needs a right operand")
    right = resolve_operand(condition["right"])
    if op in ("in", "not_in"):
        if not isinstance(right, list):
            raise ConditionError(f"'{op}' needs a list on the right, got {_kind(right)}")
        found = any(_equal(left, item) for item in right)
        return found == (op == "in")
    if op == "eq":
        return _equal(left, right)
    if op == "ne":
        return not _equal(left, right)
    return _ordered(op, left, right)


def condition_refs(condition: Any) -> list:
    """Every operand of the condition that is a $ref, in order."""
    refs: list = []

    def operand(v: Any) -> None:
        if isinstance(v, dict) and "$ref" in v:
            refs.append(v)

    def walk(c: Any) -> None:
        if not isinstance(c, dict):
            return
        for key in ("any", "all"):
            if isinstance(c.get(key), list):
                for sub in c[key]:
                    walk(sub)
        if "not" in c:
            walk(c["not"])
        if "left" in c:
            operand(c["left"])
        if "right" in c:
            operand(c["right"])

    walk(condition)
    return refs
