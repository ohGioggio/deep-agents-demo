"""Rules about classify labels and score levels, one for both `check` and the ops.

With ``written=True`` the value is as written in a definition: the parts that are only known at run
time (``$ref``, ``$template``, ``one_of``) are left to the op, which calls the same rule on the values.
"""
from __future__ import annotations

from typing import Any

from .schema import unusable_name

LEVELS = (2, 10)  # LangChain enforces only the minimum
RESERVED_LABELS = ("reason", "confidence")  # llm.classify answers with these fields itself
_SPECIAL = ("$ref", "$template", "one_of")


def is_special(value: Any) -> bool:
    """True for a value written as a reference, template or choice."""
    return isinstance(value, dict) and any(key in value for key in _SPECIAL)


def _text(value: Any, written: bool) -> bool:
    return (written and is_special(value)) or (isinstance(value, str) and bool(value))


def labels_problem(labels: Any, *, written: bool = False) -> str | None:
    """field -> a non-empty list of non-empty strings."""
    if written and is_special(labels):
        return None
    if not isinstance(labels, dict) or not labels:
        return "labels must be an object with at least one field, for example {\"urgency\": [\"high\", \"low\"]}"
    for name, values in labels.items():
        if written and is_special(values) and "$template" not in values:  # a template is never a list
            continue
        if not isinstance(values, list) or not values or not all(_text(v, written) for v in values):
            return f"labels.{name} must be a non-empty list of strings"
    return None


def reserved_label(labels: Any) -> str | None:
    """Why a field name of llm.classify's labels can't be used (its answers are one flat object)."""
    if not isinstance(labels, dict) or is_special(labels):
        return None
    for name in labels:
        if name in RESERVED_LABELS or unusable_name(name):
            return f"labels.{name}: '{name}' is a reserved name; call the field something else"
    return None


def levels_problem(levels: Any, *, written: bool = False) -> str | None:
    """2 to 10 non-empty strings."""
    if written and not isinstance(levels, list):
        return None
    wrong = "levels must be a list of non-empty strings"
    if not isinstance(levels, list):
        return wrong
    # As written, an item that is not text is a reference, or already a type mismatch.
    if any(v == "" if written else not (isinstance(v, str) and v) for v in levels):
        return wrong
    if not LEVELS[0] <= len(levels) <= LEVELS[1]:
        return f"levels needs {LEVELS[0]} to {LEVELS[1]} items, got {len(levels)}"
    return None


def literal_strings(values: Any) -> bool:
    """True for a list written out in full as non-empty strings."""
    return isinstance(values, list) and bool(values) and all(isinstance(v, str) and v for v in values)
