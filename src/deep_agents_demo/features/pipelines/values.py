"""Input binding and the value forms of `args`: literals, $ref, $template and one_of."""
from __future__ import annotations

import copy
import re
from typing import Any

from .definition import MISSING, Definition, InputSpec


class InputError(ValueError):
    pass


class ValueResolutionError(ValueError):
    pass


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_scalar(name: str, kind: str, value: Any) -> None:
    ok = {"string": isinstance(value, str), "integer": isinstance(value, int) and not isinstance(value, bool),
          "number": _is_number(value), "boolean": isinstance(value, bool)}.get(kind)
    if ok is None:
        raise InputError(f"input '{name}': unsupported item type {kind!r}")
    if not ok:
        raise InputError(f"input '{name}' must be a {kind}, got {value!r}")


def check_input(spec: InputSpec, value: Any) -> None:
    name, kind = spec.name, spec.type
    if kind in ("string", "file"):
        if not isinstance(value, str):
            raise InputError(f"input '{name}' must be a string, got {value!r}")
        if kind == "file" and not value:
            raise InputError(f"input '{name}' must not be empty")
        if spec.min_length is not None and len(value) < spec.min_length:
            raise InputError(f"input '{name}' must be at least {spec.min_length} characters")
        if spec.max_length is not None and len(value) > spec.max_length:
            raise InputError(f"input '{name}' must be at most {spec.max_length} characters")
    elif kind in ("integer", "number"):
        _check_scalar(name, kind, value)
        if spec.minimum is not None and value < spec.minimum:
            raise InputError(f"input '{name}' must be at least {spec.minimum}, got {value}")
        if spec.maximum is not None and value > spec.maximum:
            raise InputError(f"input '{name}' must be at most {spec.maximum}, got {value}")
    elif kind == "boolean":
        _check_scalar(name, kind, value)
    elif kind == "enum":
        if value not in spec.values:
            raise InputError(f"input '{name}' must be one of {list(spec.values)}, got {value!r}")
    elif kind == "list":
        if not isinstance(value, list):
            raise InputError(f"input '{name}' must be a list, got {value!r}")
        if spec.max_items is not None and len(value) > spec.max_items:
            raise InputError(f"input '{name}' must have at most {spec.max_items} items")
        if spec.items:
            for item in value:
                _check_scalar(name, spec.items, item)


def bind_inputs(definition: Definition, given: dict) -> dict:
    unknown = [k for k in given if k not in definition.inputs]
    if unknown:
        raise InputError(f"unknown input '{unknown[0]}'; the pipeline takes: "
                         + (", ".join(definition.inputs) or "no inputs"))
    bound: dict[str, Any] = {}
    for name, spec in definition.inputs.items():
        if name in given:
            check_input(spec, given[name])
            bound[name] = given[name]
        elif spec.default is not MISSING:
            bound[name] = copy.deepcopy(spec.default)
        else:
            raise InputError(f"input '{name}' is required")
    return bound


_REF_RE = re.compile(r"^(inputs|nodes)\.([^.\s{}]+)((?:\.[^.\s{}]+)*)$")


def _parse_ref(text: Any) -> tuple[str, str, tuple[str, ...]]:
    m = _REF_RE.match(text) if isinstance(text, str) else None
    if not m:
        raise ValueResolutionError(
            f"bad reference {text!r}: use inputs.NAME or nodes.ID[.FIELD...]")
    fields = tuple(m.group(3)[1:].split(".")) if m.group(3) else ()
    return m.group(1), m.group(2), fields


def _is_ref(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == {"$ref"}


def ref_target(value: Any) -> tuple[str, str, tuple[str, ...]] | None:
    """The (kind, name, fields) a `{"$ref": ...}` points at, or None if value is no $ref.

    A $ref with a malformed path raises ValueResolutionError.
    """
    if not _is_ref(value):
        return None
    return _parse_ref(value["$ref"])


def _follow(value: Any, fields: tuple[str, ...], where: str) -> Any:
    for f in fields:
        if isinstance(value, dict) and f in value:
            value = value[f]
        else:
            raise ValueResolutionError(f"{where} has no field '{f}'")
    return value


def _lookup(target: tuple[str, str, tuple[str, ...]], inputs: dict, results: dict) -> Any:
    kind, name, fields = target
    source = inputs if kind == "inputs" else results
    if name not in source:
        if kind == "inputs":
            raise ValueResolutionError(f"no input '{name}'")
        raise ValueResolutionError(f"node '{name}' has no result (it did not run)")
    return _follow(source[name], fields, f"{kind}.{name}")


def template_refs(text: str) -> list[tuple[str, str, tuple[str, ...]]]:
    """The references inside a $template string, in order."""
    return [_parse_ref(inner) for _, inner in _template_parts(text) if inner is not None]


def _template_parts(text: str) -> list[tuple[str, str | None]]:
    """Split into ("literal", None) and ("", "ref") parts; raise on unbalanced braces."""
    parts: list[tuple[str, str | None]] = []
    buf: list[str] = []
    i = 0
    while i < len(text):
        c = text[i]
        if c in "{}" and text[i:i + 2] == c * 2:
            buf.append(c)
            i += 2
        elif c == "{":
            end = text.find("}", i)
            if end < 0:
                raise ValueResolutionError(f"unclosed '{{' in template {text!r}")
            if buf:
                parts.append(("".join(buf), None))
                buf = []
            parts.append(("", text[i + 1:end].strip()))
            i = end + 1
        elif c == "}":
            raise ValueResolutionError(f"unmatched '}}' in template {text!r}")
        else:
            buf.append(c)
            i += 1
    if buf:
        parts.append(("".join(buf), None))
    return parts


def _scalar_text(v: Any, ref: str) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (str, int, float)):
        return str(v)
    raise ValueResolutionError(f"template reference '{ref}' is not a scalar, got "
                               f"{'null' if v is None else type(v).__name__}")


def _render_template(text: str, inputs: dict, results: dict) -> str:
    out = []
    for literal, ref in _template_parts(text):
        if ref is None:
            out.append(literal)
        else:
            out.append(_scalar_text(_lookup(_parse_ref(ref), inputs, results), ref))
    return "".join(out)


def resolve(value: Any, inputs: dict, results: dict) -> Any:
    if isinstance(value, dict):
        if _is_ref(value):
            return _lookup(_parse_ref(value["$ref"]), inputs, results)
        if "$template" in value:
            if set(value) != {"$template"} or not isinstance(value["$template"], str):
                raise ValueResolutionError("$template takes one string and nothing else")
            return _render_template(value["$template"], inputs, results)
        if "one_of" in value:
            return _resolve_one_of(value, inputs, results)
        return {k: resolve(v, inputs, results) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, inputs, results) for v in value]
    return value


def _resolve_one_of(value: dict, inputs: dict, results: dict) -> Any:
    extra = set(value) - {"one_of", "else"}
    alts = value["one_of"]
    if extra or not isinstance(alts, list):
        raise ValueResolutionError("one_of takes a list and an optional else")
    ran, names = [], []
    for alt in alts:
        target = ref_target(alt)
        if target is None or target[0] != "nodes":
            raise ValueResolutionError("every one_of alternative must be a $ref to a node")
        if target[1] in results:
            ran.append(alt)
            names.append(target[1])
    if len(ran) > 1:
        raise ValueResolutionError("more than one one_of alternative ran: "
                                   + ", ".join(names))
    if ran:
        return resolve(ran[0], inputs, results)
    if "else" in value:
        return resolve(value["else"], inputs, results)
    raise ValueResolutionError("no one_of alternative ran and there is no else")
