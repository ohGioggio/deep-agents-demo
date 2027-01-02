"""The JSON-Schema subset used by llm.extract / llm.write: check it, check values, build a model."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, create_model

MAX_DEPTH = 3
_TYPES = ("object", "array", "string", "number", "integer", "boolean")
_KEYS = {
    "object": {"type", "nullable", "properties", "required", "description"},
    "array": {"type", "nullable", "items", "max_items", "description"},
    "string": {"type", "nullable", "max_length", "enum", "description"},
    "number": {"type", "nullable", "description"},
    "integer": {"type", "nullable", "description"},
    "boolean": {"type", "nullable", "description"},
}


def unusable_name(name: str) -> bool:
    """True for a property name a Pydantic model can't hold as a field."""
    return name.startswith("_") or name == "model_config" or \
        (name.startswith(("model_dump", "model_validate")) and hasattr(BaseModel, name))


def check_schema(schema: Any) -> list[str]:
    errors: list[str] = []
    _check_schema(schema, "$", 1, errors)
    return errors


def _check_schema(schema: Any, path: str, depth: int, errors: list[str]) -> None:
    if not isinstance(schema, dict):
        errors.append(f"{path}: a schema must be an object")
        return
    kind = schema.get("type")
    if kind not in _TYPES:
        errors.append(f"{path}: unknown type {kind!r}; use one of {', '.join(_TYPES)}")
        return
    if depth > MAX_DEPTH:
        errors.append(f"{path}: schema is deeper than {MAX_DEPTH} levels (depth limit)")
        return
    for key in schema:
        if key not in _KEYS[kind]:
            errors.append(f"{path}: '{key}' is not supported on type {kind}")
    if "nullable" in schema and not isinstance(schema["nullable"], bool):
        errors.append(f"{path}: nullable must be true or false")
    if kind == "object":
        props = schema.get("properties", {})
        if not isinstance(props, dict):
            errors.append(f"{path}: properties must be an object")
            props = {}
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            errors.append(f"{path}: required must be a list of names")
        else:
            for r in required:
                if r not in props:
                    errors.append(f"{path}: required field '{r}' is not in properties")
        for name, sub in props.items():
            if unusable_name(name):
                errors.append(f"{path}.{name}: '{name}' is a reserved property name; rename it (no leading '_')")
            _check_schema(sub, f"{path}.{name}", depth + 1, errors)
    elif kind == "array":
        if "items" not in schema:
            errors.append(f"{path}: an array needs items")
        else:
            _check_schema(schema["items"], f"{path}[]", depth + 1, errors)
        m = schema.get("max_items")
        if m is not None and (not isinstance(m, int) or isinstance(m, bool) or m < 0):
            errors.append(f"{path}: max_items must be a non-negative integer")
    elif kind == "string":
        m = schema.get("max_length")
        if m is not None and (not isinstance(m, int) or isinstance(m, bool) or m < 0):
            errors.append(f"{path}: max_length must be a non-negative integer")
        e = schema.get("enum")
        if e is not None and (not isinstance(e, list) or not e or not all(isinstance(v, str) for v in e)):
            errors.append(f"{path}: enum must be a non-empty list of strings")


def check_value(schema: dict, value: Any) -> list[str]:
    errors: list[str] = []
    _check_value(schema, value, "$", errors)
    return errors


def _check_value(schema: dict, value: Any, path: str, errors: list[str]) -> None:
    if value is None:
        if not schema.get("nullable"):
            errors.append(f"{path}: must not be null")
        return
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict):
            errors.append(f"{path}: must be an object, got {type(value).__name__}")
            return
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}.{name}: required field is missing")
        for name, sub in props.items():
            if name in value:
                _check_value(sub, value[name], f"{path}.{name}", errors)
    elif kind == "array":
        if not isinstance(value, list):
            errors.append(f"{path}: must be a list, got {type(value).__name__}")
            return
        m = schema.get("max_items")
        if m is not None and len(value) > m:
            errors.append(f"{path}: has {len(value)} items, at most {m} allowed")
        for i, item in enumerate(value):
            _check_value(schema["items"], item, f"{path}[{i}]", errors)
    elif kind == "string":
        if not isinstance(value, str):
            errors.append(f"{path}: must be a string, got {type(value).__name__}")
            return
        m = schema.get("max_length")
        if m is not None and len(value) > m:
            errors.append(f"{path}: has {len(value)} characters, at most {m} allowed")
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: must be one of {schema['enum']}, got {value!r}")
    elif kind == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            errors.append(f"{path}: must be an integer, got {value!r}")
    elif kind == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(f"{path}: must be a number, got {value!r}")
    elif kind == "boolean":
        if not isinstance(value, bool):
            errors.append(f"{path}: must be a boolean, got {value!r}")


def _limit(schema: dict) -> str:
    """The length limits of one value, in words ("" when it has none). An object's fields have their own."""
    if schema["type"] == "string" and schema.get("max_length") is not None:
        return f"at most {schema['max_length']} characters"
    if schema["type"] == "array":
        parts = [f"at most {schema['max_items']} items"] if schema.get("max_items") is not None else []
        each = _limit(schema["items"])
        return "; ".join(parts + ([f"each item {each}"] if each else []))
    return ""


def stated_limits(schema: dict, prefix: str = "") -> list[str]:
    """``field: at most ...`` for every limited field, to tell the model before it answers."""
    if schema["type"] == "array":
        return stated_limits(schema["items"], f"{prefix.rstrip('.')}[].")
    lines = []
    for prop, sub in (schema.get("properties", {}) if schema["type"] == "object" else {}).items():
        if _limit(sub):
            lines.append(f"{prefix}{prop}: {_limit(sub)}")
        lines += stated_limits(sub, f"{prefix}{prop}.")
    return lines


def to_model(schema: dict, name: str) -> type[BaseModel]:
    """A pydantic model for an object schema. Raises ValueError for a schema that fails check_schema."""
    errors = check_schema(schema)
    if errors:
        raise ValueError("; ".join(errors))
    if schema["type"] != "object":
        raise ValueError("the top-level schema must be an object")
    return _model(schema, name)


def _model(schema: dict, name: str) -> type[BaseModel]:
    required = set(schema.get("required", []))
    fields: dict[str, Any] = {}
    for prop, sub in schema.get("properties", {}).items():
        annotation = _annotation(sub, f"{name}_{prop}")
        # Told in the description, not enforced by pydantic: check_value reports a value over its limit.
        stated = _limit(sub)
        description = " ".join(filter(None, (sub.get("description"), f"({stated})" if stated else "")))
        extra: dict[str, Any] = {"description": description} if description else {}
        if prop in required:
            fields[prop] = (annotation, Field(..., **extra))
        else:
            fields[prop] = (Optional[annotation], Field(None, **extra))
    return create_model(name, **fields)


def _annotation(schema: dict, name: str) -> Any:
    kind = schema["type"]
    if kind == "object":
        ann: Any = _model(schema, name)
    elif kind == "array":
        ann = list[_annotation(schema["items"], f"{name}_item")]  # type: ignore[misc]  # built at run time
    elif kind == "string":
        ann = Literal[tuple(schema["enum"])] if "enum" in schema else str
    else:
        ann = {"number": float, "integer": int, "boolean": bool}[kind]
    return Optional[ann] if schema.get("nullable") else ann


def field_schema(schema: dict, fields: tuple[str, ...]) -> dict | None:
    """The sub-schema at the given object-field path, or None if it is not there."""
    current = schema
    for f in fields:
        if not isinstance(current, dict) or current.get("type") != "object":
            return None
        current = current.get("properties", {}).get(f)
        if current is None:
            return None
    return current
