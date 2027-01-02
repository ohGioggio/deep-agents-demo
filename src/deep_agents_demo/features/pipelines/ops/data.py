"""Local data ops: filter, merge and report rendering."""
from __future__ import annotations

import json
import re
import string
from typing import Any

from ..conditions import evaluate
from ..rules import is_special
from .base import NodeFailed, Op, register


def _item_resolver(item: Any):
    def resolve_operand(operand: Any) -> Any:
        if (isinstance(operand, dict) and set(operand) == {"$ref"} and isinstance(operand["$ref"], str)
                and operand["$ref"].startswith("item.")):
            value = item
            for part in operand["$ref"][len("item."):].split("."):
                value = value.get(part) if isinstance(value, dict) else None
            return value
        return operand
    return resolve_operand


def _filter(ctx, args: dict) -> dict:
    kept = [i for i in args["items"] if evaluate(args["where"], _item_resolver(i))]
    return {"items": kept, "count": len(kept)}


def _merge(ctx, args: dict) -> dict:
    return dict(args["values"])


_ENTITY = re.compile(r"&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")
_LIST_NUMBER = re.compile(r"[0-9]{1,9}[.)](?=[ \t]|$)")
_NO_LINE_START_ESCAPE = "$["
_NBSP = " "


def _lines(text: str) -> list[str]:
    """The lines of a text: `\r\n` and a lone `\r` are line breaks (a lone one would escape the quote), and
    NUL becomes U+FFFD, as a Markdown parser reads it."""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "\ufffd").split("\n")


def _escape(text: str, line_start: bool = False) -> str:
    """One line of model text that Markdown shows as written: only what Markdown would act on is escaped.
    `line_start` also escapes the first character, where every block construct (heading, list, quote, rule,
    fence, table, ...) begins, and the `.` or `)` of a leading number."""
    out = []
    for i, c in enumerate(text):
        if c in "\\`*<~" or (c == "]" and text[i + 1:i + 2] in ("(", "[", ":")) \
                or (c == "[" and text[i + 1:i + 2] == "^"):
            out.append("\\" + c)
        elif c == "_":
            inside_word = 0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum()
            out.append(c if inside_word else "\\_")
        elif c == "&":
            out.append("\\&" if _ENTITY.match(text, i) else c)
        else:
            out.append(c)
    if line_start and text:
        if text[0] in string.punctuation and text[0] not in _NO_LINE_START_ESCAPE and not out[0].startswith("\\"):
            out[0] = "\\" + text[0]
        number = _LIST_NUMBER.match(text)
        if number:
            out[number.end() - 1] = "\\" + text[number.end() - 1]
    return "".join(out)


def _scalar(v: Any) -> str:
    """A value as text: `—` for none, `true`/`false` for booleans, JSON for objects and lists."""
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "true" if v else "false"
    return json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)


def _cell(v: Any, line_start: bool = False) -> str:
    """A table cell, or one list item: the text on one line, escaped, with `|` kept from ending the cell.
    As a list item (`line_start`; no table, so `|` stays), leading whitespace becomes no-break spaces so it can't start a code block."""
    one_line = " ".join(_lines(_scalar(v)))
    if line_start:
        return _literal(one_line)
    return _escape(one_line).replace("|", "\\|")


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _cell_text(v: Any) -> str:
    return _scalar(v) if v is None or isinstance(v, bool) else str(v)


def _short(v: Any) -> bool:
    """True for a scalar of at most 120 characters on one line."""
    text = _cell_text(v)
    return not isinstance(v, (dict, list)) and len(text) <= 120 and "\n" not in text and "\r" not in text


def _simple(value: dict) -> bool:
    return all(_short(v) for v in value.values())


def _literal(line: str) -> str:
    """One line of model text, shown as written: indentation becomes no-break spaces (so it can't start a code
    block), then `_escape` with line-start rules (any ASCII punctuation but `$` and `[`, and a list number)."""
    body = line.lstrip(" \t")
    indent = line[:len(line) - len(body)].replace("\t", "    ")
    return _NBSP * len(indent) + _escape(body, line_start=True)


def _literal_lines(text: str) -> list[str]:
    """Model text as literal lines: a line break stays one (a trailing backslash is a hard break, only before
    a non-blank line) and a blank line, which is empty here, stays a paragraph break."""
    lines = _lines(text)
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            out.append("")
            continue
        hard = i + 1 < len(lines) and lines[i + 1].strip()
        out.append(_literal(line) + ("\\" if hard else ""))
    return out


def _paragraphs(text: str) -> str:
    """Model text as plain paragraphs of literal lines, with no quote mark."""
    return "\n".join(_literal_lines(text))


_LIST_LINE = re.compile(r"(?:([-*+])|([0-9]{1,9})[.)])[ \t]+")
_SPACED_RULE = re.compile(r"([-*+])(?:[ \t]*\1){2,}[ \t]*")
_TASK = re.compile(r"\[[ xX]\](?=\s|$)")


def _list_item(line: str) -> tuple[str, str, str | None] | None:
    """A model-written list line as (kind `-` or `1`, content, the written digits or None); None for any other
    line, including a spaced rule such as `* * *`."""
    m = _LIST_LINE.match(line)
    content = line[m.end():] if m else ""
    if not m or not content.strip() or _SPACED_RULE.fullmatch(line):
        return None
    return ("-", content, None) if m.group(1) else ("1", content, m.group(2))


def _quoted_lines(text: str) -> list[str]:
    """Model text as literal lines for a quote, with its list lines as real list items (the rules are in
    `_list_item`). A list has a blank line before and after it where text is next to it, so it can't merge with
    a paragraph (a lazy continuation); a bullet and a numbered run need none. The displayed number must be the
    written one: an item that is not the previous number + 1 switches `.`/`)`, which starts a new list. Neither
    a list line nor the text line before one has a hard break."""
    lines = _lines(text)
    items = [_list_item(line) for line in lines]
    out: list[str] = []
    prev: int | None = None
    delim = "."
    for i, line in enumerate(lines):
        item = items[i]
        if item:
            kind, content, digits = item
            if out and out[-1] and not items[i - 1]:
                out.append("")
            body = _escape(content, line_start=True)
            if _TASK.match(content):
                body = "\\" + body
            if kind == "-" or digits is None:
                out.append("- " + body)
                prev = None
            else:
                n = int(digits)
                if prev is None:
                    delim = "."
                elif n != prev + 1:
                    delim = ")" if delim == "." else "."
                out.append(digits + delim + " " + body)
                prev = n
            if i + 1 < len(lines) and lines[i + 1].strip() and not items[i + 1]:
                out.append("")
        elif not line.strip():
            out.append("")
        else:
            prev = None
            hard = i + 1 < len(lines) and lines[i + 1].strip() and not items[i + 1]
            out.append(_literal(line) + ("\\" if hard else ""))
    return out


def _quote(text: str) -> str:
    """Model text as one block quote of literal lines; a blank line stays a paragraph break inside it, and a
    list the model wrote stays a list."""
    return "\n".join("> " + line if line else ">" for line in _quoted_lines(text))


def _fenced_json(v: Any) -> str:
    body = json.dumps(v, ensure_ascii=False, indent=2)
    runs = re.findall(r"`+", body)
    fence = "`" * max(3, max(map(len, runs), default=0) + 1)
    return f"{fence}json\n{body}\n{fence}"


def _key(k: Any) -> str:
    """A field name on one bold line; never empty (`****` is a thematic break)."""
    name = " ".join(str(k).splitlines()).strip()
    return _escape(name) if name else "(no name)"


def _fields(value: dict) -> str:
    """Each field as a bold key line, then its text with the line breaks kept."""
    def text(v: Any) -> str:
        return _fenced_json(v) if isinstance(v, (dict, list)) else _quote(_cell_text(v))
    return "\n\n".join(f"**{_key(k)}**\n\n{text(v)}" for k, v in value.items())


def _block(value: Any) -> str:
    if isinstance(value, dict):
        short = {k: v for k, v in value.items() if _short(v)}
        long = {k: v for k, v in value.items() if not _short(v)}
        parts = []
        if short or not long:
            parts.append(_table(["Field", "Value"], [[_cell(k), _cell(v)] for k, v in short.items()]))
        if long:
            parts.append(_fields(long))
        return "\n\n".join(parts)
    if isinstance(value, list):
        if not value:
            return "(none)"
        if all(isinstance(v, dict) for v in value):
            if not all(_simple(r) for r in value):
                return "\n\n---\n\n".join(_fields(r) for r in value)
            cols: list[str] = []
            for row in value:
                cols += [k for k in row if k not in cols]
            return _table([_cell(c) for c in cols], [[_cell(r.get(c)) for c in cols] for r in value])
        return "\n".join("- " + _cell(v, line_start=True) for v in value)
    if isinstance(value, str):
        return _paragraphs(value)
    return _cell_text(value)


def _heading(value: Any) -> str:
    """A title or heading as text on one line, escaped; a closing ``#`` would otherwise be dropped."""
    text = _escape(" ".join(_lines(str(value))))
    return re.sub(r"(^|[ \t])(#+[ \t]*)$", r"\1\\\2", text)


def _by_heading(sections: list) -> dict:
    """``{heading: value}``; a heading already taken (known only now) becomes ``name (2)``, ``(3)``..."""
    out: dict[str, Any] = {}
    for section in sections:
        heading = section["heading"]
        name = key = heading if isinstance(heading, str) else json.dumps(heading, ensure_ascii=False)
        number = 2
        while key in out:
            key, number = f"{name} ({number})", number + 1
        out[key] = section["value"]
    return out


def _render(ctx, args: dict) -> dict:
    fmt, title, sections = args["format"], args["title"], args["sections"]
    for section in sections:  # a section that came from another node was not checked
        if not isinstance(section, dict) or "heading" not in section or "value" not in section:
            raise NodeFailed("invalid_value", "every report section needs 'heading' and 'value'")
    if fmt == "json":
        content = json.dumps({"title": title, "sections": _by_heading(sections)}, indent=2, ensure_ascii=False)
    else:
        blocks = [f"# {_heading(title)}"]
        for s in sections:
            blocks += [f"## {_heading(s['heading'])}", _block(s["value"])]
        content = "\n\n".join(blocks) + "\n"
    return {"content": content, "format": fmt}


def _check_where(chk, node, name: str, value: Any, path: str) -> None:
    if name == "where":  # a condition rather than a plain value
        chk.condition(value, path, ("node", node.id, node.id), allow_item=True)
    else:
        chk.walk_arg(node, name, value, path)


def _check_report(chk, node, name: str, value: Any, path: str) -> None:
    chk.walk_arg(node, name, value, path)
    if name == "sections" and isinstance(value, list):
        _check_sections(chk, node, value, path)


def _check_sections(chk, node, sections: list, path: str) -> None:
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


register(Op(
    id="data.filter@1",
    description="Keep the items of a list that match a condition; operands {\"$ref\": \"item.FIELD\"} read the item.",
    kind="local",
    args={"items": {"type": "array", "required": True},
          "where": {"type": "object", "required": True}},
    output={"type": "object", "properties": {"items": {"type": "array"}, "count": {"type": "integer"}}},
    run=_filter,
    check=_check_where,
    example={"items": {"$ref": "nodes.extract.items"},
             "where": {"left": {"$ref": "item.urgency"}, "op": "eq", "right": "high"}},
))
register(Op(
    id="data.merge@1",
    description="Build one object from several values: {name: value}.",
    kind="local",
    args={"values": {"type": "object", "required": True}},
    output={"type": "object"},
    run=_merge,
    example={"values": {"summary": {"$ref": "nodes.sum.text"}}},
))
register(Op(
    id="report.render@1",
    description="Render sections as Markdown (string: paragraphs, list: bullets or table, object: a table of the short fields, then the long or multi-line ones as quoted paragraphs) or JSON.",
    kind="local",
    args={"format": {"type": "string", "enum": ["markdown", "json"], "required": True},
          "title": {"type": "string", "required": True},
          "sections": {"type": "array", "required": True,
                       "items": {"type": "object", "properties": {"heading": {"type": "string"}, "value": {}}}}},
    output={"type": "object", "properties": {"content": {"type": "string"}, "format": {"type": "string"}}},
    run=_render,
    check=_check_report,
    example={"format": "markdown", "title": "Report", "sections": [{"heading": "Summary", "value": {"$ref": "nodes.sum.text"}}]},
))
