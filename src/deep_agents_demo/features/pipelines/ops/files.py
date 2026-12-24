"""File ops: read text, write, move, deliver. Every path is confined to the chat's folder."""
from __future__ import annotations

import hashlib
import json
import posixpath
import re

from deep_agents_demo.core.delivery import DeliveryRefused

from ..folder import PathError
from .base import NodeFailed, Op, register

PIPELINE_TEXT_MAX = 200_000  # characters a node may read as text
ATTACHMENT_ID = re.compile(r"^a\d+\Z")


def _record(ctx, file) -> dict | None:
    """The attachment record ``file`` names ("a2"), or None when it isn't an attachment id."""
    if not isinstance(file, str) or not ATTACHMENT_ID.fullmatch(file):
        return None
    record = ctx.attachments.store.get(ctx.attachments.user, ctx.chat, file)
    if record is None:
        raise NodeFailed("file_not_found", f"attachment {file} was not found in this chat")
    return record


def _path(error: Exception) -> NodeFailed:
    return NodeFailed("bad_path", str(error))


def _read_text(ctx, args: dict) -> dict:
    file = args["file"]
    record = _record(ctx, file)
    if record is not None:
        markdown = record.get("markdown") or {}
        try:
            if markdown.get("path"):
                data = ctx.attachments.read_bytes({"path": markdown["path"]}, ctx.chat)
                expected = markdown.get("sha256")
            else:
                data = ctx.attachments.read_bytes(record, ctx.chat)
                expected = record.get("sha256")
        except Exception as error:
            raise NodeFailed("file_unreadable", f"{record['name']} could not be read ({error})") from None
        if expected and hashlib.sha256(data).hexdigest() != expected:
            raise NodeFailed("file_changed", f"the attachment changed since the run started ({record['name']})")
        name, path, kind = record["name"], record["path"], "attachment"
    else:
        try:
            path = ctx.folder.safe(file)
            data = ctx.folder.read(path)
        except PathError as error:
            raise _path(error) from None
        except OSError as error:
            raise NodeFailed("file_not_found", str(error)) from None
        name, kind = posixpath.basename(path), "chat_file"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise NodeFailed("not_text", f"{name} is not UTF-8 text") from None
    if len(text) > PIPELINE_TEXT_MAX:
        raise NodeFailed("too_long", f"{name} has {len(text)} characters; the limit is "
                                     f"PIPELINE_TEXT_MAX ({PIPELINE_TEXT_MAX})")
    return {"name": name, "stem": posixpath.splitext(name)[0], "path": path, "kind": kind,
            "text": text, "chars": len(text)}


def _write_once(ctx, rel: str, data: bytes) -> str:
    """``write_new``, once per node: a node run again after a stop or a crash returns the file the
    first run wrote. Each name is noted before it is tried, so it counts only with the same content."""
    digest = hashlib.sha256(data).hexdigest()
    memo = ctx.recalled() or {}
    if memo.get("sha256") == digest:
        try:
            if hashlib.sha256(ctx.folder.read(memo["target"])).hexdigest() == digest:
                return memo["target"]
        except (PathError, OSError):
            pass  # not there: it was never written
    return ctx.folder.write_new(rel, data, remember=lambda path: ctx.remember({"target": path, "sha256": digest}))


def _write(ctx, args: dict) -> dict:
    content = args["content"]
    text = content if isinstance(content, str) else json.dumps(content, indent=2, ensure_ascii=False)
    data = text.encode("utf-8")
    try:
        path = _write_once(ctx, args["path"], data)
    except PathError as error:
        raise _path(error) from None
    except OSError as error:
        raise NodeFailed("write_failed", str(error)) from None
    return {"path": path, "bytes": len(data)}


def _move(ctx, args: dict) -> dict:
    file, to_folder = args["file"], args["to_folder"]
    try:
        record = _record(ctx, file)
        if record is not None:  # an attachment is copied, so its record stays valid
            target = f"{ctx.folder.safe(to_folder)}/{record['stored_name']}"
            path = _write_once(ctx, target, ctx.attachments.read_bytes(record, ctx.chat))
            return {"path": path, "copied": True}
        # The name chosen is noted before each try, so a re-run after a crash finds where the file went.
        return {"path": ctx.folder.move(file, to_folder, remember=lambda path: ctx.remember({"target": path}),
                                        recalled=(ctx.recalled() or {}).get("target"))}
    except PathError as error:
        raise _path(error) from None
    except OSError as error:  # includes FileNotFoundError
        raise NodeFailed("move_failed", str(error)) from None


def _deliver(ctx, args: dict) -> dict:
    content = args["content"]
    data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    try:
        delivered = ctx.deliver(args["name"], data, caption=args.get("caption") or "",
                                key=f"pipeline:{ctx.run_id}:{ctx.node_id}")
    except DeliveryRefused as error:
        raise NodeFailed("delivery_refused", str(error)) from None
    saved = delivered.saved
    return {"artifact": {"name": saved.name, "version": saved.version, "bytes": saved.bytes, "kind": saved.kind,
                         "path": str(saved.path)}}


register(Op(
    id="file.read_text@1",
    description="Read an attachment (its Markdown copy when it has one) or a chat file as text, "
                "up to 200,000 characters.",
    kind="local",
    args={"file": {"type": "file", "required": True}},
    output={"type": "object", "properties": {
        "name": {"type": "string"}, "stem": {"type": "string"}, "path": {"type": "string"},
        "kind": {"type": "string"}, "text": {"type": "string"}, "chars": {"type": "integer"}}},
    run=_read_text,
    example={"file": {"$ref": "inputs.file"}},
))

register(Op(
    id="file.write@1",
    description="Write a file into the chat folder; an existing name gets -2, -3, ... (never overwrites). "
                "content is a string, or an object/list written as indented JSON.",
    kind="effect",
    args={"path": {"type": "string", "required": True}, "content": {"required": True}},
    output={"type": "object", "properties": {"path": {"type": "string"}, "bytes": {"type": "integer"}}},
    run=_write,
))

register(Op(
    id="file.move@1",
    description="Move a chat file into a folder of the chat, keeping its name (a clash gets -2, ...). "
                "An attachment is copied instead (copied: true).",
    kind="effect",
    args={"file": {"type": "file", "required": True}, "to_folder": {"type": "string", "required": True}},
    output={"type": "object", "properties": {"path": {"type": "string"}, "copied": {"type": "boolean"}}},
    run=_move,
))

register(Op(
    id="file.deliver@1",
    description="Deliver a file to the user in the chat, with the same checks as send_file; a resumed "
                "run returns the version already delivered.",
    kind="effect",
    args={"name": {"type": "string", "required": True}, "content": {"type": "string", "required": True},
          "caption": {"type": "string"}},
    output={"type": "object", "properties": {"artifact": {"type": "object", "properties": {
        "name": {"type": "string"}, "version": {"type": "integer"}, "bytes": {"type": "integer"},
        "kind": {"type": "string"}, "path": {"type": "string"}}}}},
    run=_deliver,
    needs=frozenset({"file_output"}),
))
