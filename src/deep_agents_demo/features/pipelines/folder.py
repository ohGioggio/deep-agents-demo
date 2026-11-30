"""One chat's folder, and nothing outside it.

Every path a pipeline touches (a model's answer can end up in one) goes through ``safe`` first:
relative, no ``..``, no backslash, no NUL, no drive letter. ``base`` is where the chat's files
are for the backend; ``mode`` is how the Attachments service stores them (sandbox, shared, local).
"""
from __future__ import annotations

import os
import posixpath
import re
from pathlib import Path

DRIVE = re.compile(r"^[A-Za-z]:")
MODES = ("sandbox", "shared", "local")


def quote(text: str) -> str:
    """``text`` as one single-quoted shell word, always (even when it needs no quoting)."""
    return "'" + text.replace("'", "'\''") + "'"


class PathError(ValueError):
    """A path that isn't a plain relative path inside the chat folder."""


class ChatFolder:
    def __init__(self, backend, base: str, mode: str, host_root: Path | None = None):
        if mode not in MODES:
            raise ValueError(f"unknown folder mode {mode!r}")
        if mode == "local" and host_root is None:
            raise ValueError("local mode needs host_root")
        self.backend, self.base, self.mode = backend, base.rstrip("/"), mode
        self.host_root = Path(host_root) if host_root is not None else None

    # --- paths ---
    @staticmethod
    def safe(rel: str) -> str:
        """``rel`` as a normalised relative path inside the folder, or PathError."""
        if not isinstance(rel, str) or not rel.strip():
            raise PathError("the path is empty")
        if "\x00" in rel or any(ord(c) < 32 for c in rel):
            raise PathError("the path has a control character")
        if "\\" in rel:
            raise PathError("the path has a backslash")
        if rel.startswith("/") or DRIVE.match(rel):
            raise PathError("the path is absolute")
        parts = [p for p in rel.split("/") if p not in ("", ".")]
        if not parts:
            raise PathError("the path is empty")
        if ".." in parts:
            raise PathError("the path goes outside the chat folder (..)")
        if any(DRIVE.match(p) for p in parts):
            raise PathError("the path has a drive")
        return "/".join(parts)

    def _full(self, rel: str) -> str:
        return f"{self.base}/{self.safe(rel)}"

    def _host(self, rel: str) -> Path:
        """The real path in local mode, which must stay under host_root (symlinks included)."""
        root = self.host_root.resolve()
        path = (self.host_root / self.safe(rel)).resolve()
        if path != root and root not in path.parents:
            raise PathError("the path goes outside the chat folder")
        return path

    def _run(self, command: str) -> tuple[int, str]:
        if self.mode == "shared":  # the shared workdir holds other chats: stay under this chat's base
            command = f"cd {quote(self.base)} && {command}"
        result = self.backend.execute(command)
        return result.exit_code, result.output or ""

    # --- files ---
    def exists(self, rel: str) -> bool:
        rel = self.safe(rel)
        if self.mode == "local":
            return self._host(rel).exists()
        code, _ = self._run(f"[ -e {quote(rel)} ] || exit 1")
        return code == 0

    def read(self, rel: str) -> bytes:
        [found] = self.backend.download_files([self._full(rel)])
        if found.error or found.content is None:
            raise FileNotFoundError(f"{rel} could not be read ({found.error or 'no content'})")
        return found.content

    def _unused(self, rel: str) -> str:
        rel = self.safe(rel)
        stem, ext = posixpath.splitext(rel)
        candidate, number = rel, 1
        while self.exists(candidate):
            number += 1
            candidate = f"{stem}-{number}{ext}"
        return candidate

    def write_new(self, rel: str, data: bytes) -> str:
        """Write ``data`` to ``rel``, or to ``name-2.ext``... when that exists; the path used."""
        target = self._unused(rel)
        [uploaded] = self.backend.upload_files([(self._full(target), data)])
        if uploaded.error:
            raise OSError(f"{target} could not be written ({uploaded.error})")
        return target

    def move(self, rel: str, to_folder: str) -> str:
        """Move ``rel`` into ``to_folder`` keeping its name; a clash becomes ``-2``...; a no-op
        when it is already there. Returns the new path."""
        rel, to_folder = self.safe(rel), self.safe(to_folder)
        name = posixpath.basename(rel)
        if posixpath.dirname(rel) == to_folder:
            return rel
        if not self.exists(rel):
            raise FileNotFoundError(f"{rel} is not in the chat folder")
        target = self._unused(f"{to_folder}/{name}")
        if self.mode == "local":
            destination = self._host(target)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(self._host(rel), destination)
            return target
        code, output = self._run(f"mkdir -p -- {quote(to_folder)} && "
                                 f"mv -n -- {quote(rel)} {quote(target)}")
        if code != 0:
            raise OSError(f"{rel} could not be moved ({output.strip()[:200] or 'exit code ' + str(code)})")
        return target


def folder_for(runtime, scope) -> ChatFolder:
    """The folder of ``scope``'s chat (a scope with ``.chat``, or the chat name), from the
    Attachments service ``runtime``: the same backend and base it stores attachments with."""
    chat = getattr(scope, "chat", scope)
    host = Path(runtime.local_folder(chat)) if runtime.mode == "local" else None
    return ChatFolder(runtime.backend_for(chat), runtime.base(chat), runtime.mode, host)
