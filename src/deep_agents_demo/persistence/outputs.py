"""Files the agent delivered in a chat, kept outside its workspace with every version.

    <root>/<user>/<chat>/<name>                    the latest version
    <root>/<user>/<chat>/.versions/<name>.v1, .v2  every version, never changed
    <root>/<user>/<chat>/.index.json               one record per version
    <root>/<user>/.owner, <root>/<user>/<chat>/.owner  the exact user or chat name

The agent can't write here (its file tools act on the workspace or a sandbox), so a
delivered version stays as it was delivered. File names that differ only in case are
the same file (Windows folders don't tell them apart), and every path stays inside the
root, whatever the user or chat is called.

Which folder a user or chat gets, and how it is renamed and deleted, is in
``chat_folders``.
"""
import difflib
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deep_agents_demo.models.media import BINARY_KINDS, IMAGE_KINDS
from deep_agents_demo.persistence.chat_folders import INDEX, ChatFolders, _write

_RECORD_KEYS = {"name": str, "version": int, "bytes": int, "kind": str, "caption": str, "saved_at": str}
_VERSION = re.compile(r"^(?P<name>.+)\.v(?P<version>\d+)$")  # not a ".key" sidecar: it ends in digits
_KEY = re.compile(r"^[A-Za-z0-9._:-]{1,128}\Z")
DIFF_MAX_LINES = 10_000  # longer versions are not compared line by line (the matcher is slow on them)


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _valid(index) -> bool:
    return isinstance(index, list) and all(
        isinstance(record, dict) and all(isinstance(record.get(key), kind) for key, kind in _RECORD_KEYS.items())
        for record in index)


@dataclass(frozen=True)
class OutputFile:
    name: str
    version: int
    bytes: int
    kind: str            # the extension without the dot, e.g. "md"
    caption: str
    saved_at: str        # ISO 8601, UTC
    path: Path           # the latest copy

    def to_dict(self) -> dict:
        return {**asdict(self), "path": str(self.path)}


def _lines(data: bytes) -> list[str]:
    """Split on "\\n" only: a change of any other line break or line ending stays a change."""
    lines = data.decode("utf-8", errors="replace").split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


# Two versions whose bytes differ though their lines don't.
_UNSEEN_CHANGE = "only the final newline or bytes that aren't text"


def _too_large(old: list[str], new: list[str]) -> bool:
    return max(len(old), len(new)) > DIFF_MAX_LINES


def binary_summary(old: bytes, new: bytes) -> str:
    """"binary: 10 → 12 bytes": all a diff can say about an Office or PDF file."""
    return f"binary: {len(old)} → {len(new)} bytes"


def change_summary(old: bytes, new: bytes, since: int) -> str:
    """"changed from v1: +2 −1 lines": lines added and removed from the version ``since`` to ``new``."""
    old_lines, new_lines = _lines(old), _lines(new)
    if _too_large(old_lines, new_lines):
        return f"changed from v{since} (too large to compare line by line)"
    added = removed = 0
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1
    if old != new and not added and not removed:
        return f"changed from v{since}: {_UNSEEN_CHANGE}"
    return f"changed from v{since}: +{added} −{removed} lines"


def _span(versions: list[int]) -> str:
    """"1–3" for consecutive versions, else "1, 3"."""
    if versions == list(range(versions[0], versions[-1] + 1)):
        return f"{versions[0]}–{versions[-1]}"
    return ", ".join(map(str, versions))


class OutputStore(ChatFolders):
    store_name = "output store"
    contents = "Files"

    def _index(self, folder: Path) -> list[dict]:
        path = folder / INDEX
        if not path.exists():
            return []
        raw = path.read_bytes()  # an OSError (say, a file in use) is not a broken index
        try:
            index = json.loads(raw.decode("utf-8"))
        except ValueError:  # includes UnicodeDecodeError
            index = None
        return index if _valid(index) else self._rebuild(folder)

    def _rebuild(self, folder: Path) -> list[dict]:
        """An unreadable index, rebuilt from the kept versions (captions are lost); the
        broken one is kept aside as ``.index.json.broken-<time>``."""
        found = []
        for kept in (folder / ".versions").glob("*.v*") if (folder / ".versions").is_dir() else ():
            match = _VERSION.match(kept.name)
            if match and kept.is_file():
                stat = kept.stat()
                found.append((stat.st_mtime_ns, match["name"], int(match["version"]), stat.st_size))
        keys = {}
        for _mtime, name, version, _size in found:
            try:
                text = (folder / ".versions" / f"{name}.v{version}.key").read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if _KEY.fullmatch(text):
                keys[(name, version)] = text
        first: dict[str, int] = {}
        for mtime, name, _version, _size in sorted(found):
            first.setdefault(name, mtime)
        index: list[dict[str, Any]] = [
            {"name": name, "version": version, "bytes": size,
             "kind": Path(name).suffix.lstrip(".").lower(), "caption": "",
             "saved_at": datetime.fromtimestamp(mtime / 1e9, UTC).isoformat(timespec="seconds")}
            for mtime, name, version, size in sorted(found, key=lambda f: (first[f[1]], f[1], f[2]))]
        for record in index:
            if (record["name"], record["version"]) in keys:
                record["key"] = keys[(record["name"], record["version"])]
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        os.replace(folder / INDEX, folder / f"{INDEX}.broken-{stamp}")
        _write(folder / INDEX, json.dumps(index, indent=2).encode("utf-8"))
        return index

    def _file(self, folder: Path, record: dict) -> OutputFile:
        return OutputFile(record["name"], record["version"], record["bytes"], record["kind"],
                          _one_line(record["caption"]), record["saved_at"], folder / record["name"])

    def save(self, user: str, chat: str, name: str, data: bytes, caption: str = "",
             key: str | None = None) -> OutputFile:
        """Store ``data`` as the next version of ``name`` in this chat. With a ``key``, saving
        again under the same key (and name and bytes) returns the version already saved."""
        if key is not None and not _KEY.fullmatch(key):
            raise ValueError("A delivery key is 1 to 128 letters, digits or . _ : - characters.")
        with self.lock:
            folder = self.folder(user, chat)
            index = self._index(folder)
            # The name it was first delivered under, if it differs only in case.
            name = next((r["name"] for r in index if r["name"].casefold() == name.casefold()), name)
            used = next((r for r in index if key is not None and r.get("key") == key), None)
            if used is not None:
                kept_copy = folder / ".versions" / f"{used['name']}.v{used['version']}"
                label = f"{used['name']} v{used['version']}"
                if not kept_copy.is_file():
                    raise ValueError(f"The delivery key {key!r} was used for {label}, "
                                     "but that saved version is missing.")
                if used["name"] == name and kept_copy.read_bytes() == data:
                    return self._file(folder, used)
                raise ValueError(f"The delivery key {key!r} was already used for "
                                 f"{label} with other content or another name.")
            version = 1 + max((r["version"] for r in index if r["name"] == name), default=0)
            kept = folder / ".versions" / f"{name}.v{version}"
            _write(kept, data)
            try:
                _write(folder / name, data)
            except BaseException:  # e.g. the latest copy is open in another program
                kept.unlink(missing_ok=True)
                raise
            sidecar = Path(f"{kept}.key")
            record = {"name": name, "version": version, "bytes": len(data),
                      "kind": Path(name).suffix.lstrip(".").lower(), "caption": _one_line(caption),
                      "saved_at": datetime.now(UTC).isoformat(timespec="seconds")}
            try:
                # The sidecar always says what this save says (a stale one must not outlive it).
                if key is None:
                    sidecar.unlink(missing_ok=True)
                else:
                    _write(sidecar, key.encode("utf-8"))
                    record["key"] = key
                _write(folder / INDEX, json.dumps(index + [record], indent=2).encode("utf-8"))
            except BaseException:
                kept.unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                self._put_back_latest(folder, name, version)
                raise
            self._own(folder.parent, user)
            self._own(folder, chat)
            return self._file(folder, record)

    @staticmethod
    def _put_back_latest(folder: Path, name: str, version: int) -> None:
        """After a failed save: the latest copy as it was (the previous version, or none).
        Best effort, so the save's own error is the one reported."""
        try:
            previous = folder / ".versions" / f"{name}.v{version - 1}"
            if version > 1 and previous.is_file():
                _write(folder / name, previous.read_bytes())
            elif version == 1:
                (folder / name).unlink(missing_ok=True)
        except Exception:
            pass

    def list(self, user: str, chat: str) -> list[OutputFile]:
        """The latest version of each file, in the order they were first delivered."""
        with self.lock:
            folder = self.folder(user, chat)
            latest = {}
            for record in self._index(folder):
                latest[record["name"]] = record  # dicts keep first-insertion order
            return [self._file(folder, record) for record in latest.values()]

    def read(self, user: str, chat: str, name: str, version: int | None = None) -> bytes:
        with self.lock:
            folder = self.folder(user, chat)
            records = [r for r in self._index(folder) if r["name"].casefold() == name.casefold()]
            versions = [r["version"] for r in records]
            if not versions or (version is not None and version not in versions):
                raise KeyError(f"{name} v{version}" if version else name)
            return (folder / ".versions" / f"{records[0]['name']}.v{version or max(versions)}").read_bytes()

    def diff(self, user: str, chat: str, name: str, v1: int | None = None, v2: int | None = None) -> str:
        """A unified diff from version ``v1`` to ``v2`` of a text file (the last two by default).
        ValueError, in words for the user, when it can't be made."""
        with self.lock:
            folder = self.folder(user, chat)
            records = [r for r in self._index(folder) if r["name"].casefold() == name.casefold()]
            if not records:
                raise ValueError(f"No file named {name!r} in this chat (see /files).")
            label = records[0]["name"]
            if records[0]["kind"] in IMAGE_KINDS:
                raise ValueError(f"{label} is an image: can't diff an image (see /files).")
            binary = records[0]["kind"] in BINARY_KINDS
            versions = sorted(r["version"] for r in records)
            if v1 is None and v2 is None:
                if len(versions) < 2:
                    raise ValueError(f"{label} has only v{versions[0]}; there is nothing to compare.")
                v1, v2 = versions[-2], versions[-1]
            elif v1 is None:  # only v2: compare it with the version before it
                earlier = [v for v in versions if v < v2]
                if not earlier:
                    raise ValueError(f"{label} has no version before v{v2} to compare it with.")
                v1 = earlier[-1]
            v2 = versions[-1] if v2 is None else v2
            for version in (v1, v2):
                if version not in versions:
                    raise ValueError(f"{label} has no v{version} (versions: {_span(versions)}).")
            old, new = self.read(user, chat, label, v1), self.read(user, chat, label, v2)
            if binary:
                return binary_summary(old, new)
            old_lines, new_lines = _lines(old), _lines(new)
            if _too_large(old_lines, new_lines):
                return (f"{label} v{v1} and v{v2} are too large to compare line by line "
                        f"(over {DIFF_MAX_LINES} lines).")
            text = "\n".join(difflib.unified_diff(old_lines, new_lines,
                                                 f"{label} v{v1}", f"{label} v{v2}", lineterm=""))
            if not text and old != new:
                return f"(v{v1} and v{v2} differ only in the final newline or in bytes that aren't text)"
            return text or f"(no changes between v{v1} and v{v2})"

    def delete_thread(self, user: str, chat: str) -> None:
        """Remove a chat's folder."""
        self._delete(user, chat)

    def rename_thread(self, user: str, old: str, new: str) -> bool:
        """Move a chat's files with the chat; refuse if ``new`` already has files. True if files moved."""
        return self._rename(user, old, new)

    def delete_chat(self, user: str, chat: str) -> None:
        """The per-chat store name for ``delete_thread`` (Chats calls every store alike)."""
        self.delete_thread(user, chat)

    def rename_chat(self, user: str, old: str, new: str) -> bool:
        """The per-chat store name for ``rename_thread``."""
        return self.rename_thread(user, old, new)
