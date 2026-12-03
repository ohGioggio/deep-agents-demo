"""Records of the files attached to a chat, kept per user and chat, with the chat.

    <root>/<user>/<chat>/.index.json   one record per attachment, in the order attached
    <root>/<user>/.owner, <root>/<user>/<chat>/.owner  the exact user or chat name

The store keeps whatever record it is given, and adds two fields: ``id`` ("a1", "a2",
... counted per chat, so another chat starts again at "a1") and ``attached_at`` (ISO
8601, UTC). Folder names and ownership work as in ``OutputStore``: a look-alike name
never shares a chat's records.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

from deep_agents_demo.persistence.outputs import OWNER, OutputStore, _owner, _write

INDEX = ".index.json"
NEXT = ".next"  # the highest id ever issued in the chat, so a broken index never makes one reusable
_ID = re.compile(r"^a\d+\Z", re.ASCII)


def _valid(index) -> bool:
    return isinstance(index, list) and all(
        isinstance(record, dict) and isinstance(record.get("id"), str)
        and _ID.fullmatch(record["id"]) for record in index)


def _issued(folder: Path) -> int:
    """The highest id issued in this chat so far (0 if none is recorded)."""
    path = folder / NEXT
    if not path.exists():
        return 0
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):  # unreadable: the highest id in the index still counts
        return 0
    return int(text) if re.fullmatch(r"\d+", text, re.ASCII) else 0


def _own(folder: Path, name: str, replace: bool = False) -> None:
    if replace or _owner(folder) is None:
        _write(folder / OWNER, name.encode("utf-8"))


class AttachmentStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.lock = threading.RLock()

    def folder(self, user: str, chat: str) -> Path:
        return OutputStore._claim(OutputStore._claim(self.root, user), chat)

    def _inside(self, folder: Path) -> Path:
        """``folder``, after checking it is inside the root (never delete or move outside)."""
        if self.root.resolve() not in folder.resolve().parents:
            raise ValueError(f"{folder} is outside the attachment store")
        return folder

    def _index(self, folder: Path) -> list[dict]:
        path = folder / INDEX
        if not path.exists():
            return []
        raw = path.read_bytes()  # an OSError (say, a file in use) is not a broken index
        try:
            index = json.loads(raw.decode("utf-8"))
        except ValueError:  # includes UnicodeDecodeError
            index = None
        if _valid(index):
            return index
        # The ids the broken file still shows count as issued, so none is handed out again.
        shown = max((int(n) for n in re.findall(r"a(\d+)", raw.decode("utf-8", errors="replace"), re.ASCII)),
                    default=0)
        if shown > _issued(folder):
            _write(folder / NEXT, str(shown).encode("utf-8"))
        # Kept aside, not overwritten: the next save starts a fresh index.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        os.replace(path, folder / f"{INDEX}.broken-{stamp}")
        return []

    def add(self, user: str, chat: str, record: dict) -> dict:
        """Record one attachment in this chat; returns the record as saved."""
        with self.lock:
            folder = self.folder(user, chat)
            index = self._index(folder)
            number = 1 + max(_issued(folder), max((int(r["id"][1:]) for r in index), default=0))
            saved = {**record, "id": f"a{number}",
                     "attached_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            # Owners first, so a crash can't leave records in a folder nobody owns (a look-alike
            # could claim it). The counter next, then the index: a crash between them leaves a
            # gap in the ids, never a reused one.
            _own(folder.parent, user)
            _own(folder, chat)
            _write(folder / NEXT, str(number).encode("utf-8"))
            _write(folder / INDEX, json.dumps([*index, saved], indent=2).encode("utf-8"))
            return saved

    def list(self, user: str, chat: str) -> list[dict]:
        """This chat's attachments, in the order they were attached."""
        with self.lock:
            return [dict(r) for r in self._index(self.folder(user, chat))]

    def get(self, user: str, chat: str, id: str) -> dict | None:
        with self.lock:
            return next((dict(r) for r in self._index(self.folder(user, chat)) if r["id"] == id), None)

    def chats(self, user: str) -> set[str]:
        """The names of this user's chats that have an index here (a chat's own folder, read by its owner file)."""
        with self.lock:
            base = OutputStore._claim(self.root, user)
            found: set[str] = set()
            if not base.is_dir():
                return found
            for child in base.iterdir():
                name = _owner(child)
                if name is not None and (child / INDEX).exists() and OutputStore._claim(base, name) == child:
                    found.add(name)
            return found

    def rename_chat(self, user: str, old: str, new: str) -> bool:
        """Move a chat's records with the chat; refuse if ``new`` already has records.
        True if records moved."""
        with self.lock:
            source = self._inside(self.folder(user, old))
            target = self._inside(OutputStore._claim(source.parent, new))
            if not source.exists():
                return False
            if target.exists() and target.resolve() != source.resolve():
                raise ValueError(f"Attachments for a chat named {new!r} already exist in {target}.")
            source.rename(target)
            try:
                _own(target, new, replace=True)
            except BaseException:  # the records go back, so the chat still finds them under its old name
                try:
                    target.rename(source)
                except OSError:
                    pass  # the error the user sees is why the rename stopped
                raise
            return True

    def delete_chat(self, user: str, chat: str) -> None:
        """Remove a chat's records. The owner file goes last, so a delete stopped midway
        still finds this folder (not another name's) when it is run again."""
        with self.lock:
            folder = self._inside(self.folder(user, chat))
            if not folder.exists():
                return
            for child in list(folder.iterdir()):
                if child.name in (OWNER, NEXT):
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            (folder / NEXT).unlink(missing_ok=True)  # last but the owner: it keeps ids from being reused
            owner_file = folder / OWNER
            owner = owner_file.read_bytes() if owner_file.exists() else None
            owner_file.unlink(missing_ok=True)
            try:
                folder.rmdir()
            except OSError:  # the folder stays, so it must still say whose it is
                if owner is not None:
                    try:
                        _write(owner_file, owner)
                    except OSError:
                        pass  # the error the user sees is why the delete stopped
                raise
