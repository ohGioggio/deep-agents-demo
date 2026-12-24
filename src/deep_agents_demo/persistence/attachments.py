"""Records of the files attached to a chat, kept per user and chat, with the chat.

    <root>/<user>/<chat>/.index.json   one record per attachment, in the order attached

The store keeps whatever record it is given, and adds two fields: ``id`` ("a1", "a2",
... counted per chat, so another chat starts again at "a1") and ``attached_at`` (ISO
8601, UTC). Folder names and ownership are those of ``chat_folders``: a look-alike name
never shares a chat's records.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from deep_agents_demo.persistence.chat_folders import INDEX, ChatFolders, _write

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


class AttachmentStore(ChatFolders):
    store_name = "attachment store"
    contents = "Attachments"
    kept_for_last = (NEXT,)  # it keeps ids from being reused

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
            self._own(folder.parent, user)
            self._own(folder, chat)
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

    def _target(self, user: str, new: str, source: Path) -> Path:
        """Under the user folder the records are in, rather than one looked up again."""
        return self._claim(source.parent, new)
