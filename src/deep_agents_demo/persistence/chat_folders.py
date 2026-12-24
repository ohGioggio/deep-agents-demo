"""The per-chat folders a store keeps: claimed, owned, renamed and deleted the same way for every
store (``OutputStore``, ``AttachmentStore``).

    <root>/<user>/<chat>/
    <root>/<user>/.owner, <root>/<user>/<chat>/.owner  the exact user or chat name

A user or chat gets the folder of its name made safe ("My Chat" -> My_Chat). Other
names can map to the same folder ("my chat", "My_Chat", or "parks"/"Parks" on
Windows), so each folder records whose it is in ``.owner``: a name that finds the
folder taken gets its own, with a short hash ("My_Chat-1a2b3c4d"). Folders saved
before owners existed belong to the first name that saves into them.

A chat's folder is checked to be inside the root before it is deleted or renamed, whatever the
user or chat is called.
"""
import hashlib
import os
import shutil
import tempfile
import threading
from pathlib import Path

from deep_agents_demo.persistence.files import safe_folder_name

INDEX = ".index.json"  # a delivered file can't be named this (clean_name refuses leading dots)
OWNER = ".owner"


def _part(name: str) -> str:
    """One folder name for a user or chat; never "." or ".." (they would leave the root)."""
    safe = safe_folder_name(name)
    return safe.replace(".", "_") if set(safe) == {"."} else safe


def _owner(folder: Path) -> str | None:
    """Whose folder this is, or None (free, or saved before owners existed)."""
    try:
        return (folder / OWNER).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _write(target: Path, data: bytes) -> None:
    """Write through a temporary file, so a crash never leaves half a file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


class ChatFolders:
    """The base of a store with one folder per user and chat under ``root``."""

    store_name: str   # "... is outside the <store_name>"
    contents: str     # "<contents> for a chat named ... already exist in ..."
    kept_for_last: tuple[str, ...] = ()  # deleted after everything else but the owner file

    def __init__(self, root: Path):
        self.root = Path(root)
        self.lock = threading.RLock()  # tool calls in one step run in parallel threads

    def folder(self, user: str, chat: str) -> Path:
        return self._claim(self._claim(self.root, user), chat)

    @staticmethod
    def _claim(parent: Path, name: str) -> Path:
        """``name``'s folder under ``parent``: the one with its hash if it has one (it keeps
        it, even after the name that took the safe name is gone), else the safe name,
        unless another name owns that."""
        plain = parent / _part(name)
        hashed = parent / f"{_part(name)}-{hashlib.sha256(name.encode('utf-8')).hexdigest()[:8]}"
        if _owner(hashed) == name:
            return hashed
        owner = _owner(plain)
        return plain if owner is None or owner == name else hashed

    @staticmethod
    def _own(folder: Path, name: str, replace: bool = False) -> None:
        if replace or _owner(folder) is None:
            _write(folder / OWNER, name.encode("utf-8"))

    def _inside(self, folder: Path) -> Path:
        """``folder``, after checking it is inside the root (never delete or move outside)."""
        if self.root.resolve() not in folder.resolve().parents:
            raise ValueError(f"{folder} is outside the {self.store_name}")
        return folder

    def chats(self, user: str) -> set[str]:
        """The names of this user's chats that have an index here (a chat's own folder, read by its owner file)."""
        with self.lock:
            base = self._claim(self.root, user)
            found: set[str] = set()
            if not base.is_dir():
                return found
            for child in base.iterdir():
                name = _owner(child)
                if name is not None and (child / INDEX).exists() and self._claim(base, name) == child:
                    found.add(name)
            return found

    def delete_chat(self, user: str, chat: str) -> None:
        self._delete(user, chat)

    def rename_chat(self, user: str, old: str, new: str) -> bool:
        return self._rename(user, old, new)

    def _delete(self, user: str, chat: str) -> None:
        """Remove a chat's folder. The owner file goes last, so a delete stopped midway
        still finds this folder (not another name's) when it is run again."""
        with self.lock:
            folder = self._inside(self.folder(user, chat))
            if not folder.exists():
                return
            for child in list(folder.iterdir()):
                if child.name == OWNER or child.name in self.kept_for_last:
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            for name in self.kept_for_last:
                (folder / name).unlink(missing_ok=True)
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

    def _target(self, user: str, new: str, source: Path) -> Path:
        """Where a rename to ``new`` moves ``source``."""
        return self.folder(user, new)

    def _rename(self, user: str, old: str, new: str) -> bool:
        """Move a chat's folder to its new name; refuse if ``new`` already has one. True if
        something moved."""
        with self.lock:
            source = self._inside(self.folder(user, old))
            target = self._inside(self._target(user, new, source))
            if not source.exists():
                return False
            if target.exists() and target.resolve() != source.resolve():
                raise ValueError(f"{self.contents} for a chat named {new!r} already exist in {target}.")
            source.rename(target)
            try:
                self._own(target, new, replace=True)
            except BaseException:  # the files go back, so the chat still finds them under its old name
                try:
                    target.rename(source)
                except OSError:
                    pass  # the error the user sees is why the rename stopped
                raise
            return True
