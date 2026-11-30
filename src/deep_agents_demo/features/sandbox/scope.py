"""Which chat a sandbox command belongs to, and that chat's folder in the sandbox."""
import hashlib
from dataclasses import dataclass

from deep_agents_demo.persistence.chats import valid_name
from deep_agents_demo.persistence.files import safe_folder_name


def _has_uppercase(name: str) -> bool:
    return name != name.lower()


def _hashed(folder: str, original: str) -> str:
    """``folder`` plus a hash of the original name, so look-alikes get different folders."""
    return f"{folder}-{hashlib.sha1(original.encode()).hexdigest()[:6]}"


def chat_folder(root: str, user: str, chat: str) -> str:
    """``<root>/<user folder>/<chat>``; look-alike names get different folders. A name with an
    uppercase letter gets a hash suffix, so "Parks" and "parks" never share a folder on a
    case-insensitive disk.

    Raises ValueError for a user or chat that could name something outside its own folder.
    """
    for what, value in (("user", user), ("chat", chat)):
        if value in ("", ".", "..") or any(c in value for c in ("/", "\\", "\x00")):
            raise ValueError(f"Unsafe {what} name for a sandbox folder: {value!r}")
    if not valid_name(chat):
        raise ValueError(f"Unsafe chat name for a sandbox folder: {chat!r}")
    folder = safe_folder_name(user)
    if folder.startswith("."):
        folder = "_" + folder  # never a dot-directory of /sandbox (.venv, .cache...)
    if folder != user or _has_uppercase(user):
        folder = _hashed(folder, user)
    if _has_uppercase(chat):
        chat = _hashed(chat, chat)
    return f"{root.rstrip('/')}/{folder}/{chat}"


@dataclass
class ChatScope:
    """The current user and chat. Mutable: the runtime updates it on /new, /switch and /rename."""
    user: str
    chat: str

    def folder(self, root: str) -> str:
        return chat_folder(root, self.user, self.chat)
