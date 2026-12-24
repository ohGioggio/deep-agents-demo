"""Which chat a sandbox command belongs to, and that chat's folder in the sandbox."""
from dataclasses import dataclass

from deep_agents_demo.persistence.chats import valid_name
from deep_agents_demo.persistence.files import has_uppercase, hashed, user_folder


def chat_folder(root: str, user: str, chat: str) -> str:
    """``<root>/<user folder>/<chat>``; look-alike names get different folders. A name with an
    uppercase letter gets a hash suffix, so "Parks" and "parks" never share a folder on a
    case-insensitive disk.

    Raises ValueError for a user or chat that could name something outside its own folder.
    """
    if chat in ("", ".", "..") or any(c in chat for c in ("/", "\\", "\x00")):
        raise ValueError(f"Unsafe chat name for a sandbox folder: {chat!r}")
    if not valid_name(chat):
        raise ValueError(f"Unsafe chat name for a sandbox folder: {chat!r}")
    folder = user_folder(user)
    if has_uppercase(chat):
        chat = hashed(chat, chat)
    return f"{root.rstrip('/')}/{folder}/{chat}"


@dataclass
class ChatScope:
    """The current user and chat. Mutable: the runtime updates it on /new, /switch and /rename."""
    user: str
    chat: str

    def folder(self, root: str) -> str:
        return chat_folder(root, self.user, self.chat)

    def pinned(self) -> "ChatScope":
        """A frozen copy: a /switch or /rename on this scope never moves it."""
        return PinnedScope(self.user, self.chat)


class PinnedScope(ChatScope):
    """A ChatScope that refuses assignment once built (for work that must stay in one chat)."""

    def __setattr__(self, name, value):
        if "chat" in self.__dict__:
            raise AttributeError(f"A pinned scope can't change {name!r}")
        super().__setattr__(name, value)

    def pinned(self) -> "ChatScope":
        return self
