"""Chat (thread) management on top of LangGraph's SQLite checkpoints.

A chat is a LangGraph thread whose ID is the JSON pair ``[user, name]``, so every
operation here is scoped to one user. Messages are rebuilt through the compiled
agent's ``get_state``: recent LangGraph versions store only the channels that
changed in each checkpoint, so the raw rows don't hold the full conversation.
"""
from __future__ import annotations

import builtins
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Protocol

from deep_agents_demo.persistence.files import unportable_path

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")


def thread_id(user: str, name: str) -> str:
    return json.dumps([user, name])


def valid_name(name: str) -> bool:
    return bool(NAME_RE.fullmatch(name or ""))


def valid_new_name(name: str) -> bool:
    """A name a chat may be given: also one that can be a folder everywhere (``nul`` can't on
    Windows). A chat that already has such a name can still be opened, renamed and deleted."""
    return valid_name(name) and unportable_path(name) is None


def new_name(now=None) -> str:
    return f"chat-{(now or datetime.now()):%Y%m%d-%H%M%S}"


def _text(message) -> str:
    content = message.content
    if isinstance(content, list):
        content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return " ".join(str(content).split())


def _why(error: BaseException) -> str:
    """The error's text, with the advice a file in use needs (a locked file is an OSError)."""
    if isinstance(error, OSError):
        return f"{error}; if a file of this chat is open in another program, close it first"
    return str(error)


def shorten(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


@dataclass
class ChatInfo:
    name: str
    turns: int
    updated: str  # ISO timestamp of the latest checkpoint
    first: str
    last: str


# Agent runs of a chat's plans, rooms, swarms and delegated tasks (core.delegation) live on threads
# named "<chat thread><marker>...".
ORCHESTRATION_THREADS = (":plan:", ":room:", ":swarm:", ":task:")


class ChatStore(Protocol):
    """A per-chat store that follows /rename and /delete. It may also have a
    ``thread_markers: tuple[str, ...]`` attribute: the markers of the agent threads it
    runs under a chat ("<chat thread><marker>..."), which then move and go with the chat.
    It may also have ``chats(user) -> set[str]``: the chat names it holds something for, so a
    chat that never had an agent turn (only a pipeline run, say) is still a chat."""

    def rename_chat(self, user: str, old: str, new: str) -> bool | None:
        """Move the chat's data; True if something moved, False if there was nothing to move
        (None counts as moved). Refuse, before moving anything, if ``new`` already has data."""

    def delete_chat(self, user: str, chat: str) -> None: ...


class Chats:
    """List, show, rename and delete one user's chats."""

    def __init__(self, saver, agent, user: str, outputs=None, runs=None, attachments=None, stores=()):
        self.saver, self.agent, self.user = saver, agent, user
        self.outputs = outputs  # an OutputStore: a chat's delivered files go where the chat goes
        self.runs = runs  # a RunStore: a chat's recorded turns go where the chat goes
        self.attachments = attachments  # an AttachmentStore: a chat's attachment records go with it
        self.stores = tuple(stores)  # more per-chat stores (ChatStore), after the attachments

    @property
    def _stores(self) -> list:
        """The stores that follow a chat: outputs, attachments, the extra ones, runs last
        (a rename of the runs is one UPDATE, so it needs no undo)."""
        ordered = [self.outputs, self.attachments, *self.stores, self.runs]
        return [s for s in ordered if s is not None]

    def markers(self) -> tuple[str, ...]:
        """The thread markers of a chat's sub-threads: the orchestration ones plus each store's."""
        found = list(ORCHESTRATION_THREADS)
        for store in self._stores:
            for marker in getattr(store, "thread_markers", ()):
                if marker not in found:
                    found.append(marker)
        return tuple(found)

    def _config(self, name):
        return {"configurable": {"thread_id": thread_id(self.user, name)}}

    def _store_chats(self) -> set[str]:
        found: set[str] = set()
        for store in self._stores:
            chats = getattr(store, "chats", None)
            if chats is not None:
                found |= set(chats(self.user))
        return found

    def names(self) -> list[str]:
        """The user's chats: those with a checkpoint, and those only a store holds something for."""
        with self.saver.cursor() as cur:
            cur.execute("SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint_ns = ''")
            rows = [r[0] for r in cur.fetchall()]
        names = []
        for raw in rows:
            try:
                owner, name = json.loads(raw)
            except (ValueError, TypeError):
                continue  # not a chat created by this CLI
            if owner == self.user:
                names.append(name)
        return names + sorted(self._store_chats() - set(names))

    def has_checkpoint(self, name: str) -> bool:
        """Has the chat had an agent turn (a checkpoint)? A chat only a store holds something for has not."""
        return self.saver.get_tuple(self._config(name)) is not None

    def exists(self, name: str) -> bool:
        return self.has_checkpoint(name) or name in self._store_chats()

    def state(self, name: str) -> dict:
        """The chat's saved values: its messages, and its summary when it has one."""
        return self.agent.get_state(self._config(name)).values

    def messages(self, name: str):
        return self.state(name).get("messages", [])

    def info(self, name: str) -> ChatInfo:
        state = self.agent.get_state(self._config(name))
        humans = [_text(m) for m in state.values.get("messages", []) if m.type == "human"]
        return ChatInfo(name, len(humans), state.created_at or "",
                        humans[0] if humans else "", humans[-1] if humans else "")

    def list(self) -> list[ChatInfo]:
        return sorted((self.info(n) for n in self.names()), key=lambda c: c.updated, reverse=True)

    def transcript(self, name: str) -> builtins.list[tuple[str, str]]:
        """(speaker, text) pairs: user messages and the agent's final replies."""
        lines = []
        for message in self.messages(name):
            text = _text(message)
            if message.type == "human":
                lines.append(("You", text))
            elif message.type == "ai" and text and not getattr(message, "tool_calls", None):
                lines.append(("Agent", text))
        return lines

    def delete(self, name: str) -> None:
        """Delete the chat's files, attachment records, runs, plan, room and swarm threads,
        then its checkpoints.

        Every step is idempotent, and the checkpoints go last: a step that fails leaves
        the chat listed, and running the delete again finishes what is left. Runs go
        before the checkpoints, so no run outlives its chat."""
        chat = thread_id(self.user, name)
        try:
            for store in self._stores:
                store.delete_chat(self.user, name)
            for extra in self._sub_threads(chat, self.markers()):  # plans', rooms', swarms'... agent runs
                self.saver.delete_thread(extra)
            self.saver.delete_thread(chat)
        except Exception as error:
            raise ValueError(f"Chat {name!r} may be partly deleted ({_why(error)}); "
                             "run the delete again.") from error

    def _sub_threads(self, chat: str, markers: tuple[str, ...]) -> builtins.list[str]:
        """The agent threads run under a chat: "<chat thread><marker>..." for each marker
        (":plan:", ":room:", ":swarm:" and the stores' own)."""
        found = []
        with self.saver.cursor() as cur:
            for marker in markers:
                prefix = f"{chat}{marker}"
                cur.execute("SELECT DISTINCT thread_id FROM checkpoints "
                            "WHERE substr(thread_id, 1, ?) = ?", (len(prefix), prefix))
                found += [row[0] for row in cur.fetchall()]
        return found

    def rename(self, old: str, new: str) -> None:
        if not self.exists(old):
            raise ValueError(f"No chat named {old!r}.")
        if not valid_name(new):
            raise ValueError(f"Invalid chat name {new!r}: use letters, digits, '.', '_' or '-'.")
        if not valid_new_name(new):
            raise ValueError(f"Invalid chat name {new!r}: {unportable_path(new)}.")
        # Only a checkpoint blocks here: a store that already holds something under the new name
        # refuses by itself (files, attachments, pipeline runs), and a rename that put a chat back
        # after a failed undo must not trip over the leftovers the failure left under the old name.
        if self.has_checkpoint(new):
            raise ValueError(f"A chat named {new!r} already exists.")
        # The steps run checkpoints, then each store (files, attachment records, extra
        # stores, runs). A failing step undoes the ones before it, last first. The last
        # store (the runs, when there are any) needs no undo: nothing follows it, and the
        # runs' UPDATE is one statement, so when it fails nothing has moved.
        #
        # Ruling: the checkpoints, the runs and the stores' files are in different places
        # and can't be made atomic together, so an undo can itself fail. Then the rename
        # is not all-or-nothing, and it is always reported with the exact fix, never
        # silently left split. The checkpoints are undone last, so whichever undo fails,
        # the chat is still listed under the new name, as the message says.
        markers = self.markers()
        undo: list[Callable[[], object]] = []  # the undo steps of the steps that have moved
        try:
            moved_threads = self._move_checkpoints(old, new, markers)
            # Undo only what moved: the target's own data is never touched by a put-back.
            undo.append(lambda: self._move_checkpoints(new, old, markers, only=moved_threads))
            stores = self._stores
            for i, store in enumerate(stores):
                moved = store.rename_chat(self.user, old, new)
                if i < len(stores) - 1 and moved is not False:  # the last needs no undo
                    undo.append(partial(store.rename_chat, self.user, new, old))
        except BaseException as error:
            for step in reversed(undo):
                try:
                    step()
                except Exception as failed:
                    raise ValueError(f"Couldn't rename chat {old!r} to {new!r} ({_why(error)}), and "
                                     f"putting it back failed ({_why(failed)}). The chat is now named "
                                     f"{new!r}: switch to it (/switch {new}), then /rename {old} "
                                     f"(or --rename-thread {new} {old})."
                                     ) from failed
            if isinstance(error, Exception):
                raise ValueError(f"Couldn't rename chat {old!r} (nothing was changed: {_why(error)}); "
                                 "try again.") from error
            raise

    def _move_checkpoints(self, old: str, new: str, markers: tuple[str, ...],
                          only: builtins.list[str] | None = None) -> builtins.list[str]:
        """Move a chat's thread and its sub-threads from ``old`` to ``new``; returns the thread
        ids (under ``new``) it moved. With ``only`` (thread ids under ``old``), moves just those."""
        # SqliteSaver inherits copy_thread from the base class, which raises
        # NotImplementedError, so move the rows: a thread lives in exactly two
        # tables, both keyed by thread_id. One transaction keeps it all-or-nothing.
        source, target = thread_id(self.user, old), thread_id(self.user, new)
        moved: list[str] = []
        with self.saver.cursor(transaction=True) as cur:
            # The cursor commits even when its block raises, so end the transaction here.
            try:
                ids: set[str] = set()
                for table in ("checkpoints", "writes"):
                    cur.execute(f"SELECT DISTINCT thread_id FROM {table} WHERE thread_id = ?", (source,))
                    ids |= {row[0] for row in cur.fetchall()}
                    # Its sub-threads (plans, rooms, swarms, the stores' own) move with it.
                    for marker in markers:
                        prefix = f"{source}{marker}"
                        cur.execute(f"SELECT DISTINCT thread_id FROM {table} WHERE substr(thread_id, 1, ?) = ?",
                                    (len(prefix), prefix))
                        ids |= {row[0] for row in cur.fetchall()}
                if only is not None:
                    ids &= set(only)
                for old_id in sorted(ids):
                    new_id = target + old_id[len(source):]
                    for table in ("checkpoints", "writes"):
                        cur.execute(f"UPDATE {table} SET thread_id = ? WHERE thread_id = ?", (new_id, old_id))
                    moved.append(new_id)
                self.saver.conn.commit()
            except BaseException:
                self.saver.conn.rollback()
                raise
        return moved
