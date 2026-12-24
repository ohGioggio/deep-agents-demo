"""The pipeline execution store: one row per execution (``pipeline_runs``) and one per node it ran
(``pipeline_nodes``), in SQLite. It is a ``ChatStore``: executions follow /rename and /delete.

An execution is ``running`` while some process holds its lease (its pid and host, kept fresh by a
heartbeat). A ``running`` row whose heartbeat is older than ``STALE_SECONDS``, or whose process is gone
from this host, is stale: it reads as ``interrupted`` and can be taken over with ``take_lease``.
Every read is scoped to one (user, chat).
"""
from __future__ import annotations

import json
import os
import socket
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass

STALE_SECONDS = 600
MAX_BYTES = 64 * 1024
CUT_NOTE = "…(cut)"
RESUMABLE = ("stopped", "interrupted")

SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id TEXT PRIMARY KEY,
    user TEXT NOT NULL,
    chat TEXT NOT NULL,
    pipeline TEXT NOT NULL,
    revision INTEGER NOT NULL,
    definition TEXT NOT NULL,
    inputs TEXT NOT NULL,
    status TEXT NOT NULL,
    started REAL NOT NULL,
    finished REAL,
    outputs TEXT,
    error TEXT,
    pid INTEGER NOT NULL,
    host TEXT NOT NULL,
    heartbeat REAL NOT NULL,
    stop_requested INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS pipeline_runs_by_chat ON pipeline_runs (user, chat, started);
CREATE TABLE IF NOT EXISTS pipeline_nodes (
    run_id TEXT NOT NULL,
    node TEXT NOT NULL,
    status TEXT NOT NULL,
    started REAL NOT NULL,
    finished REAL,
    input TEXT,
    output TEXT,
    error TEXT,
    truncated INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, node)
);
CREATE TABLE IF NOT EXISTS pipeline_memos (
    run_id TEXT NOT NULL,
    node TEXT NOT NULL,
    memo TEXT NOT NULL,
    PRIMARY KEY (run_id, node)
);
"""

RUN_COLUMNS = ("id, user, chat, pipeline, revision, definition, inputs, status, started, finished, "
               "outputs, error, pid, host, heartbeat, stop_requested")


@dataclass(frozen=True)
class RunRow:
    id: str
    user: str
    chat: str
    pipeline: str
    revision: int
    definition: str
    inputs: dict
    status: str
    started: float
    finished: float | None
    outputs: object
    error: str | None
    pid: int
    host: str
    heartbeat: float
    stop_requested: bool


@dataclass(frozen=True)
class NodeRow:
    node: str
    status: str
    started: float
    finished: float | None
    input: object
    output: object
    error: str | None
    truncated: bool


def _alive(pid: int) -> bool:
    """Is a process with this pid running on this machine? (No psutil; no real signal on Windows.)"""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED: it exists, we may not open it
        try:
            code = wintypes.DWORD()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == 259  # STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _stale(status: str, heartbeat: float, pid: int, host: str, now: float) -> bool:
    if status != "running":
        return False
    if now - heartbeat > STALE_SECONDS:
        return True
    return host == socket.gethostname() and not _alive(pid)


def _pack(value) -> tuple[str | None, bool]:
    """JSON text of a value; over MAX_BYTES it becomes a string cut at a character, ending in the note."""
    if value is None:
        return None, False
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text.encode("utf-8")) <= MAX_BYTES:
        return text, False
    room = MAX_BYTES - len(CUT_NOTE.encode("utf-8")) - 2  # json.dumps quotes the string again
    cut = text.encode("utf-8")[:room].decode("utf-8", "ignore") + CUT_NOTE
    # Escapes (quotes, backslashes) can grow it; shrink until the stored text fits.
    while len(json.dumps(cut, ensure_ascii=False).encode("utf-8")) > MAX_BYTES:
        cut = cut[: -len(CUT_NOTE) - max(1, len(cut) // 50)] + CUT_NOTE
    return json.dumps(cut, ensure_ascii=False), True


def _unpack(text):
    return None if text is None else json.loads(text)


class PipelineRunStore:
    """Executions of pipelines and their nodes. Every method holds ``lock`` (one connection, several threads)."""

    thread_markers = (":pipeline:",)

    def __init__(self, path):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=30)
        with self.lock:
            self.db.executescript(SCHEMA)

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def _tx(self, work):
        """Run ``work()`` inside BEGIN IMMEDIATE; commit, or roll back if it raises."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                result = work()
                self.db.execute("COMMIT")
            except BaseException:  # a failed COMMIT too: it leaves the transaction open
                if self.db.in_transaction:
                    self.db.execute("ROLLBACK")
                raise
            return result

    def _row(self, raw) -> RunRow:
        (rid, user, chat, pipeline, revision, definition, inputs, status, started, finished, outputs,
         error, pid, host, heartbeat, stop) = raw
        if _stale(status, heartbeat, pid, host, time.time()):
            status = "interrupted"
        return RunRow(rid, user, chat, pipeline, revision, definition, _unpack(inputs), status, started,
                      finished, _unpack(outputs), error, pid, host, heartbeat, bool(stop))

    def create(self, user, chat, run_id, pipeline, revision, definition: str, inputs: dict, pid: int,
               host: str) -> None:
        now = time.time()
        with self.lock:
            self.db.execute(
                f"INSERT INTO pipeline_runs ({RUN_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, user, chat, pipeline, revision, definition, json.dumps(inputs, default=str),
                 "running", now, None, None, None, pid, host, now, 0))

    def get(self, user, chat, run_id) -> RunRow | None:
        with self.lock:
            raw = self.db.execute(f"SELECT {RUN_COLUMNS} FROM pipeline_runs WHERE user = ? AND chat = ? "
                                  "AND id = ?", (user, chat, run_id)).fetchone()
        return None if raw is None else self._row(raw)

    def list(self, user, chat, pipeline=None, limit=20) -> list[RunRow]:
        """The chat's executions, newest first; a stale ``running`` one reads as ``interrupted``."""
        sql = f"SELECT {RUN_COLUMNS} FROM pipeline_runs WHERE user = ? AND chat = ?"
        args: list = [user, chat]
        if pipeline is not None:
            sql += " AND pipeline = ?"
            args.append(pipeline)
        with self.lock:
            rows = self.db.execute(sql + " ORDER BY started DESC, rowid DESC LIMIT ?",
                                   (*args, limit)).fetchall()
        return [self._row(raw) for raw in rows]

    _OWNER = "EXISTS (SELECT 1 FROM pipeline_runs WHERE id = ? AND pid = ? AND host = ? AND status = 'running')"

    def finish(self, run_id, status, outputs=None, error=None, *, pid, host) -> bool:
        """Record the end, only if this pid and host still hold the running execution; True if written."""
        with self.lock:
            cursor = self.db.execute(
                "UPDATE pipeline_runs SET status = ?, finished = ?, outputs = ?, error = ? "
                "WHERE id = ? AND pid = ? AND host = ? AND status = 'running'",
                (status, time.time(), None if outputs is None else json.dumps(outputs, default=str),
                 error, run_id, pid, host))
            return cursor.rowcount == 1

    def mark_interrupted(self, run_id, *, pid, host) -> bool:
        """Make a run this pid and host hold read as ``interrupted`` at once (its heartbeat goes to 0,
        so it is stale and a resume can take it over); True if it was held."""
        with self.lock:
            cursor = self.db.execute(
                "UPDATE pipeline_runs SET heartbeat = 0 WHERE id = ? AND pid = ? AND host = ? "
                "AND status = 'running'", (run_id, pid, host))
            return cursor.rowcount == 1

    def heartbeat(self, run_id, *, pid, host) -> bool:
        with self.lock:
            cursor = self.db.execute(
                "UPDATE pipeline_runs SET heartbeat = ? WHERE id = ? AND pid = ? AND host = ? "
                "AND status = 'running'", (time.time(), run_id, pid, host))
            return cursor.rowcount == 1

    def node_started(self, run_id, node, input: dict, *, pid, host) -> bool:
        text, cut = _pack(input)
        with self.lock:
            cursor = self.db.execute(
                "INSERT OR REPLACE INTO pipeline_nodes (run_id, node, status, started, finished, input, "
                f"output, error, truncated) SELECT ?,?,?,?,?,?,?,?,? WHERE {self._OWNER}",
                (run_id, node, "running", time.time(), None, text, None, None, int(cut), run_id, pid, host))
            return cursor.rowcount == 1

    def node_finished(self, run_id, node, status, output=None, error=None, *, pid, host) -> bool:
        text, cut = _pack(output)
        with self.lock:
            cursor = self.db.execute(
                "UPDATE pipeline_nodes SET status = ?, finished = ?, output = ?, error = ?, "
                f"truncated = MAX(truncated, ?) WHERE run_id = ? AND node = ? AND {self._OWNER}",
                (status, time.time(), text, error, int(cut), run_id, node, run_id, pid, host))
            return cursor.rowcount == 1

    def node_memo(self, run_id, node, memo: dict, *, pid, host) -> bool:
        """Keep a note an op makes about its node's effect (kept apart from the node row, which a
        re-run of the node rewrites); only for the pid and host that hold the running execution."""
        with self.lock:
            cursor = self.db.execute(
                f"INSERT OR REPLACE INTO pipeline_memos (run_id, node, memo) SELECT ?,?,? WHERE {self._OWNER}",
                (run_id, node, json.dumps(memo, default=str), run_id, pid, host))
            return cursor.rowcount == 1

    def node_memo_get(self, run_id, node) -> dict | None:
        with self.lock:
            raw = self.db.execute("SELECT memo FROM pipeline_memos WHERE run_id = ? AND node = ?",
                                  (run_id, node)).fetchone()
        return None if raw is None else json.loads(raw[0])

    def nodes(self, run_id) -> list[NodeRow]:
        with self.lock:
            rows = self.db.execute(
                "SELECT node, status, started, finished, input, output, error, truncated "
                "FROM pipeline_nodes WHERE run_id = ? ORDER BY started, rowid", (run_id,)).fetchall()
        return [NodeRow(n, s, st, fi, _unpack(i), _unpack(o), e, bool(t)) for n, s, st, fi, i, o, e, t in rows]

    def request_stop(self, user, chat, run_id) -> str:
        """``stopping`` (flagged a running run), ``cancelled`` (a stopped or interrupted run), else
        ``finished`` or ``unknown``."""
        def work():
            raw = self.db.execute(
                "SELECT status, heartbeat, pid, host FROM pipeline_runs WHERE user = ? AND chat = ? AND id = ?",
                (user, chat, run_id)).fetchone()
            if raw is None:
                return "unknown"
            status, heartbeat, pid, host = raw
            if _stale(status, heartbeat, pid, host, time.time()):
                status = "interrupted"
            if status == "running":
                self.db.execute("UPDATE pipeline_runs SET stop_requested = 1 WHERE id = ?", (run_id,))
                return "stopping"
            if status in RESUMABLE:
                self.db.execute("UPDATE pipeline_runs SET status = 'cancelled', finished = ? WHERE id = ?",
                                (time.time(), run_id))
                return "cancelled"
            return "finished"
        return self._tx(work)

    def stop_requested(self, run_id) -> bool:
        with self.lock:
            raw = self.db.execute("SELECT stop_requested FROM pipeline_runs WHERE id = ?",
                                  (run_id,)).fetchone()
        return bool(raw and raw[0])

    def take_lease(self, user, chat, run_id, pid, host) -> bool:
        """Claim a stopped, interrupted or stale running execution; False if it is final or held."""
        def work():
            raw = self.db.execute(
                "SELECT status, heartbeat, pid, host FROM pipeline_runs WHERE user = ? AND chat = ? AND id = ?",
                (user, chat, run_id)).fetchone()
            if raw is None:
                return False
            status, heartbeat, old_pid, old_host = raw
            if _stale(status, heartbeat, old_pid, old_host, time.time()):
                status = "interrupted"
            if status not in RESUMABLE:
                return False
            cursor = self.db.execute(
                "UPDATE pipeline_runs SET status = 'running', pid = ?, host = ?, heartbeat = ?, "
                "stop_requested = 0, finished = NULL WHERE id = ? AND user = ? AND chat = ? "
                "AND status = ? AND heartbeat = ? AND pid = ? AND host = ?",
                (pid, host, time.time(), run_id, user, chat, raw[0], heartbeat, old_pid, old_host))
            return cursor.rowcount == 1
        return self._tx(work)

    def chats(self, user) -> set[str]:
        with self.lock:
            return {row[0] for row in self.db.execute("SELECT DISTINCT chat FROM pipeline_runs WHERE user = ?",
                                                      (user,)).fetchall()}

    def rename_chat(self, user, old, new) -> bool:
        with self.lock:
            if old != new and self.db.execute("SELECT 1 FROM pipeline_runs WHERE user = ? AND chat = ? LIMIT 1",
                                              (user, new)).fetchone():
                raise ValueError(f"Pipeline runs for a chat named {new!r} already exist.")
            cursor = self.db.execute("UPDATE pipeline_runs SET chat = ? WHERE user = ? AND chat = ?",
                                     (new, user, old))
            return cursor.rowcount > 0

    def delete_chat(self, user, chat) -> None:
        def work():
            for table in ("pipeline_nodes", "pipeline_memos"):
                self.db.execute(f"DELETE FROM {table} WHERE run_id IN "
                                "(SELECT id FROM pipeline_runs WHERE user = ? AND chat = ?)", (user, chat))
            self.db.execute("DELETE FROM pipeline_runs WHERE user = ? AND chat = ?", (user, chat))
        self._tx(work)
