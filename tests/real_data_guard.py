"""A guard against tests opening the real ``data/`` folder or ``demo_checkpoints.sqlite``.

``install()`` wraps ``sqlite3.connect`` and ``QdrantClient`` so that a path under the real
``config.DATA`` or ``config.CHECKPOINTS`` raises ``RealDataOpened`` before anything is opened.
Every hit is also kept in ``HITS``: code that catches the error (the start-up loader keeps it to
re-raise later) can't hide it. The databases tests make also skip the wait for the disk after
each save, which only guards against a power cut: on GitHub's Windows machines it was most of the
time. ``python tests/guarded.py PATTERN`` runs test files under it.
"""
import contextlib
import functools
import sqlite3
from pathlib import Path

from deep_agents_demo import config

HITS: list[str] = []
ROOTS = (Path(config.DATA).resolve(), Path(config.CHECKPOINTS).resolve())


class RealDataOpened(AssertionError):
    """A test reached the real data folder or checkpoints."""


def is_real(path) -> bool:
    if path is None or isinstance(path, int):
        return False
    text = str(path)
    if not text or text == ":memory:" or text.startswith(("http:", "https:")):
        return False
    if text.startswith("file:"):
        text = text[5:].split("?", 1)[0]
    try:
        resolved = Path(text).resolve()
    except (OSError, ValueError):
        return False
    return any(resolved == root or root in resolved.parents for root in ROOTS)


def check(what: str, path) -> None:
    if is_real(path):
        HITS.append(f"{what}({path})")
        raise RealDataOpened(f"a test opened the real data: {what}({path})")


def install() -> None:
    """Idempotent: the wrappers go in once per process."""
    if getattr(sqlite3.connect, "real_data_guard", False):
        return
    connect = sqlite3.connect

    @functools.wraps(connect)
    def guarded_connect(database, *args, **kwargs):
        check("sqlite3.connect", database)
        db = connect(database, *args, **kwargs)
        with contextlib.suppress(sqlite3.Error):  # a damaged or locked file: the test's own call says so
            db.execute("PRAGMA synchronous=OFF")
        return db
    guarded_connect.real_data_guard = True
    sqlite3.connect = guarded_connect

    import qdrant_client
    init = qdrant_client.QdrantClient.__init__

    @functools.wraps(init)
    def guarded_init(self, *args, **kwargs):
        for value in (*args[:1], kwargs.get("location"), kwargs.get("path")):
            check("QdrantClient", value)
        return init(self, *args, **kwargs)
    qdrant_client.QdrantClient.__init__ = guarded_init
