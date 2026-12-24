"""One way to open a store's SQLite database.

The connection is shared by several threads (``check_same_thread=False``), so the store that
opens it has a lock and holds it in every method. A ``timeout`` or ``isolation_level`` is the
store's own choice and is passed through.

``PRAGMA user_version`` records the schema: the number of the store's last migration, or 1 if it
has none. Files made before it say 0, so whether a migration is needed is decided by what the
database holds, never by the number. A higher number (a newer app) is opened and left as it is.
"""
import sqlite3

# A migration: (is it needed?, apply it). ``apply`` runs inside a transaction, so it uses
# ``db.execute`` only (``executescript`` would commit).
Migration = tuple


def open_database(path, schema: str, *, migrations: tuple[Migration, ...] = (), **options) -> sqlite3.Connection:
    """Connect, run the migrations still needed and then ``schema`` (``IF NOT EXISTS`` statements).
    The connection is closed if any of that fails."""
    db = sqlite3.connect(str(path), check_same_thread=False, **options)
    try:
        for needed, apply in migrations:
            if needed(db):
                _migrate(db, needed, apply)
        db.executescript(schema)
        _record_version(db, max(1, len(migrations)))
    except BaseException:
        db.close()
        raise
    return db


def _migrate(db, needed, apply) -> None:
    """All or nothing, under the write lock: a connection that waited for it finds nothing to do."""
    db.execute("BEGIN IMMEDIATE")
    try:
        if needed(db):
            apply(db)
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise


def _record_version(db, version: int) -> None:
    if db.execute("PRAGMA user_version").fetchone()[0] >= version:
        return
    try:
        db.execute(f"PRAGMA user_version = {int(version)}")
    except sqlite3.OperationalError:  # read-only or busy: the database still works; a later open writes it
        pass
