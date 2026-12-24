"""The decision log: one row per question a decision model answered, in ``data/decisions.sqlite``.

The state a question was asked about may hold anything a user typed, so it is stored *redacted
first, then cut* to ``STATE_CHARS`` characters (a key that crosses the cut is never stored in
part). ``state_hash`` is the sha256 of the full, unredacted text: it lets two rows be matched
without keeping what they said. ``redact`` is passed in (persistence sits below ``core``).
``threshold`` and ``outcome`` stay empty until the pipeline's switch can fill them. Note the hash
is of the unredacted text: a low-entropy state (a short word, a number) can be guessed from it.

Every text column is redacted except ``user`` (in ``answer_json``, every string; see ``redacted``): an app user name is a validated short name, and
redacting it would break the per-user listing (and could merge two users). One call with several questions makes several rows that share a
``call_id``; the call's tokens are on its first row only (the others hold NULL), so a SUM over
rows is the real usage. ``latency_ms`` is per call and repeated on every row of it.
"""
import hashlib
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from deep_agents_demo.persistence.database import open_database

STATE_CHARS = 500

TABLE = """
CREATE TABLE IF NOT EXISTS decisions (
    call_id TEXT NOT NULL,   -- one per provider call; shared by the rows of its questions
    at REAL NOT NULL,
    user TEXT NOT NULL,
    source TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    question TEXT NOT NULL,
    state_hash TEXT NOT NULL,
    state TEXT NOT NULL,
    answer_json TEXT NOT NULL,
    threshold REAL,
    outcome TEXT,
    latency_ms INTEGER NOT NULL,      -- the whole call's, repeated on each of its rows
    input_tokens INTEGER,             -- the call's, on its first row only (NULL on the others)
    output_tokens INTEGER
)
"""
SCHEMA = TABLE + """;
CREATE INDEX IF NOT EXISTS decisions_by_user ON decisions (user, at);
"""

COLUMNS = ("call_id, at, user, source, provider, model, question, state_hash, state, answer_json, threshold, "
           "outcome, latency_ms, input_tokens, output_tokens")


def _before_call_id(db) -> bool:
    columns = [row[1] for row in db.execute("PRAGMA table_info(decisions)")]
    return bool(columns) and "call_id" not in columns


def _add_call_id(db) -> None:
    """A table from before ``call_id`` is rebuilt: each old row becomes a call of its own, and
    the token columns may now be NULL."""
    db.execute("ALTER TABLE decisions RENAME TO decisions_old")
    db.execute(TABLE)
    db.execute(f"INSERT INTO decisions ({COLUMNS}) SELECT lower(hex(randomblob(8))), "
               f"{COLUMNS.removeprefix('call_id, ')} FROM decisions_old")
    db.execute("DROP TABLE decisions_old")


MIGRATIONS = ((_before_call_id, _add_call_id),)  # 1: call_id


@dataclass
class Decision:
    call_id: str
    at: float
    user: str
    source: str
    provider: str
    model: str
    question: str
    state_hash: str
    state: str
    answer_json: str
    threshold: float | None
    outcome: str | None
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None


MAX_LABEL = 200  # source


def state_text(state) -> str:
    """The state as text: a string as it is, anything else as canonical JSON."""
    return state if isinstance(state, str) else json.dumps(state, sort_keys=True, default=str)


def redacted(value, redact: Callable[[str], str]):
    """``value`` (parsed JSON) with every string in it redacted, object keys too.

    A number with a fraction is kept as it is: a probability's digits are the model's number, and
    redacting them as text would lose the answer (one long fraction in ten passes the card check).
    A whole number is checked as text, so a card number written as a number is still taken."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [redacted(item, redact) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            name = redact(key)
            while name in out:  # two keys redacted to the same text: keep both
                name += "'"
            out[name] = redacted(item, redact)
        return out
    whole = isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    if whole and not isinstance(value, bool):
        text = str(int(value))
        return value if redact(text) == text else redact(text)
    return value


class DecisionLog:
    """Append and read decisions. Every method holds ``lock`` (one connection, several threads)."""

    def __init__(self, path, redact: Callable[[str], str]):
        self.redact = redact
        self.lock = threading.Lock()
        self.db = open_database(path, SCHEMA, migrations=MIGRATIONS)

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def append(self, *, call_id: str, user: str, source: str, provider: str, model: str, question: str, state,
               answer_json: str, latency_ms: int, input_tokens: int | None = None,
               output_tokens: int | None = None, at: float | None = None) -> None:
        text = state_text(state)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        shown = self.redact(text)[:STATE_CHARS]
        asked = self.redact(question)[:STATE_CHARS]
        try:
            answer = json.dumps(redacted(json.loads(answer_json), self.redact))
        except ValueError:  # not JSON: stored as redacted text
            answer = json.dumps({"redacted": self.redact(answer_json)})
        source = self.redact(source)[:MAX_LABEL]  # the user is stored exactly: it is a validated short name
        with self.lock, self.db:
            self.db.execute(f"INSERT INTO decisions ({COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (call_id, time.time() if at is None else at, user, source, provider, model,
                             asked, digest, shown, answer, None, None, latency_ms, input_tokens,
                             output_tokens))

    def recent(self, user: str, limit: int = 20) -> list[Decision]:
        """The user's latest decisions, newest first."""
        with self.lock:
            rows = self.db.execute(f"SELECT {COLUMNS} FROM decisions WHERE user = ? "
                                   "ORDER BY at DESC, rowid DESC LIMIT ?", (user, limit)).fetchall()
        return [Decision(*row) for row in rows]
