"""persistence/database.py: how the four stores open their database, and its schema version.

The old schemas below are the text v0.10.1 wrote; its files all say ``user_version`` 0.
Every database here is made up, in a temporary folder."""
import os
import sqlite3
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import real_data_guard

from deep_agents_demo.persistence.decisions import DecisionLog
from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore
from deep_agents_demo.persistence.runs import RunStore
from deep_agents_demo.persistence.versioned_store import VersionedStore


def setUpModule():
    real_data_guard.install()


OLD_RUNS = """
CREATE TABLE runs (id TEXT PRIMARY KEY, user TEXT NOT NULL, chat TEXT NOT NULL, started_at REAL NOT NULL,
    ended_at REAL NOT NULL, seconds REAL NOT NULL, model TEXT NOT NULL, prompt TEXT NOT NULL,
    model_calls INTEGER NOT NULL, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
    status TEXT NOT NULL);
CREATE INDEX runs_by_user ON runs (user, started_at);
CREATE TABLE run_parts (run_id TEXT NOT NULL, part INTEGER NOT NULL, parent INTEGER, kind TEXT NOT NULL,
    label TEXT NOT NULL, model_calls INTEGER NOT NULL, input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL, seconds REAL NOT NULL, status TEXT NOT NULL, PRIMARY KEY (run_id, part));
INSERT INTO runs VALUES ('r1','alice','c',1.0,2.0,1.0,'m','hi',1,2,3,'done');
INSERT INTO run_parts VALUES ('r1',1,NULL,'plan','p',1,2,3,1.0,'done');
"""

OLD_DECISIONS = """
CREATE TABLE decisions (call_id TEXT NOT NULL, at REAL NOT NULL, user TEXT NOT NULL, source TEXT NOT NULL,
    provider TEXT NOT NULL, model TEXT NOT NULL, question TEXT NOT NULL, state_hash TEXT NOT NULL,
    state TEXT NOT NULL, answer_json TEXT NOT NULL, threshold REAL, outcome TEXT,
    latency_ms INTEGER NOT NULL, input_tokens INTEGER, output_tokens INTEGER);
CREATE INDEX decisions_by_user ON decisions (user, at);
INSERT INTO decisions VALUES ('c1',1.0,'alice','s','p','m','q','h','st','{}',NULL,NULL,5,10,2);
"""

BEFORE_CALL_ID = """
CREATE TABLE decisions (at REAL NOT NULL, user TEXT NOT NULL, source TEXT NOT NULL, provider TEXT NOT NULL,
    model TEXT NOT NULL, question TEXT NOT NULL, state_hash TEXT NOT NULL, state TEXT NOT NULL,
    answer_json TEXT NOT NULL, threshold REAL, outcome TEXT, latency_ms INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL);
CREATE INDEX decisions_by_user ON decisions (user, at);
INSERT INTO decisions VALUES (1.0,'alice','s','p','m','q','h','st','{}',NULL,NULL,5,10,2);
INSERT INTO decisions VALUES (2.0,'alice','s','p','m','q','h','st','{}',NULL,NULL,5,10,2);
"""

OLD_PIPELINE_RUNS = """
CREATE TABLE pipeline_runs (id TEXT PRIMARY KEY, user TEXT NOT NULL, chat TEXT NOT NULL,
    pipeline TEXT NOT NULL, revision INTEGER NOT NULL, definition TEXT NOT NULL, inputs TEXT NOT NULL,
    status TEXT NOT NULL, started REAL NOT NULL, finished REAL, outputs TEXT, error TEXT, pid INTEGER NOT NULL,
    host TEXT NOT NULL, heartbeat REAL NOT NULL, stop_requested INTEGER NOT NULL DEFAULT 0);
CREATE INDEX pipeline_runs_by_chat ON pipeline_runs (user, chat, started);
CREATE TABLE pipeline_nodes (run_id TEXT NOT NULL, node TEXT NOT NULL, status TEXT NOT NULL,
    started REAL NOT NULL, finished REAL, input TEXT, output TEXT, error TEXT,
    truncated INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (run_id, node));
CREATE TABLE pipeline_memos (run_id TEXT NOT NULL, node TEXT NOT NULL, memo TEXT NOT NULL,
    PRIMARY KEY (run_id, node));
INSERT INTO pipeline_runs VALUES ('r1','alice','c','p',1,'{}','{}','done',1.0,2.0,NULL,NULL,1,'h',2.0,0);
"""

OLD_VERSIONED = """
CREATE TABLE skills (id INTEGER PRIMARY KEY, scope TEXT NOT NULL, owner TEXT NOT NULL, name TEXT NOT NULL,
    current_version INTEGER NOT NULL, removed INTEGER NOT NULL DEFAULT 0, UNIQUE (scope, owner, name));
CREATE TABLE skill_versions (skill_id INTEGER NOT NULL REFERENCES skills(id), version INTEGER NOT NULL,
    action TEXT NOT NULL, files TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (skill_id, version));
CREATE TABLE installs (owner TEXT NOT NULL, name TEXT NOT NULL, installed_at TEXT NOT NULL,
    PRIMARY KEY (owner, name));
INSERT INTO skills VALUES (1,'user','alice','one',1,0);
INSERT INTO skill_versions VALUES (1,1,'create','{"SKILL.md": "x"}','2026-01-01T00:00:00+00:00');
"""

# name -> (open the store, its old database, what the store must read back from that)
STORES = {
    "runs": (RunStore, OLD_RUNS, lambda s: [p.label for p in s.get("alice", "r1").parts] == ["p"]),
    "decisions": (lambda path: DecisionLog(path, redact=str), OLD_DECISIONS,
                  lambda s: [r.call_id for r in s.recent("alice")] == ["c1"]),
    "pipeline_runs": (PipelineRunStore, OLD_PIPELINE_RUNS, lambda s: s.get("alice", "c", "r1").status == "done"),
    "versioned": (VersionedStore, OLD_VERSIONED, lambda s: s.get("user", "alice", "one").files == {"SKILL.md": "x"}),
}


def query(path, sql):
    db = sqlite3.connect(str(path))
    try:
        return db.execute(sql).fetchall()
    finally:
        db.close()


def version(path):
    return query(path, "PRAGMA user_version")[0][0]


def shape(path):
    """Every table's columns, and the index names."""
    tables = [n for (n,) in query(path, "SELECT name FROM sqlite_master WHERE type='table'")]
    return ({t: query(path, f"PRAGMA table_info({t})") for t in tables},
            sorted(n for (n,) in query(path, "SELECT name FROM sqlite_master WHERE type='index'")))


def script(path, sql):
    db = sqlite3.connect(str(path))
    db.executescript(sql)
    db.commit()
    db.close()


class Temp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class VersionTests(Temp):
    def test_an_old_database_keeps_its_rows_and_shape_and_gets_the_version(self):
        for name, (open_store, old, reads) in STORES.items():
            with self.subTest(name):
                path = self.root / f"{name}.sqlite"
                script(path, old)
                before = shape(path)
                store = open_store(path)
                self.assertTrue(reads(store))
                store.close()
                self.assertEqual(shape(path), before)
                self.assertEqual(version(path), 1)

    def test_a_table_from_before_call_id_is_migrated_and_gets_the_version(self):
        path = self.root / "decisions.sqlite"
        script(path, BEFORE_CALL_ID)
        log = DecisionLog(path, redact=str)
        rows = log.recent("alice")
        log.close()
        self.assertEqual(len({r.call_id for r in rows}), 2)
        self.assertEqual(shape(path)[1], ["decisions_by_user"])
        self.assertEqual(list(shape(path)[0]), ["decisions"])
        self.assertEqual(version(path), 1)

    def test_a_newer_version_still_opens_and_is_not_lowered(self):
        for name, (open_store, old, reads) in STORES.items():
            with self.subTest(name):
                path = self.root / f"{name}.sqlite"
                script(path, old + "PRAGMA user_version = 99;")
                store = open_store(path)
                self.assertTrue(reads(store))
                store.close()
                self.assertEqual(version(path), 99)

    def test_a_read_only_database_still_opens_and_reads(self):
        for name, (open_store, old, reads) in STORES.items():
            with self.subTest(name):
                path = self.root / f"{name}.sqlite"
                script(path, old)
                os.chmod(path, stat.S_IREAD)
                self.addCleanup(os.chmod, path, stat.S_IREAD | stat.S_IWRITE)
                store = open_store(path)
                self.assertTrue(reads(store))
                store.close()


class OpeningTests(Temp):
    def together(self, open_store, path):
        """Open the same database from two threads at once; the errors."""
        barrier, errors = threading.Barrier(2), []

        def one():
            barrier.wait()
            try:
                open_store(path).close()
            except Exception as error:
                errors.append(error)
        threads = [threading.Thread(target=one) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        return errors

    def test_two_connections_opening_at_once_do_not_fail(self):
        cases = [(name, open_store, old) for name, (open_store, old, _) in STORES.items()]
        cases += [("new " + name, open_store, "") for name, open_store, _ in cases]
        cases.append(("before call_id", STORES["decisions"][0], BEFORE_CALL_ID))
        for name, open_store, old in cases:
            with self.subTest(name):
                for round_ in range(10):
                    path = self.root / f"{name}-{round_}.sqlite"
                    if old:
                        script(path, old)
                    self.assertEqual(self.together(open_store, path), [])
                    self.assertEqual(version(path), 1)
                if old is BEFORE_CALL_ID:
                    self.assertEqual(query(path, "SELECT COUNT(*) FROM decisions"), [(2,)])

    def test_a_failed_set_up_closes_the_connection(self):
        opened = []
        connect = sqlite3.connect

        def watched(*args, **kwargs):
            opened.append(connect(*args, **kwargs))
            return opened[-1]
        for name, (open_store, _, _) in STORES.items():
            with self.subTest(name):
                path = self.root / f"{name}.sqlite"
                path.write_bytes(b"not a database " * 100)
                opened.clear()
                with patch("sqlite3.connect", watched), self.assertRaises(sqlite3.DatabaseError):
                    open_store(path)
                self.assertEqual(len(opened), 1)
                with self.assertRaises(sqlite3.ProgrammingError):  # closed
                    opened[0].execute("SELECT 1")

    def test_a_migration_that_fails_leaves_the_old_table_as_it_was(self):
        path = self.root / "decisions.sqlite"
        # a NULL where the new table allows none: copying the rows fails
        script(path, BEFORE_CALL_ID.replace("at REAL NOT NULL", "at REAL")
               + "INSERT INTO decisions VALUES (NULL,'bob','s','p','m','q','h','st','{}',NULL,NULL,5,1,1);")
        with self.assertRaises(sqlite3.IntegrityError):
            DecisionLog(path, redact=str)
        self.assertEqual(list(shape(path)[0]), ["decisions"])
        self.assertEqual(query(path, "SELECT COUNT(*) FROM decisions"), [(3,)])
        self.assertEqual(version(path), 0)


if __name__ == "__main__":
    unittest.main()
