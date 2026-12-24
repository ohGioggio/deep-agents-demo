"""A failed rename or commit changes nothing; no new chat takes a Windows device name."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite import SqliteSaver

from deep_agents_demo.persistence.attachments import AttachmentStore
from deep_agents_demo.persistence.chats import Chats, thread_id, valid_name, valid_new_name
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore
from deep_agents_demo.persistence.versioned_store import VersionedStore

FILES = {"SKILL.md": "x"}


class Temp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class Rename(Temp):
    def setUp(self):
        super().setUp()
        saver = SqliteSaver.from_conn_string(str(self.root / "checkpoints.sqlite"))
        self.saver = saver.__enter__()
        self.addCleanup(saver.__exit__, None, None, None)
        self.outputs = OutputStore(self.root / "outputs")
        self.chats = Chats(self.saver, None, "alice", outputs=self.outputs,
                           attachments=AttachmentStore(self.root / "attachments"))

    def put(self, chat, suffix=""):
        config = {"configurable": {"thread_id": thread_id("alice", chat) + suffix, "checkpoint_ns": ""}}
        self.saver.put(config, empty_checkpoint(), {"source": "input", "step": -1, "parents": {}}, {})

    def threads(self):
        with self.saver.cursor() as cur:
            return sorted(r[0] for r in cur.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall())

    def test_a_rename_that_fails_part_way_moves_nothing(self):
        self.put("c1")
        self.put("c1", ":plan:p1")
        before = self.threads()
        with self.saver.cursor() as cur:
            cur.execute("CREATE TRIGGER boom BEFORE UPDATE ON checkpoints WHEN old.thread_id LIKE '%:plan:%' "
                        "BEGIN SELECT RAISE(ABORT, 'disk I/O error'); END")
        with self.assertRaisesRegex(ValueError, "nothing was changed"):
            self.chats.rename("c1", "c2")
        self.assertEqual(self.threads(), before)
        with self.saver.cursor() as cur:
            cur.execute("DROP TRIGGER boom")
        self.chats.rename("c1", "c2")  # and it works afterwards
        self.assertEqual(self.chats.names(), ["c2"])

    def test_new_names(self):
        for name in ("nul", "NUL", "nul.txt", "con", "com1", "lpt9.a"):
            with self.subTest(name=name):
                self.assertFalse(valid_new_name(name))
                self.assertTrue(valid_name(name))  # an existing one can still be opened
        for name in ("null", "console", "c1", "com10", "chat-20260101-000000", "a.b_c-d"):
            with self.subTest(name=name):
                self.assertTrue(valid_new_name(name))
        self.assertFalse(valid_new_name("a b"))

    def test_rename_refuses_a_device_name(self):
        self.put("c1")
        with self.assertRaisesRegex(ValueError, "Invalid chat name 'nul'"):
            self.chats.rename("c1", "nul")
        self.assertEqual(self.chats.names(), ["c1"])

    def test_an_existing_device_named_chat_can_be_renamed_and_deleted(self):
        self.put("nul")
        self.assertTrue(self.chats.exists("nul"))
        self.chats.rename("nul", "c2")
        self.assertEqual(self.chats.names(), ["c2"])
        self.put("aux")
        self.chats.delete("aux")
        self.chats.delete("c2")
        self.put("nul")
        self.chats.delete("nul")
        self.assertEqual(self.threads(), [])


class Commit(Temp):
    """A reader holding a shared lock makes COMMIT fail with "database is locked"."""

    def reader(self, path, table):
        other = sqlite3.connect(path, isolation_level=None)
        self.addCleanup(other.close)
        other.execute("BEGIN")
        other.execute(f"SELECT * FROM {table}").fetchall()
        return other

    def test_versioned_store(self):
        path = self.root / "skills.sqlite"
        store = VersionedStore(path)
        self.addCleanup(store.close)
        store.save("user", "u", "one", FILES, "create")
        store.db.execute("PRAGMA busy_timeout=100")
        other = self.reader(path, "skills")
        with self.assertRaises(sqlite3.OperationalError):
            store.save("user", "u", "two", FILES, "create")
        self.assertFalse(store.db.in_transaction)
        other.execute("COMMIT")
        store.save("user", "u", "three", FILES, "create")
        self.assertIsNone(store.get("user", "u", "two"))
        self.assertIsNotNone(store.get("user", "u", "three"))

    def test_pipeline_runs(self):
        path = self.root / "runs.sqlite"
        store = PipelineRunStore(path)
        self.addCleanup(store.close)
        store.create("u", "c", "r1", "p", 1, "{}", {}, 1, "h")
        store.db.execute("PRAGMA busy_timeout=100")
        other = self.reader(path, "pipeline_runs")
        with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
            store.request_stop("u", "c", "r1")
        self.assertFalse(store.db.in_transaction)
        other.execute("COMMIT")
        self.assertIn(store.request_stop("u", "c", "r1"), ("stopping", "cancelled"))


if __name__ == "__main__":
    unittest.main()
