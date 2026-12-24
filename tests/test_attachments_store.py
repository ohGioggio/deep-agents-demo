"""The attachment store: records of the files attached to a chat, per user and chat."""
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from deep_agents_demo.persistence import attachments as module
from deep_agents_demo.persistence import chat_folders
from deep_agents_demo.persistence.attachments import NEXT, AttachmentStore
from deep_agents_demo.persistence.chat_folders import INDEX


class AttachmentStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "attachments"
        self.store = AttachmentStore(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ids_count_per_chat_and_restart_in_another_chat(self):
        self.store.add("alice", "parks", {"name": "plan.pdf"})
        self.store.add("alice", "parks", {"name": "map.png"})
        self.store.add("alice", "roads", {"name": "notes.md"})
        self.assertEqual([r["id"] for r in self.store.list("alice", "parks")], ["a1", "a2"])
        self.assertEqual([r["id"] for r in self.store.list("alice", "roads")], ["a1"])

    def test_add_keeps_the_record_and_stamps_id_and_time(self):
        record = self.store.add("alice", "parks", {"name": "plan.pdf", "bytes": 12})
        self.assertEqual(record["id"], "a1")
        self.assertEqual((record["name"], record["bytes"]), ("plan.pdf", 12))
        self.assertIsInstance(datetime.fromisoformat(record["attached_at"]), datetime)
        self.assertEqual(self.store.get("alice", "parks", "a1"), record)

    def test_list_and_get_return_only_that_users_and_chat(self):
        self.store.add("alice", "parks", {"name": "alice.pdf"})
        self.store.add("bob", "parks", {"name": "bob.pdf"})
        self.store.add("alice", "roads", {"name": "roads.pdf"})
        self.assertEqual([r["name"] for r in self.store.list("alice", "parks")], ["alice.pdf"])
        self.assertEqual([r["name"] for r in self.store.list("bob", "parks")], ["bob.pdf"])
        self.assertEqual(self.store.get("bob", "parks", "a1")["name"], "bob.pdf")
        self.assertIsNone(self.store.get("alice", "parks", "a9"))
        self.assertEqual(self.store.list("carol", "parks"), [])
        self.assertIsNone(self.store.get("carol", "parks", "a1"))

    def test_records_survive_a_new_store_instance(self):
        self.store.add("alice", "parks", {"name": "plan.pdf"})
        again = AttachmentStore(self.root)
        self.assertEqual([r["name"] for r in again.list("alice", "parks")], ["plan.pdf"])
        self.assertEqual(again.add("alice", "parks", {"name": "map.png"})["id"], "a2")

    def test_look_alike_users_and_chats_do_not_share_records(self):
        self.store.add("alice", "parks", {"name": "lower.pdf"})
        self.store.add("Alice", "parks", {"name": "upper.pdf"})
        self.store.add("alice", "My Chat", {"name": "spaced.pdf"})
        self.store.add("alice", "My_Chat", {"name": "underscored.pdf"})
        self.assertEqual([r["name"] for r in self.store.list("alice", "parks")], ["lower.pdf"])
        self.assertEqual([r["name"] for r in self.store.list("Alice", "parks")], ["upper.pdf"])
        self.assertEqual([r["name"] for r in self.store.list("alice", "My Chat")], ["spaced.pdf"])
        self.assertEqual([r["name"] for r in self.store.list("alice", "My_Chat")], ["underscored.pdf"])

    def test_rename_chat_moves_the_records(self):
        self.store.add("alice", "parks", {"name": "plan.pdf"})
        self.store.add("bob", "parks", {"name": "bob.pdf"})
        self.store.rename_chat("alice", "parks", "gardens")
        self.assertEqual([r["name"] for r in self.store.list("alice", "gardens")], ["plan.pdf"])
        self.assertEqual(self.store.list("alice", "parks"), [])
        self.assertEqual([r["name"] for r in self.store.list("bob", "parks")], ["bob.pdf"])

    def test_rename_refuses_a_chat_that_already_has_records(self):
        self.store.add("alice", "parks", {"name": "plan.pdf"})
        self.store.add("alice", "gardens", {"name": "old.pdf"})
        with self.assertRaisesRegex(ValueError, "gardens"):
            self.store.rename_chat("alice", "parks", "gardens")
        self.assertEqual([r["name"] for r in self.store.list("alice", "parks")], ["plan.pdf"])
        self.assertEqual([r["name"] for r in self.store.list("alice", "gardens")], ["old.pdf"])

    def test_rename_of_a_chat_without_records_does_nothing(self):
        self.store.rename_chat("alice", "never", "nowhere")
        self.assertEqual(self.store.list("alice", "nowhere"), [])

    def test_a_rename_whose_owner_write_fails_leaves_the_records_where_they_were(self):
        self.store.add("alice", "parks", {"name": "plan.pdf"})
        with patch("deep_agents_demo.persistence.chat_folders._write", side_effect=OSError("in use")):
            with self.assertRaises(OSError):
                self.store.rename_chat("alice", "parks", "gardens")
        self.assertEqual([r["name"] for r in self.store.list("alice", "parks")], ["plan.pdf"])
        self.assertEqual(self.store.list("alice", "gardens"), [])

    def test_delete_chat_removes_its_records_only(self):
        self.store.add("alice", "parks", {"name": "plan.pdf"})
        self.store.add("alice", "roads", {"name": "roads.pdf"})
        self.store.delete_chat("alice", "parks")
        self.assertEqual(self.store.list("alice", "parks"), [])
        self.assertFalse(self.store.folder("alice", "parks").exists())
        self.assertEqual([r["name"] for r in self.store.list("alice", "roads")], ["roads.pdf"])
        self.store.delete_chat("alice", "never")  # nothing to delete

    def test_a_delete_of_a_look_alike_keeps_the_other_chat(self):
        self.store.add("alice", "My Chat", {"name": "spaced.pdf"})
        self.store.add("alice", "My_Chat", {"name": "underscored.pdf"})
        self.store.delete_chat("alice", "My Chat")
        self.assertEqual(self.store.list("alice", "My Chat"), [])
        self.assertEqual([r["name"] for r in self.store.list("alice", "My_Chat")], ["underscored.pdf"])

    def test_an_unreadable_index_is_kept_aside_and_not_lost(self):
        self.store.add("alice", "parks", {"name": "plan.pdf"})
        index = self.store.folder("alice", "parks") / ".index.json"
        index.write_text("{not json", encoding="utf-8")
        self.assertEqual(self.store.list("alice", "parks"), [])
        kept = list(index.parent.glob(".index.json.broken-*"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].read_text(encoding="utf-8"), "{not json")

    def test_the_index_is_a_json_list_of_records(self):
        self.store.add("alice", "parks", {"name": "plan.pdf"})
        index = json.loads((self.store.folder("alice", "parks") / ".index.json").read_text(encoding="utf-8"))
        self.assertEqual([r["id"] for r in index], ["a1"])

    def test_ids_are_not_reused_after_a_broken_index(self):
        self.store.add("alice", "parks", {"name": "a.pdf"})
        self.store.add("alice", "parks", {"name": "b.pdf"})
        (self.store.folder("alice", "parks") / INDEX).write_text("{not json", encoding="utf-8")
        self.assertEqual(self.store.add("alice", "parks", {"name": "c.pdf"})["id"], "a3")

    def test_a_counter_that_is_not_utf8_does_not_stop_add(self):
        self.store.add("alice", "parks", {"name": "a.pdf"})
        (self.store.folder("alice", "parks") / NEXT).write_bytes(bytes([0xFF, 0xFE, 0x39]))
        self.assertEqual(self.store.add("alice", "parks", {"name": "b.pdf"})["id"], "a2")

    def test_a_counter_that_cannot_be_read_does_not_stop_add(self):
        self.store.add("alice", "parks", {"name": "a.pdf"})
        real = Path.read_text

        def read_text(path, *args, **kwargs):
            if path.name == NEXT:
                raise PermissionError("in use")
            return real(path, *args, **kwargs)
        with patch.object(Path, "read_text", read_text):
            self.assertEqual(self.store.add("alice", "parks", {"name": "b.pdf"})["id"], "a2")

    def test_delete_chat_removes_the_counter_just_before_the_owner(self):
        self.store.add("alice", "parks", {"name": "a.pdf"})
        (self.store.folder("alice", "parks") / "extra.json").write_text("{}", encoding="utf-8")
        removed, real = [], Path.unlink

        def unlink(path, *args, **kwargs):
            removed.append(path.name)
            return real(path, *args, **kwargs)
        with patch.object(Path, "unlink", unlink):
            self.store.delete_chat("alice", "parks")
        self.assertEqual(removed[-2:], [NEXT, ".owner"])
        self.assertNotIn(NEXT, removed[:-2])

    def test_ids_survive_a_broken_index_even_when_the_counter_file_is_lost(self):
        self.store.add("alice", "parks", {"name": "a.pdf"})
        self.store.add("alice", "parks", {"name": "b.pdf"})
        folder = self.store.folder("alice", "parks")
        (folder / INDEX).write_text('[{"id": "a2", "name": "b.pdf"', encoding="utf-8")  # cut short
        (folder / NEXT).unlink()
        self.assertEqual(self.store.add("alice", "parks", {"name": "c.pdf"})["id"], "a3")

    def test_an_id_that_is_not_a_plain_ascii_number_makes_the_index_broken(self):
        self.store.add("alice", "parks", {"name": "a.pdf"})
        folder = self.store.folder("alice", "parks")
        (folder / INDEX).write_text(json.dumps([{"id": "a²", "name": "x", "attached_at": "t"}],
                                               ensure_ascii=False), encoding="utf-8")
        self.assertEqual(self.store.list("alice", "parks"), [])
        self.assertEqual(len(list(folder.glob(".index.json.broken-*"))), 1)

    def test_owners_and_counter_are_written_before_the_index(self):
        real, written = module._write, []

        def record(target, data):
            written.append(Path(target).name)
            real(target, data)

        with patch.object(module, "_write", side_effect=record), \
                patch.object(chat_folders, "_write", side_effect=record):
            self.store.add("alice", "parks", {"name": "plan.pdf"})
        last_owner = max(i for i, name in enumerate(written) if name == chat_folders.OWNER)
        self.assertLess(last_owner, written.index(NEXT))
        self.assertLess(written.index(NEXT), written.index(INDEX))

    def test_owner_files_name_the_user_and_chat(self):
        self.store.add("alice", "My Chat", {"name": "plan.pdf"})
        folder = self.store.folder("alice", "My Chat")
        self.assertEqual((folder / chat_folders.OWNER).read_text(encoding="utf-8"), "My Chat")
        self.assertEqual((folder.parent / chat_folders.OWNER).read_text(encoding="utf-8"), "alice")


if __name__ == "__main__":
    unittest.main()
