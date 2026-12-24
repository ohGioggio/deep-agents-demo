"""The stores that keep a folder per chat never delete or move a folder outside their root."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deep_agents_demo.persistence.attachments import AttachmentStore
from deep_agents_demo.persistence.outputs import OutputStore

STORES = (OutputStore, AttachmentStore)


class OutsideTheRootTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp.name)

    def store(self, kind):
        """A store with its own root, and a folder of made-up files beside that root."""
        base = self.top / kind.__name__
        outside = base / "elsewhere" / "chat"
        outside.mkdir(parents=True)
        (outside / "report.md").write_text("keep me", encoding="utf-8")
        (base / "root").mkdir()
        return kind(base / "root"), outside

    def assert_untouched(self, outside):
        self.assertEqual(sorted(p.name for p in outside.iterdir()), ["report.md"])
        self.assertEqual((outside / "report.md").read_text(encoding="utf-8"), "keep me")

    def test_delete_refuses_a_folder_outside_the_root(self):
        for kind in STORES:
            with self.subTest(store=kind.__name__):
                store, outside = self.store(kind)
                with patch.object(store, "folder", return_value=outside):
                    with self.assertRaisesRegex(ValueError, "is outside the"):
                        store.delete_chat("alice", "parks")
                self.assert_untouched(outside)

    def test_rename_refuses_to_move_a_folder_from_outside_the_root(self):
        for kind in STORES:
            with self.subTest(store=kind.__name__):
                store, outside = self.store(kind)
                inside = store.root / "alice" / "trips"
                with patch.object(store, "folder", return_value=outside), \
                        patch.object(store, "_target", return_value=inside):
                    with self.assertRaisesRegex(ValueError, "is outside the"):
                        store.rename_chat("alice", "parks", "trips")
                self.assert_untouched(outside)
                self.assertFalse(inside.exists())

    def test_rename_refuses_to_move_a_folder_to_outside_the_root(self):
        for kind in STORES:
            with self.subTest(store=kind.__name__):
                store, outside = self.store(kind)
                inside = store.folder("alice", "parks")
                inside.mkdir(parents=True)
                (inside / "notes.md").write_text("mine", encoding="utf-8")
                target = outside.parent / "new"
                with patch.object(store, "_target", return_value=target):
                    with self.assertRaisesRegex(ValueError, "is outside the"):
                        store.rename_chat("alice", "parks", "trips")
                self.assertFalse(target.exists())
                self.assertEqual((inside / "notes.md").read_text(encoding="utf-8"), "mine")


if __name__ == "__main__":
    unittest.main()
