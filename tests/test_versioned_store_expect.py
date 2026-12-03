import tempfile
import threading
import unittest
from pathlib import Path

from deep_agents_demo.persistence.versioned_store import NEW, RevisionConflict, VersionedStore


class ExpectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "s.db"
        self.store = VersionedStore(self.path)
        self.addCleanup(self.store.close)

    def test_new_refuses_a_used_or_retired_name(self):
        store = self.store
        store.save("user", "u", "p", {"a": "1"}, "create", expect=NEW)
        with self.assertRaises(RevisionConflict) as caught:
            store.save("user", "u", "p", {"a": "2"}, "create", expect=NEW)
        self.assertEqual(caught.exception.current, 1)
        store.remove("user", "u", "p", expect=1)
        with self.assertRaises(RevisionConflict) as caught:
            store.save("user", "u", "p", {"a": "3"}, "create", expect=NEW)
        self.assertEqual(caught.exception.current, 2)

    def test_an_expect_that_is_not_none_new_or_an_int_is_refused(self):
        for bad in (True, False, "2", 1.0, "nEw", [1]):
            with self.subTest(expect=bad):
                with self.assertRaises(ValueError):
                    self.store.save("user", "u", "p", {"a": "1"}, "create", expect=bad)
                with self.assertRaises(ValueError):
                    self.store.remove("user", "u", "p", expect=bad)

    def test_expect_checks_the_current_version(self):
        store = self.store
        self.assertEqual(store.save("user", "u", "p", {"a": "1"}, "create", expect=NEW), 1)
        self.assertEqual(store.save("user", "u", "p", {"a": "2"}, "update", expect=1), 2)
        with self.assertRaises(RevisionConflict) as caught:
            store.save("user", "u", "p", {"a": "3"}, "update", expect=1)
        self.assertEqual(caught.exception.current, 2)
        self.assertEqual(store.get("user", "u", "p").files, {"a": "2"})

    def test_expect_on_an_unused_name_conflicts_with_none(self):
        with self.assertRaises(RevisionConflict) as caught:
            self.store.save("user", "u", "p", {"a": "1"}, "update", expect=1)
        self.assertIsNone(caught.exception.current)
        with self.assertRaises(RevisionConflict) as caught:
            self.store.remove("user", "u", "p", expect=1)
        self.assertIsNone(caught.exception.current)

    def test_remove_expect_checks_the_current_version(self):
        store = self.store
        store.save("user", "u", "p", {"a": "1"}, "create")
        store.save("user", "u", "p", {"a": "2"}, "update")
        with self.assertRaises(RevisionConflict) as caught:
            store.remove("user", "u", "p", expect=1)
        self.assertEqual(caught.exception.current, 2)
        self.assertFalse(store.get("user", "u", "p").removed)
        self.assertEqual(store.remove("user", "u", "p", expect=2), 3)

    def test_two_connections_editing_v1_give_one_v2_and_one_conflict(self):
        self.store.save("user", "u", "p", {"a": "1"}, "create", expect=NEW)
        other = VersionedStore(self.path)
        self.addCleanup(other.close)
        barrier = threading.Barrier(2)
        results = []

        def edit(store, text):
            barrier.wait()
            try:
                results.append(("ok", store.save("user", "u", "p", {"a": text}, "update", expect=1)))
            except RevisionConflict as conflict:
                results.append(("conflict", conflict.current))

        threads = [threading.Thread(target=edit, args=(s, t)) for s, t in ((self.store, "x"), (other, "y"))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertCountEqual(results, [("ok", 2), ("conflict", 2)])

    def test_without_expect_nothing_changes(self):
        store = self.store
        self.assertEqual(store.save("user", "u", "p", {"a": "1"}, "create"), 1)
        self.assertEqual(store.save("user", "u", "p", {"a": "2"}, "update"), 2)
        self.assertEqual(store.remove("user", "u", "p"), 3)
        self.assertEqual(store.save("user", "u", "p", {"a": "3"}, "restore"), 4)
        with self.assertRaises(KeyError):
            store.remove("user", "u", "missing")


if __name__ == "__main__":
    unittest.main()
