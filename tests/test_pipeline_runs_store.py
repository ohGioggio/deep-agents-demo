"""The pipeline execution store: leases, staleness, stop requests, cut node data."""
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore

HOST = socket.gethostname()


class PipelineRunStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "pipeline_runs.sqlite"
        self.store = PipelineRunStore(self.path)
        self.me = {"pid": os.getpid(), "host": HOST}
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.store.close)

    def make(self, rid="r1", user="u", chat="c", pid=None, host=HOST, pipeline="p"):
        self.store.create(user, chat, rid, pipeline, 1, "{}", {"a": 1}, os.getpid() if pid is None else pid, host)

    def age(self, rid, seconds):
        with self.store.lock:
            self.store.db.execute("UPDATE pipeline_runs SET heartbeat = ? WHERE id = ?",
                                  (time.time() - seconds, rid))

    def test_node_memo_is_fenced_survives_a_node_restart_and_goes_with_the_chat(self):
        self.make()
        self.assertIsNone(self.store.node_memo_get("r1", "n1"))
        self.assertTrue(self.store.node_memo("r1", "n1", {"target": "a/b-2.txt"}, **self.me))
        self.assertFalse(self.store.node_memo("r1", "n1", {"target": "x"}, pid=os.getpid() + 1, host=HOST))
        self.store.node_started("r1", "n1", {}, **self.me)  # the node runs again: the memo stays
        self.assertEqual(self.store.node_memo_get("r1", "n1"), {"target": "a/b-2.txt"})
        self.assertTrue(self.store.node_memo("r1", "n1", {"target": "a/b-3.txt"}, **self.me))  # replaces
        self.assertEqual(self.store.node_memo_get("r1", "n1"), {"target": "a/b-3.txt"})
        self.store.delete_chat("u", "c")
        self.assertIsNone(self.store.node_memo_get("r1", "n1"))

    def test_create_list_nodes_finish(self):
        self.make()
        row = self.store.get("u", "c", "r1")
        self.assertEqual((row.status, row.inputs, row.pipeline, row.revision), ("running", {"a": 1}, "p", 1))
        self.store.node_started("r1", "n1", {"x": 1}, **self.me)
        self.store.node_finished("r1", "n1", "completed", output={"y": [1, 2]}, **self.me)
        (node,) = self.store.nodes("r1")
        self.assertEqual((node.node, node.status, node.input, node.output, node.truncated),
                         ("n1", "completed", {"x": 1}, {"y": [1, 2]}, False))
        self.store.finish("r1", "completed", outputs={"z": 1}, **self.me)
        row = self.store.list("u", "c")[0]
        self.assertEqual((row.status, row.outputs), ("completed", {"z": 1}))
        self.assertIsNotNone(row.finished)
        self.make("r2", pipeline="q")
        self.assertEqual([r.id for r in self.store.list("u", "c")], ["r2", "r1"])
        self.assertEqual([r.id for r in self.store.list("u", "c", pipeline="p")], ["r1"])
        self.assertEqual(len(self.store.list("u", "c", limit=1)), 1)

    def test_node_data_cut_to_64_kb_with_a_note(self):
        self.make()
        self.store.node_started("r1", "n", {"t": "é" * 40000}, **self.me)
        self.store.node_finished("r1", "n", "completed", output="é" * 70000, **self.me)
        (node,) = self.store.nodes("r1")
        self.assertTrue(node.truncated)
        self.assertIsInstance(node.output, str)
        self.assertTrue(node.output.endswith("…(cut)"))
        self.assertLessEqual(len(node.output.encode("utf-8")), 65536)
        self.assertIsInstance(node.input, str)
        self.assertTrue(node.input.endswith("…(cut)"))

    def test_small_data_is_not_cut(self):
        self.make()
        self.store.node_started("r1", "n", {}, **self.me)
        self.store.node_finished("r1", "n", "failed", error="boom", **self.me)
        (node,) = self.store.nodes("r1")
        self.assertFalse(node.truncated)
        self.assertEqual((node.error, node.output), ("boom", None))

    def test_stale_running_reads_as_interrupted(self):
        self.make()
        self.age("r1", 601)
        self.assertEqual(self.store.list("u", "c")[0].status, "interrupted")
        with self.store.lock:
            raw = self.store.db.execute("SELECT status FROM pipeline_runs").fetchone()[0]
        self.assertEqual(raw, "running")
        self.age("r1", 100)
        self.assertEqual(self.store.list("u", "c")[0].status, "running")

    def test_dead_pid_on_this_host_reads_as_interrupted(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        self.make("dead", pid=child.pid)
        self.make("other", pid=child.pid, host="elsewhere")
        self.make("alive")
        status = {r.id: r.status for r in self.store.list("u", "c")}
        self.assertEqual(status, {"dead": "interrupted", "other": "running", "alive": "running"})

    def test_two_resumes_one_winner(self):
        self.make(pid=0, host="h")
        self.store.finish("r1", "stopped", pid=0, host="h")
        other = PipelineRunStore(self.path)
        self.addCleanup(other.close)
        barrier = threading.Barrier(2)
        results = []

        def go(store, pid):
            barrier.wait()
            results.append(store.take_lease("u", "c", "r1", pid, "h"))

        threads = [threading.Thread(target=go, args=(s, i + 10)) for i, s in enumerate((self.store, other))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(results), [False, True])
        row = self.store.get("u", "c", "r1")
        self.assertEqual((row.status, row.stop_requested, row.host), ("running", False, "h"))

    def test_lease_on_stale_running_and_interrupted_not_on_final(self):
        self.make()
        self.assertFalse(self.store.take_lease("u", "c", "r1", 5, "h"))  # fresh running
        self.age("r1", 700)
        self.assertTrue(self.store.take_lease("u", "c", "r1", 5, "h"))
        for status in ("completed", "failed", "needs_input", "cancelled"):
            with self.store.lock:
                self.store.db.execute("UPDATE pipeline_runs SET status = ?", (status,))
            self.assertFalse(self.store.take_lease("u", "c", "r1", 5, "h"), status)
        with self.store.lock:
            self.store.db.execute("UPDATE pipeline_runs SET status = 'interrupted'")
        self.assertTrue(self.store.take_lease("u", "c", "r1", 6, "h"))
        self.assertFalse(self.store.take_lease("x", "c", "r1", 6, "h"))

    def test_stop_running_then_cancel_stopped(self):
        self.make()
        self.assertEqual(self.store.request_stop("u", "c", "r1"), "stopping")
        self.assertTrue(self.store.stop_requested("r1"))
        self.store.finish("r1", "stopped", **self.me)
        self.assertEqual(self.store.request_stop("u", "c", "r1"), "cancelled")
        self.assertEqual(self.store.get("u", "c", "r1").status, "cancelled")
        self.assertFalse(self.store.take_lease("u", "c", "r1", 1, "h"))   # cancelled is final
        self.assertEqual(self.store.request_stop("u", "c", "r1"), "finished")
        self.assertEqual(self.store.request_stop("u", "c", "nope"), "unknown")
        self.assertEqual(self.store.request_stop("other", "c", "r1"), "unknown")

    def test_a_run_that_lost_its_lease_cannot_write(self):
        self.make()
        self.store.node_started("r1", "n", {}, **self.me)
        self.store.finish("r1", "stopped", **self.me)
        self.assertTrue(self.store.take_lease("u", "c", "r1", 99, "h"))
        self.assertFalse(self.store.finish("r1", "completed", outputs={"x": 1}, **self.me))
        self.assertFalse(self.store.node_finished("r1", "n", "completed", output=1, **self.me))
        self.assertFalse(self.store.node_started("r1", "m", {}, **self.me))
        self.assertFalse(self.store.heartbeat("r1", **self.me))
        row = self.store.get("u", "c", "r1")
        self.assertEqual((row.status, row.outputs), ("running", None))
        (node,) = self.store.nodes("r1")
        self.assertEqual((node.node, node.status, node.output), ("n", "running", None))
        self.assertTrue(self.store.node_finished("r1", "n", "completed", output=1, pid=99, host="h"))
        self.assertTrue(self.store.finish("r1", "completed", pid=99, host="h"))

    def test_finish_on_a_cancelled_run_is_refused(self):
        self.make()
        self.store.finish("r1", "stopped", **self.me)
        self.store.request_stop("u", "c", "r1")
        self.assertFalse(self.store.finish("r1", "completed", **self.me))
        self.assertEqual(self.store.get("u", "c", "r1").status, "cancelled")

    def test_heartbeat_refreshes(self):
        self.make()
        self.age("r1", 700)
        self.store.heartbeat("r1", **self.me)
        self.assertEqual(self.store.get("u", "c", "r1").status, "running")

    def test_rename_and_delete_follow_the_chat(self):
        self.make()
        self.store.node_started("r1", "n", {}, **self.me)
        self.store.rename_chat("u", "c", "d")
        self.assertIsNone(self.store.get("u", "c", "r1"))
        self.assertIsNotNone(self.store.get("u", "d", "r1"))
        self.store.delete_chat("u", "d")
        self.assertIsNone(self.store.get("u", "d", "r1"))
        self.assertEqual(self.store.nodes("r1"), [])

    def test_other_user_or_chat_sees_nothing(self):
        self.make()
        for user, chat in (("v", "c"), ("u", "z")):
            self.assertIsNone(self.store.get(user, chat, "r1"))
            self.assertEqual(self.store.list(user, chat), [])
        self.assertEqual(PipelineRunStore.thread_markers, (":pipeline:",))


if __name__ == "__main__":
    unittest.main()
