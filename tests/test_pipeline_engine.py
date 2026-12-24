"""The pipeline compiler and runner: the triage fixture through a real run store, folder and output store."""
import dataclasses
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

from deepagents.backends import FilesystemBackend
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from deep_agents_demo.features.files.feature import deliver_file
from deep_agents_demo.features.pipelines.compile import merge_disjoint
from deep_agents_demo.features.pipelines.folder import ChatFolder
from deep_agents_demo.features.pipelines.ops import CATALOG, NodeFailed, OpContext
from deep_agents_demo.features.pipelines import runner as runner_module
from deep_agents_demo.features.pipelines.runner import PipelineRunner
from deep_agents_demo.models.events import FileEvent, StepFinished, StepStarted
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore

TRIAGE = json.loads((Path(__file__).parent / "fixtures" / "pipelines" / "triage.json").read_text("utf-8"))
CAPS = frozenset({"model", "file_output"})


class Sink:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def emit(self, event):
        with self.lock:
            self.events.append(event)


class StubModel:
    """Scripted structured replies by schema; thread-safe. ``barrier`` holds the three analyses together."""

    def __init__(self, urgency="normal", confidence=0.9, barrier=None, classify_reply=None):
        self.urgency, self.confidence, self.barrier = urgency, confidence, barrier
        self.classify_reply = classify_reply
        self.lock = threading.Lock()
        self.calls = []

    def with_structured_output(self, schema):
        fields = set(schema.model_fields)

        def respond(messages):
            with self.lock:
                self.calls.append(fields)
            if self.barrier is not None and "subject" not in fields:
                self.barrier.wait()
            if "category" in fields:
                if self.classify_reply is not None:
                    return self.classify_reply
                return {"category": "billing", "urgency": self.urgency, "confidence": self.confidence,
                        "reason": "r"}
            if "keywords" in fields:
                return {"keywords": ["a", "b"]}
            if "subject" in fields:
                return {"subject": "s", "body": "b"}
            return {"text": "short summary"}
        return RunnableLambda(respond)


def start(definition, inputs):
    return {"action": "start", "pipeline": "triage", "revision": 1, "definition": definition, "inputs": inputs}


class EngineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        files = self.root / "files"
        (files / "inbox").mkdir(parents=True)
        (files / "inbox" / "m.txt").write_text("my invoice is wrong")
        self.folder = ChatFolder(FilesystemBackend(root_dir=files, virtual_mode=True), "", "local", files)
        self.files = files
        self.outputs = OutputStore(self.root / "out")
        self.store = PipelineRunStore(self.root / "runs.db")
        self.addCleanup(self.store.close)
        self.saver = InMemorySaver()
        self.sink = Sink()

    def runner(self, model, catalog=None, capabilities=CAPS):
        def context(run_id, node_id):
            return OpContext(run_id=run_id, node_id=node_id, model=model, folder=self.folder,
                             deliver=partial(deliver_file, self.outputs, "u", "c"), attachments=None, chat="c")
        return PipelineRunner(store=self.store, catalog=catalog or CATALOG, checkpointer=self.saver,
                              context=context, chat_thread="u:c", user="u", chat="c", sink=self.sink,
                              capabilities=capabilities, pid=4242, host="h")

    def statuses(self, run_id):
        return {n.node: n.status for n in self.store.nodes(run_id)}

    def test_triage_takes_each_route(self):
        cases = {
            "review": (dict(confidence=0.2), {"review": "ok", "urgent_answer": "skipped",
                                              "normal_answer": "skipped"}, "review/m.txt"),
            "urgent": (dict(urgency="high"), {"urgent_answer": "ok", "urgent_move": "ok",
                                              "normal_answer": "skipped", "review": "skipped"},
                       "billing/urgent/m.txt"),
            "normal": (dict(urgency="normal"), {"normal_answer": "ok", "normal_move": "ok",
                                                "urgent_answer": "skipped"}, "billing/m.txt"),
        }
        for name, (model_args, expected, moved) in cases.items():
            with self.subTest(route=name):
                (self.files / "inbox").mkdir(exist_ok=True)
                (self.files / "inbox" / "m.txt").write_text("my invoice is wrong")
                self.sink.events.clear()
                result = self.runner(StubModel(**model_args)).run(start(TRIAGE, {"file": "inbox/m.txt"}))
                self.assertEqual(result.status, "completed", result.error)
                statuses = self.statuses(result.run_id)
                for node, status in expected.items():
                    self.assertEqual(statuses[node], status, node)
                self.assertEqual(len(statuses), len(TRIAGE["nodes"]))
                self.assertTrue((self.files / moved).exists())
                self.assertEqual(result.outputs["summary"], "short summary")
                self.assertIn("report", result.outputs)
                self.assertEqual(self.store.get("u", "c", result.run_id).status, "completed")
                self.assertEqual(len(result.delivered), 1)
                files = [e for e in self.sink.events if isinstance(e, FileEvent)]
                self.assertEqual(len(files), 1)
                self.assertEqual(files[0].name, "triage-m.md")
        self.assertEqual(len(self.outputs.list("u", "c")), 1)  # one name, three versions

    def test_events_cover_every_node(self):
        result = self.runner(StubModel(urgency="high")).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        started = [e for e in self.sink.events if isinstance(e, StepStarted)]
        finished = [e for e in self.sink.events if isinstance(e, StepFinished)]
        self.assertTrue(all(e.kind == "pipeline" and e.total == len(TRIAGE["nodes"]) for e in started))
        self.assertIn("read (file.read_text@1)", [e.agent for e in started])
        self.assertEqual(len(finished), len(TRIAGE["nodes"]))
        self.assertEqual({e.status for e in finished}, {"ok", "skipped"})
        self.assertEqual(result.status, "completed")

    def test_the_three_analyses_run_in_parallel(self):
        model = StubModel(barrier=threading.Barrier(3, timeout=5))
        result = self.runner(model).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.status, "completed", result.error)

    def test_barrier_waits_for_all_three(self):
        result = self.runner(StubModel()).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        rows = {n.node: n for n in self.store.nodes(result.run_id)}
        last = max(rows[n].finished for n in ("summary", "keywords", "classify"))
        self.assertGreaterEqual(rows["route"].started, last)

    def test_failed_node_fails_the_run_and_skips_the_rest(self):
        model = StubModel(classify_reply={})
        result = self.runner(model).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error["node"], "classify")
        self.assertEqual(result.error["code"], "invalid_output")
        self.assertEqual(result.error["delivered"], [])
        statuses = self.statuses(result.run_id)
        self.assertEqual(statuses["classify"], "failed")
        self.assertEqual(statuses["deliver"], "skipped")
        self.assertEqual(statuses["route"], "skipped")
        self.assertEqual(self.store.get("u", "c", result.run_id).status, "failed")

    def test_lt_on_null_fails_the_run(self):
        def classify(ctx, args):
            return {"category": "billing", "urgency": "high", "confidence": None, "reason": "r"}
        catalog = dict(CATALOG)
        catalog["llm.classify@1"] = dataclasses.replace(CATALOG["llm.classify@1"], run=classify)
        result = self.runner(StubModel(), catalog).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error["node"], "route")
        self.assertEqual(result.error["code"], "condition_error")
        self.assertEqual(self.statuses(result.run_id)["deliver"], "skipped")

    def test_other_exceptions_become_internal_error_cut_to_300(self):
        def boom(ctx, args):
            raise RuntimeError("x" * 500)
        catalog = dict(CATALOG)
        catalog["llm.summarize@1"] = dataclasses.replace(CATALOG["llm.summarize@1"], run=boom)
        result = self.runner(StubModel(), catalog).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.error["code"], "internal_error")
        self.assertEqual(len(result.error["message"]), 300)

    def test_capability_unavailable_before_anything_runs(self):
        result = self.runner(StubModel(), capabilities=frozenset({"model"})).run(
            start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error["code"], "invalid_definition")
        self.assertEqual(self.store.nodes(result.run_id), [])
        self.assertEqual(self.store.get("u", "c", result.run_id).status, "failed")

    def test_bad_inputs_fail_before_anything_runs(self):
        result = self.runner(StubModel()).run(start(TRIAGE, {}))
        self.assertEqual((result.status, result.error["code"]), ("failed", "invalid_inputs"))
        self.assertEqual(self.store.nodes(result.run_id), [])

    def test_thread_is_under_the_chat(self):
        result = self.runner(StubModel()).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertRegex(result.run_id, r"^[0-9a-f]{8}$")
        threads = {t.config["configurable"]["thread_id"] for t in self.saver.list(None)}
        self.assertEqual(threads, {f"u:c:pipeline:{result.run_id}"})

    def test_a_pause_lets_the_running_node_finish_and_starts_no_other(self):
        runner = self.runner(StubModel())
        original = self.sink.emit

        def pause_at_read(event):
            original(event)
            if isinstance(event, StepStarted) and event.agent.startswith("read "):
                runner.request_pause()
        self.sink.emit = pause_at_read
        result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.status, "stopped")
        self.assertEqual(self.statuses(result.run_id), {"read": "ok"})
        self.assertEqual(self.store.get("u", "c", result.run_id).status, "stopped")

    def test_a_reused_runner_after_a_pause_runs_normally(self):
        runner = self.runner(StubModel())
        runner.request_pause()
        result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.status, "completed", result.error)

    def test_a_failure_beats_a_stop(self):
        paused = threading.Event()

        def classify(ctx, args):
            self.assertTrue(paused.wait(5))  # fail only once the pause is set
            raise NodeFailed("boom", "classify failed")
        catalog = dict(CATALOG)
        catalog["llm.classify@1"] = dataclasses.replace(CATALOG["llm.classify@1"], run=classify)
        runner = self.runner(StubModel(), catalog)
        original = self.sink.emit

        def pause_at_classify(event):
            original(event)
            if isinstance(event, StepStarted) and event.agent.startswith("classify "):
                runner.request_pause()
                paused.set()
        self.sink.emit = pause_at_classify
        result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(self.statuses(result.run_id)["classify"], "failed")
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error["node"], "classify")

    def test_the_delivered_path_is_the_saved_file(self):
        result = self.runner(StubModel()).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        [event] = [e for e in self.sink.events if isinstance(e, FileEvent)]
        [saved] = self.outputs.list("u", "c")
        self.assertEqual(event.path, str(saved.path))
        self.assertEqual(result.delivered[0]["path"], str(saved.path))

    def _slow_summary(self, seen=None):
        def slow(ctx, args):
            before = len(seen) if seen is not None else 0
            time.sleep(0.6)
            if seen is not None:
                seen.append(len(seen) - before)  # heartbeats that landed while this node slept
            return {"text": "t"}
        catalog = dict(CATALOG)
        catalog["llm.summarize@1"] = dataclasses.replace(CATALOG["llm.summarize@1"], run=slow)
        return catalog

    def test_the_heartbeat_ticks_during_a_slow_node(self):
        during, beats = [], []
        real = self.store.heartbeat

        def counted(run_id, *, pid, host):
            beats.append(1)
            return real(run_id, pid=pid, host=host)
        self.store.heartbeat = counted

        def slow(ctx, args):
            before = len(beats)
            time.sleep(0.6)
            during.append(len(beats) - before)
            return {"text": "t"}
        catalog = dict(CATALOG)
        catalog["llm.summarize@1"] = dataclasses.replace(CATALOG["llm.summarize@1"], run=slow)
        runner = self.runner(StubModel(), catalog)
        runner.heartbeat_interval = 0.05
        result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.status, "completed", result.error)
        self.assertGreaterEqual(during[0], 2)

    def test_a_lost_lease_during_a_slow_node_stops_the_run(self):
        runner = self.runner(StubModel(), self._slow_summary())
        runner.heartbeat_interval = 0.05
        real = self.store.node_started

        def take_over_later(run_id, node, input, *, pid, host):
            if node == "summary":
                self.store.db.execute("UPDATE pipeline_runs SET pid = 1 WHERE id = ?", (run_id,))
            return real(run_id, node, input, pid=pid, host=host)
        self.store.node_started = take_over_later
        result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual((result.status, result.error["code"]), ("stopped", "lost_lease"))
        self.assertNotIn("deliver", self.statuses(result.run_id))

    def test_a_failed_memo_write_stops_the_node_before_it_moves(self):
        moved = []

        def move(ctx, args):
            ctx.remember({"target": "x"})
            moved.append(True)
            return {"text": "t"}
        catalog = dict(CATALOG)
        catalog["llm.summarize@1"] = dataclasses.replace(CATALOG["llm.summarize@1"], run=move)
        runner = self.runner(StubModel(), catalog)
        self.store.node_memo = lambda *args, **kwargs: False
        result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual((result.status, result.error["code"]), ("stopped", "lost_lease"))
        self.assertEqual(moved, [])

    def test_losing_the_lease_stops_the_run(self):
        runner = self.runner(StubModel())
        real = self.store.node_started

        def taken(run_id, node, input, *, pid, host):
            self.store.db.execute("UPDATE pipeline_runs SET pid = 1 WHERE id = ?", (run_id,))
            return real(run_id, node, input, pid=pid, host=host)
        self.store.node_started = taken
        result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual((result.status, result.error["code"]), ("stopped", "lost_lease"))

    # --- stop, resume and crash recovery ---
    def _stopped_run(self, model, how="flag"):
        """Run triage; the summary node stops it (a flag from another connection, or a pause)."""
        other = PipelineRunStore(self.root / "runs.db")
        self.addCleanup(other.close)
        real = CATALOG["llm.summarize@1"].run
        box = {}
        started, all_started = set(), threading.Event()
        emit = self.sink.emit

        def watch(event):
            emit(event)
            if isinstance(event, StepStarted):
                started.add(event.agent.split(" ")[0])
                if {"summary", "keywords", "classify"} <= started:
                    all_started.set()
        self.sink.emit = watch

        def summary(ctx, args):
            self.assertTrue(all_started.wait(5))  # stop only once the three analyses are all running
            if how == "flag":
                other.request_stop("u", "c", ctx.run_id)
            else:
                box["runner"].request_pause()
            return real(ctx, args)
        catalog = dict(CATALOG)
        catalog["llm.summarize@1"] = dataclasses.replace(CATALOG["llm.summarize@1"], run=summary)
        box["runner"] = self.runner(model, catalog)
        return box["runner"].run(start(TRIAGE, {"file": "inbox/m.txt"}))

    def _summary_calls(self, model):
        return sum(1 for fields in model.calls if fields == {"text"})

    def test_stop_flag_from_another_connection_stops_before_next_node(self):
        result = self._stopped_run(StubModel())
        self.assertEqual(result.status, "stopped")
        statuses = self.statuses(result.run_id)
        self.assertNotIn("route", statuses)
        self.assertEqual({statuses[n] for n in ("read", "summary", "keywords", "classify")}, {"ok"})
        self.assertEqual(self.store.get("u", "c", result.run_id).status, "stopped")

    def test_resume_continues_without_rerunning_finished_nodes(self):
        model = StubModel()
        stopped = self._stopped_run(model)
        self.assertEqual(self._summary_calls(model), 1)
        self.sink.events.clear()
        result = self.runner(model).run({"action": "resume", "run_id": stopped.run_id})
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(self._summary_calls(model), 1)
        self.assertEqual(result.outputs["summary"], "short summary")
        self.assertEqual(self.store.get("u", "c", stopped.run_id).status, "completed")
        finished = [e for e in self.sink.events if isinstance(e, StepFinished)]
        done_now = {e.run_id.split(":", 1)[1] for e in finished}
        self.assertNotIn("read", done_now)  # what finished before the stop was announced then, not again
        self.assertEqual(len(result.delivered), 1)

    def test_resume_after_delivery_keeps_one_version(self):
        first = self.runner(StubModel())
        real = self.store.finish

        def crash(*args, **kwargs):
            raise RuntimeError("process died")
        self.store.finish = crash
        with self.assertRaises(RuntimeError):
            first.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.store.finish = real
        [run] = self.store.list("u", "c")
        self.assertEqual(self.statuses(run.id)["deliver"], "ok")
        self.store.db.execute("UPDATE pipeline_runs SET heartbeat = 0 WHERE id = ?", (run.id,))
        self.assertEqual(self.store.get("u", "c", run.id).status, "interrupted")
        second = PipelineRunner(store=self.store, catalog=CATALOG, checkpointer=self.saver,
                                context=first.context, chat_thread="u:c", user="u", chat="c", sink=self.sink,
                                capabilities=CAPS, pid=5151, host="h2")
        result = second.run({"action": "resume", "run_id": run.id})
        self.assertEqual(result.status, "completed", result.error)
        [saved] = self.outputs.list("u", "c")
        self.assertEqual(saved.version, 1)
        row = self.store.get("u", "c", run.id)
        self.assertEqual((row.status, row.pid, row.host), ("completed", 5151, "h2"))

    def test_resume_uses_the_pinned_definition(self):
        model = StubModel()
        stopped = self._stopped_run(model)
        row = self.store.get("u", "c", stopped.run_id)
        # the runner has no pipeline store; whatever the request carries, the row's definition runs
        result = self.runner(model).run({"action": "resume", "run_id": stopped.run_id,
                                         "definition": {"nodes": {}}, "revision": 9})
        self.assertEqual(result.status, "completed", result.error)
        after = self.store.get("u", "c", stopped.run_id)
        self.assertEqual((after.revision, after.definition), (1, row.definition))

    def test_resume_refusals(self):
        def refused(run_id):
            return self.runner(StubModel()).run({"action": "resume", "run_id": run_id})
        self.assertEqual(refused("nope").error["code"], "unknown")
        done = self.runner(StubModel()).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(refused(done.run_id).error["code"], "finished")
        failed = self.runner(StubModel(classify_reply={})).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(refused(failed.run_id).error["code"], "finished")
        (self.files / "inbox" / "m.txt").write_text("my invoice is wrong")  # the first run moved it
        held = self._stopped_run(StubModel())
        self.assertTrue(self.store.take_lease("u", "c", held.run_id, 7, "other"))
        self.assertEqual(refused(held.run_id).error["code"], "already_running")

    def test_cancelled_cannot_resume(self):
        stopped = self._stopped_run(StubModel())
        self.assertEqual(self.store.request_stop("u", "c", stopped.run_id), "cancelled")
        result = self.runner(StubModel()).run({"action": "resume", "run_id": stopped.run_id})
        self.assertEqual(result.error["code"], "cancelled")
        self.assertEqual(self.store.get("u", "c", stopped.run_id).status, "cancelled")

    def test_ctrl_c_first_press_stops_after_running_nodes(self):
        model = StubModel(barrier=threading.Barrier(3, timeout=5))
        result = self._stopped_run(model, how="pause")
        self.assertEqual(result.status, "stopped")
        statuses = self.statuses(result.run_id)
        self.assertEqual({statuses[n] for n in ("summary", "keywords", "classify")}, {"ok"})
        self.assertNotIn("route", statuses)

    def test_ctrl_c_second_press_does_not_wait_and_the_node_reruns_on_resume(self):
        gate = threading.Event()
        calls = []
        real = CATALOG["llm.summarize@1"].run

        def slow(ctx, args):
            calls.append(1)
            if len(calls) == 1:
                gate.wait(10)
            return real(ctx, args)
        catalog = dict(CATALOG)
        catalog["llm.summarize@1"] = dataclasses.replace(CATALOG["llm.summarize@1"], run=slow)
        model = StubModel()
        runner = self.runner(model, catalog)
        original = self.sink.emit

        def press(event):
            original(event)
            if isinstance(event, StepStarted) and event.agent.startswith("summary "):
                threading.Timer(0.1, runner.stop).start()
        self.sink.emit = press
        started = time.monotonic()
        result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(result.status, "stopped")
        early = self.runner(model, catalog).run({"action": "resume", "run_id": result.run_id})
        self.assertEqual((early.status, early.error["code"]), ("refused", "already_running"))  # still finishing
        gate.set()  # the abandoned node finishes now; its result is discarded
        deadline = time.monotonic() + 5
        while runner_module._ABANDONED and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(runner_module._ABANDONED, {})
        self.assertNotEqual(self.statuses(result.run_id).get("summary"), "ok")
        self.assertEqual(self.store.get("u", "c", result.run_id).status, "stopped")
        again = self.runner(model, catalog).run({"action": "resume", "run_id": result.run_id})
        self.assertEqual(again.status, "completed", again.error)
        self.assertEqual(len(calls), 2)  # the interrupted node ran again
        self.assertEqual(len(self.outputs.list("u", "c")), 1)

    def test_resume_rechecks_capabilities(self):
        stopped = self._stopped_run(StubModel())
        result = self.runner(StubModel(), capabilities=frozenset({"model"})).run(
            {"action": "resume", "run_id": stopped.run_id})
        self.assertEqual((result.status, result.error["code"]), ("refused", "capability_unavailable"))
        self.assertEqual(self.store.get("u", "c", stopped.run_id).status, "stopped")  # nothing changed

    def test_a_rerun_deliver_is_listed_and_announced_once(self):
        first = self.runner(StubModel())
        real = self.store.finish

        def crash(*args, **kwargs):
            raise RuntimeError("process died")
        self.store.finish = crash
        with self.assertRaises(RuntimeError):
            first.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.store.finish = real
        [run] = self.store.list("u", "c")
        # the crash window: deliver's node_finished is recorded, but the checkpoint lacks its result
        thread = f"u:c:pipeline:{run.id}"
        history = list(self.saver.list({"configurable": {"thread_id": thread}}))
        before = next(i for i, t in enumerate(history) if "deliver" not in t.checkpoint["channel_values"].get("results", {})
                      and "report" in t.checkpoint["channel_values"].get("results", {}))
        for t in history[:before]:
            del self.saver.storage[thread][""][t.config["configurable"]["checkpoint_id"]]
        for key in [k for k in self.saver.writes if k[0] == thread]:
            del self.saver.writes[key]
        self.store.db.execute("UPDATE pipeline_runs SET heartbeat = 0 WHERE id = ?", (run.id,))
        result = self.runner(StubModel()).run({"action": "resume", "run_id": run.id})
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(len(result.delivered), 1)
        self.assertEqual(len([e for e in self.sink.events if isinstance(e, FileEvent)]), 1)
        self.assertEqual(self.outputs.list("u", "c")[0].version, 1)

    def test_the_late_shutdown_traceback_is_kept_quiet(self):
        import logging
        from deep_agents_demo.core.quiet import _QuietAtExit, install_quiet_at_exit
        logger = logging.getLogger("concurrent.futures")
        install_quiet_at_exit()
        install_quiet_at_exit()
        self.assertEqual(len([f for f in logger.filters if isinstance(f, _QuietAtExit)]), 1)

        def record(error):
            return logging.LogRecord("concurrent.futures", logging.ERROR, "f", 1, "x", None,
                                     (type(error), error, None))
        self.assertFalse(logger.filter(record(RuntimeError("cannot schedule new futures after shutdown"))))
        self.assertTrue(logger.filter(record(RuntimeError("something else"))))
        self.assertTrue(logger.filter(record(ValueError("new futures after shutdown"))))

    def test_each_node_is_announced_as_it_finishes_not_at_the_end(self):
        result = self.runner(StubModel(urgency="high")).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        events = [e for e in self.sink.events if isinstance(e, (StepStarted, StepFinished))]
        name = lambda e: e.agent.split(" ")[0] if isinstance(e, StepStarted) else e.run_id.split(":", 1)[1]
        first_finish = {}
        for i, e in enumerate(events):
            if isinstance(e, StepFinished):
                self.assertNotIn(name(e), first_finish)  # once per node
                first_finish[name(e)] = i
        started_at = {name(e): i for i, e in enumerate(events) if isinstance(e, StepStarted)}
        self.assertLess(first_finish["read"], started_at["classify"])  # read ends before the next node begins
        self.assertLess(first_finish["classify"], started_at["route"])
        self.assertEqual(len(first_finish), len(TRIAGE["nodes"]))
        node_events = {e.run_id: e for e in events if isinstance(e, StepFinished)}
        self.assertEqual(node_events[f"{result.run_id}:classify"].status, "ok")
        self.assertEqual(node_events[f"{result.run_id}:classify"].run_id, f"{result.run_id}:classify")

    def test_a_failed_node_is_announced_when_it_fails(self):
        catalog = dict(CATALOG)

        def boom(ctx, args):
            raise NodeFailed("bad_thing", "it broke")
        catalog["llm.extract@1"] = dataclasses.replace(CATALOG["llm.extract@1"], run=boom)
        result = self.runner(StubModel(), catalog).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.status, "failed")
        failed = [e for e in self.sink.events if isinstance(e, StepFinished) and e.status == "failed"]
        self.assertEqual([e.run_id.split(":", 1)[1] for e in failed], ["keywords"])
        finished = [e for e in self.sink.events if isinstance(e, StepFinished)]
        self.assertEqual(len({e.run_id for e in finished}), len(finished))  # none announced twice

    def _press_twice(self, runner, model, catalog):
        """Run triage under the real Ctrl+C handler; two SIGINTs arrive while ``summary`` runs."""
        import signal
        from deep_agents_demo.ui.cli.runners import ctrl_c_runner
        original = self.sink.emit

        def press(event):
            original(event)
            if isinstance(event, StepStarted) and event.agent.startswith("summary "):
                def twice():
                    signal.raise_signal(signal.SIGINT)
                    time.sleep(0.15)
                    signal.raise_signal(signal.SIGINT)
                threading.Timer(0.1, twice).start()
        self.sink.emit = press
        try:
            return ctrl_c_runner(runner, True)(start(TRIAGE, {"file": "inbox/m.txt"}))
        finally:
            self.sink.emit = original

    def test_a_real_second_ctrl_c_ends_the_run_stopped_and_it_resumes(self):
        gate = threading.Event()
        calls = []
        real = CATALOG["llm.summarize@1"].run

        def slow(ctx, args):
            calls.append(1)
            if len(calls) == 1:
                gate.wait(10)
            return real(ctx, args)
        catalog = dict(CATALOG)
        catalog["llm.summarize@1"] = dataclasses.replace(CATALOG["llm.summarize@1"], run=slow)
        model = StubModel()
        runner = self.runner(model, catalog)
        self.addCleanup(gate.set)
        result = self._press_twice(runner, model, catalog)  # no KeyboardInterrupt escapes
        self.assertEqual(result.status, "stopped", result.error)
        row = self.store.get("u", "c", result.run_id)
        self.assertEqual(row.status, "stopped")
        self.assertEqual([r.id for r in self.store.list("u", "c")], [result.run_id])
        early = self.runner(model, catalog).run({"action": "resume", "run_id": result.run_id})
        self.assertEqual((early.status, early.error["code"]), ("refused", "already_running"))
        gate.set()
        deadline = time.monotonic() + 5
        while runner_module._ABANDONED and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(runner_module._ABANDONED, {})
        again = self.runner(model, catalog).run({"action": "resume", "run_id": result.run_id})
        self.assertEqual(again.status, "completed", again.error)
        self.assertEqual(len(calls), 2)

    def test_a_keyboard_interrupt_in_setup_ends_the_run_stopped(self):
        runner = self.runner(StubModel())
        with patch.object(runner_module, "compile_pipeline", side_effect=KeyboardInterrupt):
            result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(result.status, "stopped")
        self.assertEqual(self.store.get("u", "c", result.run_id).status, "stopped")
        resumed = self.runner(StubModel()).run({"action": "resume", "run_id": result.run_id})
        self.assertEqual(resumed.status, "completed", resumed.error)

    def test_an_exception_in_setup_ends_the_run_failed_never_running(self):
        runner = self.runner(StubModel())
        with patch.object(runner_module, "compile_pipeline", side_effect=RuntimeError("no graph")):
            result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual((result.status, result.error["code"]), ("failed", "internal_error"))
        self.assertIn("no graph", result.error["message"])
        self.assertEqual(self.store.get("u", "c", result.run_id).status, "failed")

    def test_a_run_whose_finish_fails_reads_interrupted_at_once(self):
        runner = self.runner(StubModel())
        with patch.object(runner_module, "compile_pipeline", side_effect=RuntimeError("no graph")),                 patch.object(self.store, "finish", side_effect=sqlite3.OperationalError("database is locked")):
            with self.assertRaises(RuntimeError):  # the original error, as before
                runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))
        [row] = self.store.list("u", "c")
        self.assertEqual(row.status, "interrupted")
        self.assertEqual(row.heartbeat, 0)

    def test_an_op_can_remember_and_recall_through_the_run_store(self):
        seen = {}

        def summarize(ctx, args):
            seen["before"] = ctx.recalled()
            ctx.remember({"target": "billing/m-2.txt"})
            seen["after"] = ctx.recalled()
            return {"summary": "s"}
        catalog = dict(CATALOG)
        catalog["llm.summarize@1"] = dataclasses.replace(CATALOG["llm.summarize@1"], run=summarize)
        result = self.runner(StubModel(), catalog).run(start(TRIAGE, {"file": "inbox/m.txt"}))
        self.assertEqual(seen, {"before": None, "after": {"target": "billing/m-2.txt"}})
        self.assertEqual(self.store.node_memo_get(result.run_id, "summary"), {"target": "billing/m-2.txt"})

    def test_mark_interrupted_is_fenced(self):
        runner = self.runner(StubModel())
        with patch.object(runner_module, "compile_pipeline", side_effect=RuntimeError("no graph")):
            result = runner.run(start(TRIAGE, {"file": "inbox/m.txt"}))  # failed: no longer running
        self.assertFalse(self.store.mark_interrupted(result.run_id, pid=runner.pid, host=runner.host))
        self.assertEqual(self.store.get("u", "c", result.run_id).status, "failed")

    def test_an_exception_after_the_lease_on_resume_ends_the_run_failed(self):
        stopped = self._stopped_run(StubModel())
        with patch.object(runner_module, "compile_pipeline", side_effect=RuntimeError("no graph")):
            result = self.runner(StubModel()).run({"action": "resume", "run_id": stopped.run_id})
        self.assertEqual((result.status, result.error["code"]), ("failed", "internal_error"))
        self.assertEqual(self.store.get("u", "c", stopped.run_id).status, "failed")

    def test_the_pause_notice_is_labelled_like_the_other_runners(self):
        from deep_agents_demo.features.orchestration.plans import PlanRunner
        runner = self.runner(StubModel())
        self.assertEqual(runner.notice_label, "[pipeline]")
        self.assertEqual(runner.notice_label[1:-1], runner.label)  # the FileEvent keeps the bare label
        self.assertTrue(PlanRunner.label.startswith("[") and PlanRunner.label.endswith("]"))

    def test_merge_disjoint_refuses_a_duplicate(self):
        self.assertEqual(merge_disjoint({"a": 1}, {"b": 2}), {"a": 1, "b": 2})
        with self.assertRaises(ValueError):
            merge_disjoint({"a": 1}, {"a": 2})


if __name__ == "__main__":
    unittest.main()
