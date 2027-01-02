"""PipelineRunner: start a run, keep its execution record, and send its step events."""
from __future__ import annotations

import contextvars
import json
import os
import secrets
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from deep_agents_demo.core.quiet import install_quiet_at_exit
from deep_agents_demo.models.events import FileEvent, StepFinished, StepStarted
from deep_agents_demo.providers.chat import BEFORE_ATTEMPT
from deep_agents_demo.providers.usage import CURRENT, Tally

from .compile import compile_pipeline
from .conditions import ConditionError, evaluate
from .definition import Definition, canonical_json, parse_definition
from .ops import NodeFailed, OpContext
from .validate import validate
from .values import InputError, ValueResolutionError, bind_inputs, resolve

MAX_CONCURRENCY = 4
RECURSION_LIMIT = 200
ERROR_TEXT = 300
# Worker threads left running by stop(), per (user, chat, run_id), for the whole process: a resume waits
# until they end, so two copies of a node never run at once.
_ABANDONED: dict[tuple, list[threading.Thread]] = {}
_ABANDONED_LOCK = threading.Lock()
install_quiet_at_exit()  # a stopped node's late traceback at exit stays off the terminal
LOST = {"code": "lost_lease", "message": "another process took this run over"}


@dataclass
class RunResult:
    """``status`` is the run's status, or ``"refused"`` when a resume was turned away and nothing changed:
    then ``error["code"]`` is ``unknown``, ``cancelled``, ``finished``, ``already_running`` or
    ``capability_unavailable``. Callers should switch on ``error["code"]``."""
    run_id: str
    status: str
    outputs: dict = field(default_factory=dict)
    error: dict | None = None
    delivered: list[dict] = field(default_factory=list)


class _Halt(Exception):
    """Ends the graph early: a stop, a failure elsewhere, or a lost lease (the reason is on the runner)."""


class _StopNode(KeyboardInterrupt):
    """``stop()`` reached a node's model or decision call: no further attempt. Not an ``Exception``, so no
    ``except Exception`` on the way (the HTTP client's, an op's) retries it or records a failed node."""


def _is_ref(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == {"$ref"}


def resolve_args(value: Any, inputs: dict, results: dict) -> Any:
    """``values.resolve``, except that ``{"$ref": "item...."}`` stays as it is (data.filter reads it)."""
    if _is_ref(value) and isinstance(value["$ref"], str) and value["$ref"].startswith("item."):
        return value
    if isinstance(value, dict):
        if _is_ref(value) or "$template" in value or "one_of" in value:
            return resolve(value, inputs, results)
        return {k: resolve_args(v, inputs, results) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_args(v, inputs, results) for v in value]
    return value


class PipelineRunner:
    label = "pipeline"  # the FileEvent's label
    notice_label = "[pipeline]"  # in front of the pause notice, like [plan], [room] and [swarm]
    quiet = False
    heartbeat_interval = 60.0  # seconds between heartbeats while a run is active

    def __init__(self, *, store, catalog, checkpointer, context: Callable[[str, str], OpContext],
                 chat_thread: str, user: str, chat: str, sink, capabilities,
                 pid: int | None = None, host: str | None = None):
        self.store, self.catalog, self.checkpointer, self.context = store, catalog, checkpointer, context
        self.chat_thread, self.user, self.chat, self.sink = chat_thread, user, chat, sink
        self.capabilities = capabilities
        self.pipeline = ""  # the name of the run in progress (for the decision log's source)
        self.pid = os.getpid() if pid is None else pid
        self.host = socket.gethostname() if host is None else host
        self._stop_after_running = False
        self._stop_now = False
        self._epoch = 0
        self._abandon = threading.Event()
        self._lock = threading.RLock()
        self._reset("")

    def _reset(self, run_id: str) -> None:
        self._epoch += 1  # a node still running from an abandoned run must not write into this one
        self._abandon = threading.Event()
        self.run_id = run_id
        self._definition: Definition | None = None
        self._order: dict[str, int] = {}
        self._end: dict | None = None
        self._statuses: dict[str, str] = {}
        self._durations: dict[str, float] = {}
        self._usage: dict[str, tuple[int, int, int]] = {}  # node -> (model calls, tokens in, tokens out)
        self._delivered: list[dict] = []
        self._announced: set[str] = set()  # nodes whose StepFinished has been sent

    # --- controls ---
    def request_pause(self) -> None:
        """First Ctrl+C: start no new node; the ones running finish, and the run ends ``stopped``."""
        self._stop_after_running = True

    def stop(self) -> None:
        """Second Ctrl+C: start no new node and end the run ``stopped`` now. Running nodes (a model call
        cannot be interrupted) are not waited for: their results are discarded and they run again on
        resume. ``file.deliver``'s delivery key and ``file.move``'s already-there check make that safe."""
        self._stop_now = True
        self._abandon.set()

    # --- events and records ---
    def _emit(self, event) -> None:
        with self._lock:
            self.sink.emit(event)

    def _halt(self, kind: str, **info) -> _Halt:
        """Record why the run ends (the first reason wins) and give back the exception to raise."""
        with self._lock:
            # A failure beats a stop (a failed sibling must show at the run level); otherwise the first wins.
            if self._end is None or (kind == "failed" and self._end["kind"] == "stopped"):
                self._end = {"kind": kind, **info}
        return _Halt()

    def _owned(self, written: bool) -> None:
        if not written:
            raise self._halt("lost")

    # --- the run ---
    def run(self, request: dict) -> RunResult:
        if request.get("action") == "resume":
            return self._resume(request["run_id"])
        self._reset(secrets.token_hex(4))
        self._stop_after_running = self._stop_now = False
        run_id, raw = self.run_id, request["definition"]
        self.pipeline = request["pipeline"]
        text = raw if isinstance(raw, str) else canonical_json(raw)
        given = request.get("inputs") or {}
        self.store.create(self.user, self.chat, run_id, request["pipeline"], request["revision"], text,
                          given, self.pid, self.host)
        try:
            diagnostics = validate(raw, catalog=self.catalog, capabilities=self.capabilities)
            if diagnostics:
                return self._refuse("invalid_definition",
                                    "; ".join(f"{d.path or '$'}: {d.message}" for d in diagnostics))
            definition = parse_definition(raw)
            try:
                bound = bind_inputs(definition, given)
            except InputError as error:
                return self._refuse("invalid_inputs", str(error))
            return self._execute(definition, bound, {"inputs": bound, "results": {}})
        except BaseException as error:  # the row must never stay "running" because the setup broke
            return self._ended_by(error)

    def _ended_by(self, error: BaseException) -> RunResult:
        """The run's setup (or anything outside the graph) raised: end the row ``stopped`` for a Ctrl+C,
        ``failed`` otherwise, and answer with that. Only an ``Exception`` or a Ctrl+C becomes a result."""
        run_id = self.run_id
        if isinstance(error, KeyboardInterrupt):
            status, stored, result_error = "stopped", None, None
        else:
            result_error = {"code": "internal_error", "message": str(error)[:ERROR_TEXT]}
            status, stored = "failed", json.dumps(result_error)
        try:
            self.store.finish(run_id, status, None, stored, pid=self.pid, host=self.host)
        except Exception:  # noqa: BLE001 - the row could not be ended: say what really went wrong, not "failed"
            try:  # one more fenced try, so the row reads "interrupted" now, not after the staleness window
                self.store.mark_interrupted(run_id, pid=self.pid, host=self.host)
            except Exception:  # noqa: BLE001 - the same database is failing: the heartbeat goes stale instead
                pass
            raise error from None
        if not isinstance(error, (Exception, KeyboardInterrupt)):
            raise error
        return RunResult(run_id, status, {}, result_error, self._delivered_copy())

    def _execute(self, definition: Definition, bound: dict, payload: dict | None) -> RunResult:
        self._definition = definition
        self._order = {node_id: i for i, node_id in enumerate(definition.nodes, 1)}
        graph = compile_pipeline(definition, catalog=self.catalog, run_node=self._run_node,
                                 checkpointer=self.checkpointer)
        config = {"configurable": {"thread_id": f"{self.chat_thread}:pipeline:{self.run_id}"},
                  "max_concurrency": MAX_CONCURRENCY, "recursion_limit": RECURSION_LIMIT}
        box: dict = {}
        run_id = self.run_id
        finished, done = threading.Event(), threading.Event()
        abandon = self._abandon

        def work() -> None:
            try:
                box["state"] = graph.invoke(payload, config)
            except _Halt:
                pass
            except Exception as error:  # noqa: BLE001 - the graph itself failed: still a recorded failure
                self._halt("failed", node=None, code="internal_error", message=str(error)[:ERROR_TEXT])
            finally:
                finished.set()
                with _ABANDONED_LOCK:  # an abandoned worker leaves the registry when it ends
                    key = (self.user, self.chat, run_id)
                    _ABANDONED[key] = [t for t in _ABANDONED.get(key, []) if t is not threading.current_thread()]
                    if not _ABANDONED[key]:
                        del _ABANDONED[key]

        ticker = threading.Thread(target=self._beat, args=(done,), daemon=True)
        ticker.start()
        context = contextvars.copy_context()  # the turn's usage tally follows the run into its thread

        def check_stopped() -> None:  # this run's own event: a later run of the runner has another
            if abandon.is_set():
                raise _StopNode()

        context.run(BEFORE_ATTEMPT.set, check_stopped)  # asked before every retry, and while one waits
        worker = threading.Thread(target=context.run, args=(work,), daemon=True)
        worker.start()
        def abandon_worker() -> None:
            """Do not wait for the running nodes: they finish on their own, and a resume waits for them."""
            key = (self.user, self.chat, run_id)
            with _ABANDONED_LOCK:
                if worker.is_alive():
                    _ABANDONED.setdefault(key, []).append(worker)
            self._stop_now = True
            abandon.set()
            self._halt("stopped")
        try:
            while not finished.wait(0.02):
                if abandon.is_set():  # the second Ctrl+C (stop()): do not wait for the running nodes
                    abandon_worker()
                    break
        except KeyboardInterrupt:  # the second Ctrl+C's signal handler raised it here: end the run properly
            abandon_worker()
        finally:
            done.set()
            ticker.join()
        if finished.is_set():
            worker.join()
        return self._conclude(definition, bound, box.get("state"))

    def _resume(self, run_id: str) -> RunResult:
        def refuse(code: str, message: str) -> RunResult:
            return RunResult(run_id, "refused", {}, {"code": code, "message": message}, [])
        row = self.store.get(self.user, self.chat, run_id)
        if row is None:
            return refuse("unknown", f"no run {run_id!r} in this chat")
        if row.status == "cancelled":
            return refuse("cancelled", "this run was cancelled and cannot be resumed")
        if row.status in ("completed", "failed", "needs_input"):
            return refuse("finished", f"this run already ended {row.status}")
        key = (self.user, self.chat, run_id)
        with _ABANDONED_LOCK:
            alive = [t for t in _ABANDONED.get(key, []) if t.is_alive()]
            if alive:
                _ABANDONED[key] = alive
            else:
                _ABANDONED.pop(key, None)
        if alive:
            return refuse("already_running", "a node stopped by Ctrl+C is still finishing; try again shortly")
        unavailable = [d for d in validate(json.loads(row.definition), catalog=self.catalog,
                                           capabilities=self.capabilities)
                       if d.code == "capability_unavailable"]
        if unavailable:  # settings change between a stop and a resume
            return refuse("capability_unavailable", "; ".join(d.message for d in unavailable))
        if not self.store.take_lease(self.user, self.chat, run_id, self.pid, self.host):
            return refuse("already_running", "another process is running this run")
        self._reset(run_id)
        self.pipeline = row.pipeline
        self._stop_after_running = self._stop_now = False
        try:  # the lease is ours: whatever breaks from here on must not leave the row "running"
            definition = parse_definition(json.loads(row.definition))  # the run's own definition, not the store's
            bound = bind_inputs(definition, row.inputs or {})
            for node in self.store.nodes(run_id):  # done is not run again (LangGraph's checkpoint)
                if node.status in ("ok", "skipped"):
                    self._statuses[node.node] = node.status
                    self._announced.add(node.node)  # the earlier run showed it
                    self._durations[node.node] = max(0.0, (node.finished or node.started) - node.started)
                    artifact = node.output.get("artifact") if isinstance(node.output, dict) else None
                    if node.status == "ok" and definition.nodes[node.node].op == "file.deliver@1" and artifact:
                        self._delivered.append(artifact)
            # A run stopped before its graph began has no checkpoint to continue from: it starts afresh.
            begun = self.checkpointer.get_tuple(
                {"configurable": {"thread_id": f"{self.chat_thread}:pipeline:{run_id}"}}) is not None
            return self._execute(definition, bound, None if begun else {"inputs": bound, "results": {}})
        except BaseException as error:
            return self._ended_by(error)

    def _beat(self, done: threading.Event) -> None:
        """Keep the lease fresh while nodes run; a refused heartbeat means the lease is gone."""
        while not done.wait(self.heartbeat_interval):
            if not self.store.heartbeat(self.run_id, pid=self.pid, host=self.host):
                self._halt("lost")
                return

    def _refuse(self, code: str, message: str) -> RunResult:
        error = {"code": code, "message": message}
        self.store.finish(self.run_id, "failed", None, json.dumps(error), pid=self.pid, host=self.host)
        return RunResult(self.run_id, "failed", {}, error, [])

    def _delivered_copy(self) -> list[dict]:
        with self._lock:
            return list(self._delivered)

    def _lost(self) -> RunResult:
        self._step_events()
        return RunResult(self.run_id, "stopped", {}, dict(LOST), self._delivered_copy())

    def _conclude(self, definition: Definition, inputs: dict, state: dict | None) -> RunResult:
        run_id, end = self.run_id, self._end
        if end and end["kind"] == "lost":
            return self._lost()
        status = "completed"
        outputs: dict[str, Any] = {}
        if end is None:
            try:
                status, outputs = self._final(definition, inputs, state["results"] if state else {})
            except ValueResolutionError as error:
                self._halt("failed", node=None, code="invalid_outputs", message=str(error)[:ERROR_TEXT])
                end = self._end
        if end and end["kind"] == "stopped":
            self._step_events(stopped=True)
            if not self.store.finish(run_id, "stopped", None, None, pid=self.pid, host=self.host):
                return self._lost()
            return RunResult(run_id, "stopped", {}, None, self._delivered_copy())
        for node_id in definition.nodes:  # a node that did not run is recorded as skipped
            with self._lock:
                missing = node_id not in self._statuses
                if missing:
                    self._statuses[node_id] = "skipped"
            if missing:
                if not (self.store.node_started(run_id, node_id, {}, pid=self.pid, host=self.host)
                        and self.store.node_finished(run_id, node_id, "skipped", pid=self.pid, host=self.host)):
                    return self._lost()
        self._step_events()
        if end:
            failure = {"node": end["node"], "code": end["code"], "message": end["message"],
                       "delivered": self._delivered_copy()}
            if not self.store.finish(run_id, "failed", None, json.dumps(failure), pid=self.pid, host=self.host):
                return self._lost()
            return RunResult(run_id, "failed", {}, failure, self._delivered_copy())
        if not self.store.finish(run_id, status, outputs, None, pid=self.pid, host=self.host):
            return self._lost()
        return RunResult(run_id, status, outputs, None, self._delivered_copy())

    def _final(self, definition: Definition, inputs: dict, results: dict) -> tuple[str, dict]:
        outputs = resolve(definition.outputs, inputs, results)
        joined = {src for sources, _ in definition.after_all for src in sources}
        ended = [definition.finish[node_id] for node_id, node in definition.nodes.items()
                 if node.op != "switch" and node_id not in definition.next and node_id not in joined
                 and node_id in results and node_id in definition.finish]
        # Parallel ends: the most serious one (needs_input) gives the status, and on an output both name
        # it wins over a completed one; between equals the node defined first wins.
        ended.sort(key=lambda entry: entry.get("status", "completed") != "needs_input")
        for entry in reversed(ended):
            outputs = {**outputs, **resolve(entry.get("outputs") or {}, inputs, results)}
        return (ended[0].get("status", "completed") if ended else "completed"), outputs

    def _step_events(self, stopped: bool = False) -> None:
        with self._lock:
            snapshot = list(self._statuses.items())
            durations = dict(self._durations)
            usage = dict(self._usage)
        for node_id, status in snapshot:
            if status == "running":
                if stopped:  # abandoned mid-run: it runs again on resume
                    continue
                status = "failed"
            self._announce(node_id, status, durations.get(node_id, 0.0), usage.get(node_id, (0, 0, 0)))

    def _announce(self, node_id: str, status: str, duration: float, used: tuple) -> None:
        """Send the node's StepFinished, once: when it ends, or at the run's end for the ones that never ran."""
        with self._lock:
            if node_id in self._announced:
                return
            self._announced.add(node_id)
        calls, tokens_in, tokens_out = used
        self._emit(StepFinished(f"{self.run_id}:{node_id}", "pipeline", self._order[node_id], status, 1,
                                duration, tokens_in, tokens_out, "", calls))

    # --- one node ---
    def _run_node(self, node_id: str, state: dict) -> dict:
        run_id, definition, epoch = self.run_id, self._definition, self._epoch
        assert definition is not None  # set before the first node runs
        with self._lock:
            halted = self._end is not None
        if halted:
            raise _Halt()
        if self._stop_after_running or self._stop_now or self.store.stop_requested(run_id):
            raise self._halt("stopped")
        node = definition.nodes[node_id]
        inputs, results = state["inputs"], state["results"]
        started = time.monotonic()
        try:
            args = {} if node.op == "switch" else resolve_args(node.args, inputs, results)
            bad = None
        except ValueResolutionError as error:
            args, bad = {}, str(error)
        self._owned(self.store.node_started(run_id, node_id, args, pid=self.pid, host=self.host))
        with self._lock:
            self._statuses[node_id] = "running"
        self._emit(StepStarted(f"{run_id}:{node_id}", "pipeline", self._order[node_id], len(definition.nodes),
                               f"{node_id} ({node.op})"))
        if bad is not None:
            raise self._failed(node_id, started, "invalid_value", bad, epoch)
        outer, tally = CURRENT.get(), Tally()  # the node's own count, passed on to the turn's when it ends
        token = CURRENT.set(tally)
        try:
            if node.op == "switch":
                output = self._decide(node, inputs, results)
            else:
                ctx = self.context(run_id, node_id)
                ctx.memo_set = lambda memo: self._owned(
                    self.store.node_memo(run_id, node_id, memo, pid=self.pid, host=self.host))
                ctx.memo_get = lambda: self.store.node_memo_get(run_id, node_id)
                ctx.decision_source = f"pipeline:{self.pipeline}/{node_id}"
                ctx.user = self.user
                output = self.catalog[node.op].run(ctx, args)
        except _Halt:  # a lost lease raised inside the op (a failed memo write): not an op bug
            raise
        except _StopNode:
            raise self._drop(epoch) from None
        except ConditionError as error:
            raise self._failed(node_id, started, "condition_error", str(error), epoch, tally) from None
        except ValueResolutionError as error:
            raise self._failed(node_id, started, "invalid_value", str(error), epoch, tally) from None
        except NodeFailed as error:
            raise self._failed(node_id, started, error.code, error.message, epoch, tally) from None
        except Exception as error:  # noqa: BLE001 - an op bug is a failed node, not a crashed run
            raise self._failed(node_id, started, "internal_error", str(error)[:ERROR_TEXT], epoch, tally) from None
        finally:
            CURRENT.reset(token)
            used = tally.snapshot()
            if outer is not None:
                outer.absorb(*used)
            with self._lock:
                self._usage[node_id] = used
        if self._discarded(epoch):  # the run was stopped while this node ran: drop its result
            raise self._drop(epoch)
        with self._lock:
            self._durations[node_id] = time.monotonic() - started
            self._statuses[node_id] = "ok"
        self._owned(self.store.node_finished(run_id, node_id, "ok", output, pid=self.pid, host=self.host))
        if node.op == "file.deliver@1":
            self._delivered_file(args, output)
        self._announce(node_id, "ok", self._durations[node_id], self._usage.get(node_id, (0, 0, 0)))
        self._owned(self.store.heartbeat(run_id, pid=self.pid, host=self.host))
        return output

    def _discarded(self, epoch: int) -> bool:
        return epoch != self._epoch or self._abandon.is_set()

    def _drop(self, epoch: int) -> _Halt:
        """The exception for a node whose run was stopped. The stop is recorded here too: the node can end
        before the run's own thread has seen it. A node of an earlier run records nothing."""
        return self._halt("stopped") if epoch == self._epoch else _Halt()

    def _failed(self, node_id: str, started: float, code: str, message: str, epoch: int,
                tally: Tally | None = None) -> _Halt:
        if self._discarded(epoch):
            return self._drop(epoch)
        with self._lock:
            self._statuses[node_id] = "failed"
            self._durations[node_id] = time.monotonic() - started
            if tally is not None:  # the node's own count, before the caller's ``finally`` stores it
                self._usage[node_id] = tally.snapshot()
        if not self.store.node_finished(self.run_id, node_id, "failed", None, f"{code}: {message}",
                                        pid=self.pid, host=self.host):
            return self._halt("lost")
        self._announce(node_id, "failed", self._durations[node_id], self._usage.get(node_id, (0, 0, 0)))
        return self._halt("failed", node=node_id, code=code, message=message)

    def _decide(self, node, inputs: dict, results: dict) -> dict:
        def operand(value):
            return resolve(value, inputs, results)
        for route in node.routes:
            if "otherwise" in route:
                return {"go_to": route["otherwise"]}
            if evaluate(route["when"], operand):
                return {"go_to": route["go_to"]}
        raise ConditionError("no route matched and there is no 'otherwise'")

    def _delivered_file(self, args: dict, output: dict) -> None:
        artifact = output.get("artifact") or {}
        with self._lock:
            mine = (artifact.get("name"), artifact.get("version"))
            if any((a.get("name"), a.get("version")) == mine for a in self._delivered):
                return  # a rerun of deliver after a crash: already listed and announced
            self._delivered.append(artifact)
        self._emit(FileEvent(self.label, artifact.get("name", ""), artifact.get("version", 0),
                             artifact.get("kind", ""), artifact.get("bytes", 0), args.get("caption") or "",
                             artifact.get("path", artifact.get("name", ""))))
