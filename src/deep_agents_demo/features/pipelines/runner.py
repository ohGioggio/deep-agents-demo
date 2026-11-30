"""PipelineRunner: start a run, keep its execution record, and send its step events."""
from __future__ import annotations

import json
import os
import secrets
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from deep_agents_demo.models.events import FileEvent, StepFinished, StepStarted

from .compile import compile_pipeline
from .conditions import ConditionError, evaluate
from .definition import Definition, canonical_json, parse_definition
from .ops import NodeFailed, OpContext
from .validate import validate
from .values import InputError, ValueResolutionError, bind_inputs, resolve

MAX_CONCURRENCY = 4
RECURSION_LIMIT = 200
ERROR_TEXT = 300
LOST = {"code": "lost_lease", "message": "another process took this run over"}


@dataclass
class RunResult:
    run_id: str
    status: str
    outputs: dict = field(default_factory=dict)
    error: dict | None = None
    delivered: list[dict] = field(default_factory=list)


class _Halt(Exception):
    """Ends the graph early: a stop, a failure elsewhere, or a lost lease (the reason is on the runner)."""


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
    label = "pipeline"
    quiet = False
    heartbeat_interval = 60.0  # seconds between heartbeats while a run is active

    def __init__(self, *, store, catalog, checkpointer, context: Callable[[str, str], OpContext],
                 chat_thread: str, user: str, chat: str, sink, capabilities,
                 pid: int | None = None, host: str | None = None):
        self.store, self.catalog, self.checkpointer, self.context = store, catalog, checkpointer, context
        self.chat_thread, self.user, self.chat, self.sink = chat_thread, user, chat, sink
        self.capabilities = capabilities
        self.pid = os.getpid() if pid is None else pid
        self.host = socket.gethostname() if host is None else host
        self._stop_after_running = False
        self._stop_now = False
        self._lock = threading.RLock()
        self._reset("")

    def _reset(self, run_id: str) -> None:
        self.run_id = run_id
        self._definition: Definition | None = None
        self._order: dict[str, int] = {}
        self._end: dict | None = None
        self._statuses: dict[str, str] = {}
        self._durations: dict[str, float] = {}
        self._delivered: list[dict] = []

    # --- controls ---
    def request_pause(self) -> None:
        """Start no new node; the ones running finish, and the run ends ``stopped``."""
        self._stop_after_running = True

    def stop(self) -> None:
        """End the run ``stopped`` at the next node boundary."""
        self._stop_now = True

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
        self._reset(secrets.token_hex(4))
        self._stop_after_running = self._stop_now = False
        run_id, raw = self.run_id, request["definition"]
        text = raw if isinstance(raw, str) else canonical_json(raw)
        given = request.get("inputs") or {}
        self.store.create(self.user, self.chat, run_id, request["pipeline"], request["revision"], text,
                          given, self.pid, self.host)
        diagnostics = validate(raw, catalog=self.catalog, capabilities=self.capabilities)
        if diagnostics:
            return self._refuse("invalid_definition",
                                "; ".join(f"{d.path or '$'}: {d.message}" for d in diagnostics))
        definition = parse_definition(raw)
        try:
            bound = bind_inputs(definition, given)
        except InputError as error:
            return self._refuse("invalid_inputs", str(error))
        self._definition = definition
        self._order = {node_id: i for i, node_id in enumerate(definition.nodes, 1)}
        graph = compile_pipeline(definition, catalog=self.catalog, run_node=self._run_node,
                                 checkpointer=self.checkpointer)
        config = {"configurable": {"thread_id": f"{self.chat_thread}:pipeline:{run_id}"},
                  "max_concurrency": MAX_CONCURRENCY, "recursion_limit": RECURSION_LIMIT}
        state = None
        done = threading.Event()
        ticker = threading.Thread(target=self._beat, args=(done,), daemon=True)
        ticker.start()
        try:
            state = graph.invoke({"inputs": bound, "results": {}}, config)
        except _Halt:
            pass
        except Exception as error:  # noqa: BLE001 - the graph itself failed: still a recorded failure
            self._halt("failed", node=None, code="internal_error", message=str(error)[:ERROR_TEXT])
        finally:
            done.set()
            ticker.join()
        return self._conclude(definition, bound, state)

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
        status, outputs = "completed", {}
        if end is None:
            try:
                status, outputs = self._final(definition, inputs, state["results"] if state else {})
            except ValueResolutionError as error:
                self._halt("failed", node=None, code="invalid_outputs", message=str(error)[:ERROR_TEXT])
                end = self._end
        if end and end["kind"] == "stopped":
            self._step_events()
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
            error = {"node": end["node"], "code": end["code"], "message": end["message"],
                     "delivered": self._delivered_copy()}
            if not self.store.finish(run_id, "failed", None, json.dumps(error), pid=self.pid, host=self.host):
                return self._lost()
            return RunResult(run_id, "failed", {}, error, self._delivered_copy())
        if not self.store.finish(run_id, status, outputs, None, pid=self.pid, host=self.host):
            return self._lost()
        return RunResult(run_id, status, outputs, None, self._delivered_copy())

    def _final(self, definition: Definition, inputs: dict, results: dict) -> tuple[str, dict]:
        outputs = resolve(definition.outputs, inputs, results)
        joined = {src for sources, _ in definition.after_all for src in sources}
        status = "completed"
        for node_id, node in definition.nodes.items():
            terminal = node.op != "switch" and node_id not in definition.next and node_id not in joined
            if terminal and node_id in results and node_id in definition.finish:
                entry = definition.finish[node_id]
                status = entry.get("status", "completed")
                outputs = {**outputs, **resolve(entry.get("outputs") or {}, inputs, results)}
                break
        return status, outputs

    def _step_events(self) -> None:
        with self._lock:
            snapshot = list(self._statuses.items())
            durations = dict(self._durations)
        for node_id, status in snapshot:
            if status == "running":
                status = "failed"
            self._emit(StepFinished(self.run_id, "pipeline", self._order[node_id], status, 1,
                                    durations.get(node_id, 0.0), 0, 0))

    # --- one node ---
    def _run_node(self, node_id: str, state: dict) -> dict:
        run_id, definition = self.run_id, self._definition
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
        self._emit(StepStarted(run_id, "pipeline", self._order[node_id], len(definition.nodes),
                               f"{node_id} ({node.op})"))
        if bad is not None:
            raise self._failed(node_id, started, "invalid_value", bad)
        try:
            if node.op == "switch":
                output = self._decide(node, inputs, results)
            else:
                output = self.catalog[node.op].run(self.context(run_id, node_id), args)
        except ConditionError as error:
            raise self._failed(node_id, started, "condition_error", str(error)) from None
        except ValueResolutionError as error:
            raise self._failed(node_id, started, "invalid_value", str(error)) from None
        except NodeFailed as error:
            raise self._failed(node_id, started, error.code, error.message) from None
        except Exception as error:  # noqa: BLE001 - an op bug is a failed node, not a crashed run
            raise self._failed(node_id, started, "internal_error", str(error)[:ERROR_TEXT]) from None
        with self._lock:
            self._durations[node_id] = time.monotonic() - started
            self._statuses[node_id] = "ok"
        self._owned(self.store.node_finished(run_id, node_id, "ok", output, pid=self.pid, host=self.host))
        if node.op == "file.deliver@1":
            self._delivered_file(args, output)
        self._owned(self.store.heartbeat(run_id, pid=self.pid, host=self.host))
        return output

    def _failed(self, node_id: str, started: float, code: str, message: str) -> _Halt:
        with self._lock:
            self._statuses[node_id] = "failed"
            self._durations[node_id] = time.monotonic() - started
        if not self.store.node_finished(self.run_id, node_id, "failed", None, f"{code}: {message}",
                                        pid=self.pid, host=self.host):
            return self._halt("lost")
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
            self._delivered.append(artifact)
        self._emit(FileEvent(self.label, artifact.get("name", ""), artifact.get("version", 0),
                             artifact.get("kind", ""), artifact.get("bytes", 0), args.get("caption") or "",
                             artifact.get("path", artifact.get("name", ""))))
