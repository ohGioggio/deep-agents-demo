"""Made-up pipelines, scripted structured models and the base cases of the pipeline tests."""
import hashlib
import tempfile
import threading
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from deepagents.backends import FilesystemBackend
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from support.backends import FileOpsBackend
from support.models import call

from deep_agents_demo.features.files.feature import deliver_file
from deep_agents_demo.features.pipelines.folder import ChatFolder
from deep_agents_demo.features.pipelines.ops import CATALOG, OpContext, capabilities
from deep_agents_demo.features.pipelines.runner import PipelineRunner
from deep_agents_demo.features.pipelines.validate import validate
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore


def diagnostic_codes(diags):
    """The codes of diagnostics already at hand."""
    return [d.code for d in diags]


def definition_codes(definition, **kw):
    """The codes of the diagnostics the check gives ``definition``."""
    return diagnostic_codes(validate(definition, **kw))


def merge(node_id, values=None):
    return {"id": node_id, "op": "data.merge@1", "args": {"values": values or {}}}


def graph(nodes, nxt, start=None, after_all=(), **extra):
    d = {"schema_version": 1, "nodes": nodes,
         "control": {"start": start or nodes[0]["id"], "next": nxt, "after_all": list(after_all)}}
    d.update(extra)
    return d


def switch(node_id, routes):
    return {"id": node_id, "op": "switch", "routes": routes}


CAPS = frozenset({"model", "file_output"})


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


class LockedSink:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def emit(self, event):
        with self.lock:
            self.events.append(event)


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def with_structured_output(self, schema):
        def respond(messages):
            self.calls.append((schema, messages))
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return RunnableLambda(respond)


def run(op_id, args, model):
    ctx = OpContext(run_id="r", node_id="n", model=model, folder=None, deliver=None, attachments=None, chat="c")
    return CATALOG[op_id].run(ctx, args)


def text_of(messages):
    return "\n".join(str(m.content) for m in messages)


ALL = frozenset({"model", "file_output", "decider"})


def pipeline(node, switch_on=None):
    """One decide node `c`; with `switch_on` (a field of c) a switch to `hi` (>= 0.5) or `lo`."""
    nodes = [{"id": "c", **node}]
    control = {"start": "c", "next": {}}
    outputs = {"p": {"$ref": "nodes.c"}}
    if switch_on:
        nodes += [{"id": "route", "op": "switch", "routes": [
            {"when": {"left": {"$ref": switch_on}, "op": "gte", "right": 0.7}, "go_to": "hi"},
            {"otherwise": "lo"}]},
            {"id": "hi", "op": "data.merge@1", "args": {"values": {"r": "hi"}}},
            {"id": "lo", "op": "data.merge@1", "args": {"values": {"r": "lo"}}}]
        control["next"] = {"c": ["route"]}
    return {"schema_version": 1, "description": "d", "inputs": {"text": {"type": "string", "default": "t"}},
            "nodes": nodes, "control": control, "outputs": outputs}


CHECK = {"op": "decide.check@1", "args": {"text": {"$ref": "inputs.text"}, "question": "Is it urgent?"}}
CLASSIFY = {"op": "decide.classify@1", "args": {"text": {"$ref": "inputs.text"},
                                                "labels": {"team": ["billing", "tech"]}}}
SCORE = {"op": "decide.score@1", "args": {"text": {"$ref": "inputs.text"}, "question": "How bad?",
                                          "levels": ["low", "mid", "high"]}}


class DeciderHarness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        files = self.root / "files"
        files.mkdir()
        self.folder = ChatFolder(FilesystemBackend(root_dir=files, virtual_mode=True), "", "local", files)
        self.outputs = OutputStore(self.root / "out")
        self.store = PipelineRunStore(self.root / "runs.db")
        self.addCleanup(self.store.close)
        self.events = []

    def runner(self, decider, capabilities=ALL, user="alice", name="p"):
        def context(run_id, node_id):
            return OpContext(run_id=run_id, node_id=node_id, model=None, folder=self.folder,
                             deliver=partial(deliver_file, self.outputs, user, "c"), attachments=None, chat="c",
                             decider=decider)
        sink = SimpleNamespace(emit=self.events.append)
        return PipelineRunner(store=self.store, catalog=CATALOG, checkpointer=InMemorySaver(), context=context,
                              chat_thread=f"{user}:c", user=user, chat="c", sink=sink,
                              capabilities=capabilities, pid=1, host="h")

    @staticmethod
    def start(definition, name="p"):
        return {"action": "start", "pipeline": name, "revision": 1, "definition": definition, "inputs": {}}


def submit(definition, call_id):
    return call("pipeline_submit", {"definition": definition}, call_id)


class EngineBase(unittest.TestCase):
    """What EngineTests and the tests that borrow from it share."""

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
        self.sink = LockedSink()

    def runner(self, model, catalog=None, capabilities=CAPS):
        def context(run_id, node_id):
            return OpContext(run_id=run_id, node_id=node_id, model=model, folder=self.folder,
                             deliver=partial(deliver_file, self.outputs, "u", "c"), attachments=None, chat="c")
        return PipelineRunner(store=self.store, catalog=catalog or CATALOG, checkpointer=self.saver,
                              context=context, chat_thread="u:c", user="u", chat="c", sink=self.sink,
                              capabilities=capabilities, pid=4242, host="h")

    def statuses(self, run_id):
        return {n.node: n.status for n in self.store.nodes(run_id)}


class OpBase(unittest.TestCase):
    """What OpTests and the tests that borrow from it share."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.backend = FileOpsBackend()
        self.folder = ChatFolder(self.backend, "/b", "sandbox")
        self.records = {}
        self.attachments = SimpleNamespace(
            user="u", store=SimpleNamespace(get=lambda user, chat, id: self.records.get((user, chat, id))),
            read_bytes=lambda record, chat=None: self.backend.files["/b/" + record["path"]])
        self.outputs = OutputStore(Path(tmp.name) / "out")
        self.ctx = OpContext(run_id="r1", node_id="n1", model=None, folder=self.folder,
                             deliver=partial(deliver_file, self.outputs, "u", "chat"),
                             attachments=self.attachments, chat="chat")

    def attach(self, id="a1", data=b"hello", markdown=None, sha=None):
        self.backend.files["/b/uploads/f.txt"] = data
        record = {"id": id, "name": "f.txt", "stored_name": "f.txt", "path": "uploads/f.txt", "kind": "txt",
                  "sha256": sha or hashlib.sha256(data).hexdigest(), "markdown": None}
        if markdown is not None:
            self.backend.files["/b/uploads/f.txt.md"] = markdown
            record["markdown"] = {"path": "uploads/f.txt.md", "sha256": hashlib.sha256(markdown).hexdigest()}
        self.records[("u", "chat", id)] = record
        return record

    def run_op(self, op, **args):
        return CATALOG[op].run(self.ctx, args)

    def memo_ctx(self):
        memo = {}
        self.ctx.memo_set = lambda value: memo.update(value) or True
        self.ctx.memo_get = lambda: dict(memo) or None
        return memo
