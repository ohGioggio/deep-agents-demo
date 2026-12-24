"""Memory and document search while the provider or the store is failing, and recall after writes."""
import gc
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deep_agents_demo.config import Paths, Settings
from deep_agents_demo.core.assembly import build_agent
from deep_agents_demo.core.results import _failed
from deep_agents_demo.features.documents.index import DocumentIndex
from deep_agents_demo.features.memory.feature import memory_feature
from deep_agents_demo.features.memory.recall import AutoRecallMiddleware
from deep_agents_demo.features.memory.service import MemoryService
from deep_agents_demo.features.memory.updates import Operation
from deep_agents_demo.startup import resources as resources_module
from test_memory import HEADER, FakeMemory, tools_for
from test_rag import FakeEmbeddings

KEY = "sk-proj-abcDEF1234567890ghijKLMNOP"


def down():
    return ConnectionError(f"embeddings down (key {KEY})")


def call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class AgentCase(unittest.TestCase):
    def build(self, service, *replies, mode="auto"):
        from test_memory import RecordingModel
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = RecordingModel(responses=list(replies))
        return build_agent(self.model, InMemorySaver(),
                           FilesystemBackend(root_dir=tmp.name, virtual_mode=True),
                           [memory_feature(service, mode)])

    def say(self, agent, text):
        return agent.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": "t"}})

    def system(self, n):
        return str(self.model.systems[n].content)


class RecallFailureTests(AgentCase):
    def test_the_reply_goes_on_and_warns_once_per_outage(self):
        mem, notes = FakeMemory(), []
        mem.seed("alice", "Prefers pine trees")
        service = MemoryService(mem, "alice", notify=notes.append)
        agent = self.build(service, call("list_memories", {}, "c1"), AIMessage("ok"), AIMessage("ok"),
                           AIMessage("ok"), AIMessage("ok"))
        mem.search_error = down()
        self.assertEqual(self.say(agent, "trees")["messages"][-1].content, "ok")
        self.assertEqual(mem.search_calls, 1, "one search per message, also when it fails")
        self.assertNotIn(HEADER, self.system(0))
        self.say(agent, "trees")
        self.assertEqual(len(notes), 1, notes)
        self.assertNotIn(KEY, notes[0])
        mem.search_error = None
        self.say(agent, "trees")  # the same text: the failure was not kept as "no memories"
        self.assertIn("Prefers pine trees", self.system(-1))
        mem.search_error = down()
        self.say(agent, "more trees")
        self.assertEqual(len(notes), 2, "a new outage is warned about again")

    def test_an_outage_does_not_hide_what_was_already_recalled(self):
        mem = FakeMemory()
        mem.seed("alice", "Prefers pine trees")
        service = MemoryService(mem, "alice")
        agent = self.build(service, AIMessage("ok"), AIMessage("ok"), call("list_memories", {}, "c1"),
                           AIMessage("ok"))
        self.say(agent, "trees")
        mem.search_error = down()
        self.say(agent, "other words")
        self.say(agent, "trees")  # cached: two model calls, no search
        self.assertIn("Prefers pine trees", self.system(2))
        self.assertIn("Prefers pine trees", self.system(3))

    def test_a_stop_is_not_swallowed(self):
        mem = FakeMemory()
        mem.search_error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            AutoRecallMiddleware(MemoryService(mem, "alice")).recalled("q")

    def test_the_warning_reaches_the_resources_warn(self):
        notes = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings.from_env({"RAG_ENABLED": "false"})
            settings = settings.__class__(**{**settings.__dict__, "paths": Paths(
                data=root / "data", workspace=root / "ws", checkpoints=root / "cp.sqlite")})
            fake = FakeMemory()
            fake.close = lambda: None
            fake.search_error = down()
            with patch.object(resources_module, "make_memory", lambda *a: fake), \
                    patch.object(resources_module, "embeddings", lambda *a: None):
                with resources_module.Resources.open(settings, warn=notes.append) as resources:
                    AutoRecallMiddleware(MemoryService(resources.memory, "alice")).recalled("q")
        self.assertEqual(len(notes), 1, notes)


class RecallAfterWritesTests(unittest.TestCase):
    def setUp(self):
        self.mem = FakeMemory()
        self.rome = self.mem.seed("alice", "Lives in Rome")

    def test_forget_is_seen_by_the_next_recall(self):
        service = MemoryService(self.mem, "alice")
        recall = AutoRecallMiddleware(service)
        self.assertEqual(recall.recalled("where in Rome"), ["Lives in Rome"])
        service.forget(self.rome)
        self.assertEqual(recall.recalled("where in Rome"), [])

    def test_add_is_seen_by_the_next_recall(self):
        service = MemoryService(self.mem, "alice")
        recall = AutoRecallMiddleware(service)
        recall.recalled("where in Rome")
        service.remember("Works in Rome")
        self.assertIn("Works in Rome", recall.recalled("where in Rome"))

    def test_update_is_seen_even_when_mem0_reports_an_error_after_saving(self):
        rome = self.rome

        class Decider:
            def decide(self, *args):
                return Operation(kind="UPDATE", memory_id=rome, text="Lives in Oslo, not Rome", reason="moved")

        for raises in (False, True):
            with self.subTest(raises=raises):
                self.mem.items[rome]["memory"] = "Lives in Rome"
                service = MemoryService(self.mem, "alice", decider=Decider())
                recall = AutoRecallMiddleware(service)
                recall.recalled("where in Rome")

                def update(memory_id, data, raises=raises):
                    self.mem.items[memory_id]["memory"] = data
                    if raises:
                        raise OSError("after saving")

                self.mem.update = update
                self.assertTrue(service.remember("Lives in Oslo")["stored"])
                self.assertEqual(recall.recalled("where in Rome"), ["Lives in Oslo, not Rome"])

    def test_no_write_means_one_search(self):
        recall = AutoRecallMiddleware(MemoryService(self.mem, "alice"))
        recall.recalled("where in Rome")
        recall.recalled("where in Rome")
        self.assertEqual(self.mem.search_calls, 1)


class WriteDuringSearchTests(unittest.TestCase):
    """Parallel agents share the recall: a write can land while a search is running."""

    def setUp(self):
        self.mem = FakeMemory()
        self.rome = self.mem.seed("alice", "Lives in Rome")
        self.service = MemoryService(self.mem, "alice")
        self.recall = AutoRecallMiddleware(self.service)

    def during_search(self, action):
        search = self.mem.search

        def slow(query, filters, top_k, threshold=None):
            found = search(query, filters, top_k, threshold)
            action()  # after the store was read, before the search returns
            return found

        self.mem.search = slow

    def test_a_memory_forgotten_mid_search_never_comes_back(self):
        def forget():
            self.mem.search = type(self.mem).search.__get__(self.mem)
            self.service.forget(self.rome)
            self.recall.recalled("something else")  # another agent's recall, in between

        self.during_search(forget)
        self.assertEqual(self.recall.recalled("where in Rome"), [])
        self.assertEqual(self.recall.recalled("where in Rome"), [])

    def test_writes_during_every_search_give_nothing_after_two_tries(self):
        self.during_search(lambda: self.service.remember("Likes Rome"))
        self.assertEqual(self.recall.recalled("where in Rome"), [])
        self.assertEqual(self.mem.search_calls, 2)


class SameTurnTests(AgentCase):
    def test_a_forget_is_seen_by_the_next_model_call_of_the_turn(self):
        mem = FakeMemory()
        rome = mem.seed("alice", "Lives in Rome")
        agent = self.build(MemoryService(mem, "alice"), call("forget", {"memory_id": rome}, "c1"),
                           AIMessage("done"))
        result = self.say(agent, "forget that I live in Rome")
        if "__interrupt__" in result:
            agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), {"configurable": {"thread_id": "t"}})
        self.assertIn("Lives in Rome", self.system(0))
        self.assertNotIn(HEADER, self.system(-1))


class ToolErrorTests(AgentCase):
    def assert_error(self, name, result):
        self.assertTrue(_failed(name, result), result)
        self.assertNotIn(KEY, result)

    def test_recall_and_list_answer_with_an_error(self):
        mem = FakeMemory()
        mem.search_error = down()

        def broken(**kwargs):
            raise down()

        mem.get_all = broken
        tools = tools_for(mem)
        self.assert_error("recall", tools["recall"]("x"))
        self.assert_error("list_memories", tools["list_memories"]())

    def test_forget_says_whether_something_may_have_been_deleted(self):
        mem = FakeMemory()
        memory_id = mem.seed("alice", "Lives in Rome")

        def broken(*args):
            raise down()

        mem.delete = broken
        result = tools_for(mem)["forget"](memory_id)
        self.assert_error("forget", result)
        self.assertIn("may or may not", result)
        self.assertNotIn("forgotten", json.loads(result))
        mem.get = broken
        result = tools_for(mem)["forget"](memory_id)
        self.assert_error("forget", result)
        self.assertIn("nothing was deleted", result)
        self.assertIsNone(MemoryService(mem, "alice").describe(memory_id), "the preview shows the id instead")

    def test_the_agent_relays_a_failed_recall(self):
        mem = FakeMemory()
        mem.search_error = down()
        agent = self.build(MemoryService(mem, "alice"), call("recall", {"query": "x"}, "c1"), AIMessage("ok"),
                           mode="tool")
        messages = self.say(agent, "what do I like?")["messages"]
        self.assertEqual(messages[-1].content, "ok")
        self.assertIn("error", next(m for m in messages if m.type == "tool").content)

    def test_search_docs_answers_with_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "docs" / "uv.md").write_text("Use uv.")
            index = DocumentIndex(root, FakeEmbeddings())
            try:
                index.index(root / "docs")

                def broken(text):
                    raise down()

                index.embeddings.embed_query = broken
                self.assert_error("search_docs", index.tool()("uv"))
            finally:
                index.close()
                gc.collect()


class CutListTests(unittest.TestCase):
    def listed(self, count):
        mem = FakeMemory()
        for number in range(count):
            mem.seed("alice", f"fact {number}")
        return json.loads(tools_for(mem)["list_memories"]())

    def test_a_cut_list_says_so(self):
        listed = self.listed(101)
        self.assertEqual((listed["count"], len(listed["memories"])), (100, 100))
        self.assertIn("more", listed["note"])

    def test_a_whole_list_has_no_note(self):
        for count in (0, 100):
            with self.subTest(count=count):
                self.assertEqual(set(self.listed(count)), {"count", "memories"})


if __name__ == "__main__":
    unittest.main()
