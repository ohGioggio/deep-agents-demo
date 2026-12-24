"""A delegated run's thread belongs to its chat: no clash between chats, deleted and renamed with it."""
import asyncio
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from support.delegation import REMOVED, calls, parent_on
from support.models import ToolFreeModel as Scripted

from deep_agents_demo.core import delegation
from deep_agents_demo.persistence.chats import Chats, thread_id


def approve():
    return {"decisions": [{"type": "approve"}]}


def turns():
    """One delegation that pauses once; the call id is the same in every chat."""
    return [calls(("task", {"description": "go", "subagent_type": "helper"}, "functions.task:0")),
            calls(("remove_file", {"path": "/d1"}, "r1")),
            AIMessage(content="sub done"), AIMessage(content="all done")]


def result_of(messages):
    return next(m.content for m in messages if getattr(m, "tool_call_id", "") == "functions.task:0")


class DelegatedThreads(unittest.TestCase):
    def setUp(self):
        REMOVED.clear()
        delegation._APPLIED.clear()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        conn = sqlite3.connect(tmp / "checkpoints.sqlite", check_same_thread=False)
        self.addCleanup(conn.close)
        self.saver = SqliteSaver(conn)
        self.chats = Chats(self.saver, None, "u")

    def config(self, chat):
        return {"configurable": {"thread_id": thread_id("u", chat)}}

    def threads(self):
        with self.saver.cursor() as cur:
            rows = cur.execute("SELECT thread_id FROM checkpoints UNION SELECT thread_id FROM writes")
            return sorted(row[0] for row in rows.fetchall())

    def start(self, chat):
        parent = parent_on(Scripted(responses=turns()), self.saver)
        result = parent.invoke({"messages": [HumanMessage(content="go")]}, self.config(chat))
        self.assertIn("__interrupt__", result)
        return parent

    def finish(self, parent, chat):
        snapshot = parent.get_state(self.config(chat))
        items = [item for task in snapshot.tasks for item in task.interrupts]
        return parent.invoke(Command(resume={item.id: approve() for item in items}), self.config(chat))

    def test_the_same_call_id_in_two_chats_does_not_clash(self):
        parents = {chat: self.start(chat) for chat in ("a", "b")}  # both paused at once
        for chat, parent in parents.items():
            self.assertEqual(result_of(self.finish(parent, chat)["messages"]), "sub done")
        delegated = [t for t in self.threads() if ":task:" in t]
        self.assertEqual(len(delegated), 2)
        for chat in ("a", "b"):
            self.assertTrue(any(t.startswith(thread_id("u", chat) + ":task:") for t in delegated))

    def test_delete_and_rename_take_the_delegated_thread(self):
        for chat in ("a", "b"):
            self.finish(self.start(chat), chat)
        self.chats.rename("a", "c")
        left = self.threads()
        self.assertFalse([t for t in left if t.startswith(thread_id("u", "a"))], left)
        self.assertTrue([t for t in left if t.startswith(thread_id("u", "c") + ":task:")], left)
        self.chats.delete("c")
        self.chats.delete("b")
        self.assertEqual(self.threads(), [])

    def test_a_restart_while_paused_is_still_refused(self):
        parent = self.start("a")
        delegation._APPLIED.clear()
        result = self.finish(parent, "a")
        self.assertIn("interrupted by a restart", result_of(result["messages"]))
        self.assertEqual(REMOVED, [])

    def test_the_async_path_uses_the_same_thread(self):
        from langgraph.checkpoint.memory import InMemorySaver
        saver = InMemorySaver()
        parent = parent_on(Scripted(responses=turns()), saver)

        async def run():
            result = await parent.ainvoke({"messages": [HumanMessage(content="go")]}, self.config("a"))
            resume = {item.id: approve() for item in result["__interrupt__"]}
            return await parent.ainvoke(Command(resume=resume), self.config("a"))
        self.assertEqual(result_of(asyncio.run(run())["messages"]), "sub done")
        self.assertTrue(any(t.startswith(thread_id("u", "a") + ":task:") for t in saver.storage))


if __name__ == "__main__":
    unittest.main()
