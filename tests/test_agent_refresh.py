"""An approved agent is never lost: saved during a rebuild, restored or imported in the same reply."""
import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from langchain_core.tools import StructuredTool
from support.delegation import Factory, same_reply

from deep_agents_demo.core import delegation
from deep_agents_demo.core.delegation import NewAgentDelegation
from deep_agents_demo.features.agents.manager import AgentManager
from deep_agents_demo.persistence.versioned_store import AGENT_TABLES, VersionedStore
from deep_agents_demo.startup import runtime as app


class Agents(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = VersionedStore(Path(tmp.name) / "agents.sqlite", AGENT_TABLES)
        self.addCleanup(self.store.close)
        self.manager = AgentManager(self.store, "alice", frozenset({"ls"}))
        self.said, self.builds = [], []
        self.during = None  # runs inside the first rebuild, after it read the definitions

    def create(self, name):
        self.assertTrue(self.manager.apply(self.manager.plan_create(name, "d", "p"))["saved"])

    def rebuild(self):
        names = {a.name for a in self.manager.definitions()[1]}
        self.builds.append(names)
        during, self.during = self.during, None
        if during is not None:
            during()
        return "agent", names, "make"

    def runtime(self):
        return app.Runtime(agent=None, chats=SimpleNamespace(agent=None), agent_manager=self.manager,
                           rebuild=self.rebuild, say=self.said.append)

    def test_an_agent_saved_during_a_rebuild_is_picked_up_next(self):
        runtime = self.runtime()
        self.create("a")
        self.during = lambda: self.create("b")
        self.assertTrue(runtime.refresh())
        self.assertEqual(runtime.agents, {"a"})
        self.assertTrue(runtime.refresh())
        self.assertEqual(runtime.agents, {"a", "b"})
        self.assertFalse(runtime.refresh())

    def test_a_change_during_a_failed_rebuild_is_kept(self):
        runtime = self.runtime()
        self.create("a")

        def fail():
            self.create("b")
            raise RuntimeError("boom")
        self.during = fail
        self.assertFalse(runtime.refresh())
        self.assertTrue(runtime.refresh())
        self.assertEqual(runtime.agents, {"a", "b"})

    def test_a_failed_rebuild_waits_for_retry_as_before(self):
        runtime = self.runtime()
        self.create("a")

        def fail():
            raise RuntimeError("boom")
        self.during = fail
        self.assertFalse(runtime.refresh())
        self.assertFalse(runtime.refresh())  # not again in the same message
        self.assertTrue(runtime.refresh(retry=True))

    def test_a_stopped_rebuild_stays_pending(self):
        runtime = self.runtime()
        self.create("a")

        def stop():
            raise KeyboardInterrupt
        self.during = stop
        with self.assertRaises(KeyboardInterrupt):
            runtime.refresh()
        self.assertTrue(runtime.refresh())

    def test_list_agents_waits_for_a_rebuild_already_running(self):
        runtime = self.runtime()
        self.manager.refresh = runtime.refresh
        started, release = threading.Event(), threading.Event()
        self.create("a")
        self.during = lambda: (started.set(), release.wait(5))
        other = threading.Thread(target=runtime.refresh)
        other.start()
        started.wait(5)
        threading.Timer(0.1, release.set).start()
        list_agents = {t.__name__: t for t in self.manager.tools()}["list_agents"]
        list_agents()
        self.assertEqual(runtime.agents, {"a"})  # it returned only after the rebuild
        other.join()

    def test_restore_settles_its_call_and_hides_the_runtime(self):
        self.create("a")
        self.manager.apply(self.manager.plan_remove("a"))
        tools = {t.__name__: t for t in self.manager.tools()}
        result = json.loads(tools["restore_agent"]("a", 1, runtime=SimpleNamespace(tool_call_id="r1")))
        self.assertTrue(result["saved"])
        self.assertIs(self.manager.settled["r1"], True)
        schema = StructuredTool.from_function(tools["restore_agent"]).tool_call_schema.model_json_schema()
        self.assertNotIn("runtime", schema["properties"])


class SameReply(unittest.TestCase):
    def setUp(self):
        saved = delegation.NEW_AGENT_WAIT, delegation.NEW_AGENT_POLL
        delegation.NEW_AGENT_WAIT, delegation.NEW_AGENT_POLL = 2.0, 0.02
        self.addCleanup(lambda: (setattr(delegation, "NEW_AGENT_WAIT", saved[0]),
                                 setattr(delegation, "NEW_AGENT_POLL", saved[1])))
        self.factory, self.settled = Factory({"helper"}), {}
        self.middleware = NewAgentDelegation(set(), lambda: self.factory, self.settled.get)

    def later(self, names=("helper", "sweeper"), saved=True):
        def done():
            self.factory.names = frozenset(names)
            self.settled["s0"] = saved
        timer = threading.Timer(0.1, done)
        timer.start()
        self.addCleanup(timer.cancel)

    def run_both(self, request):
        """(sync result, async result) of the task call; "handled" when it went on to ``task``."""
        async def handler(_):
            return "handled"

        def arm():
            self.factory.names, delay = frozenset({"helper"}), None
            self.settled.clear()
            return delay
        results = []
        for is_async in (False, True):
            arm()
            self.arm()
            if is_async:
                result = asyncio.run(self.middleware.awrap_tool_call(request, handler))
            else:
                result = self.middleware.wrap_tool_call(request, lambda _: "handled")
            results.append(getattr(result, "content", result))
        return results

    def test_restore_is_a_creating_call(self):
        self.arm = self.later
        request = same_reply(("restore_agent", {"name": "sweeper", "version": 1}))
        self.assertEqual(self.run_both(request), ["done", "done"])

    def test_marketplace_restore_does_not_count(self):
        self.arm = lambda: None
        request = same_reply(("restore_agent", {"name": "sweeper", "version": 1, "scope": "marketplace"}))
        self.assertEqual(self.run_both(request), ["handled", "handled"])

    def test_an_import_under_another_file_name_is_waited_for(self):
        self.arm = self.later
        request = same_reply(("import_agent", {"path": "/agents/sweeper-v2.md"}))
        self.assertEqual(self.run_both(request), ["done", "done"])

    def test_an_import_of_another_agent_goes_on_to_task(self):
        self.arm = lambda: self.later(names=("helper", "critic"))
        request = same_reply(("import_agent", {"path": "/agents/critic.md"}))
        self.assertEqual(self.run_both(request), ["handled", "handled"])

    def test_an_import_that_never_settles_goes_on_to_task(self):
        delegation.NEW_AGENT_WAIT = 0.1
        self.arm = lambda: None
        request = same_reply(("import_agent", {"path": "/agents/critic.md"}))
        self.assertEqual(self.run_both(request), ["handled", "handled"])


if __name__ == "__main__":
    unittest.main()
