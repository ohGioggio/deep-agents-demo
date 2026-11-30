"""Agents written through the chat: versioned store, planning and approval, marketplace."""
import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from recording_ui import Approver

from deep_agents_demo.config import ChatSettings, MemorySettings, Paths, Settings
from deep_agents_demo.core.assembly import build_agent
from deep_agents_demo.features.agents.files import parse_agent_md
from deep_agents_demo.features.agents.manager import AGENT_FILE, AgentManager
from deep_agents_demo.features.agents.registry import AgentRegistry
from deep_agents_demo.persistence.versioned_store import AGENT_TABLES, VersionedStore
from deep_agents_demo.startup import runtime as app
from deep_agents_demo.startup.workspace import prepare_workspace
from deep_agents_demo.ui.cli.repl import stream_turn


class Workspace(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)


class StoreTests(Workspace):
    def test_agent_tables_are_separate(self):
        path = self.root / "data.sqlite"
        skills, agents = VersionedStore(path), VersionedStore(path, AGENT_TABLES)
        self.addCleanup(skills.close)
        self.addCleanup(agents.close)
        skills.save("user", "alice", "x", {"SKILL.md": "skill"}, "create")
        agents.save("user", "alice", "x", {"agent.md": "agent v1"}, "create")
        agents.save("user", "alice", "x", {"agent.md": "agent v2"}, "update")
        self.assertEqual(skills.get("user", "alice", "x").files, {"SKILL.md": "skill"})
        self.assertEqual(agents.get("user", "alice", "x").files, {"agent.md": "agent v2"})
        self.assertEqual(len(skills.history("user", "alice", "x")), 1)
        self.assertEqual(len(agents.history("user", "alice", "x")), 2)


KNOWN = frozenset({"ls", "read_file", "write_file", "edit_file", "glob", "grep", "execute",
                   "write_todos", "task", "search_assets"})


class ManagerTests(Workspace):
    def setUp(self):
        super().setUp()
        self.store = VersionedStore(self.root / "agents.sqlite", AGENT_TABLES)
        self.addCleanup(self.store.close)
        self.manager = AgentManager(self.store, "alice", KNOWN)

    def create(self, name="critic", **kwargs):
        change = self.manager.plan_create(name, "Finds weaknesses.", "You are a critic.", **kwargs)
        self.assertEqual(change.errors, [])
        self.manager.apply(change)
        return change

    def test_the_note_says_a_new_agent_is_usable_at_once_and_an_update_waits(self):
        created = self.manager.apply(self.manager.plan_create("critic", "Finds weaknesses.", "You are a critic."))
        self.assertIn("at once", created["note"])
        updated = self.manager.apply(self.manager.plan_update("critic", prompt="You are harsher."))
        self.assertIn("existing agent apply from the user's next message", updated["note"])
        self.assertNotIn("at once", updated["note"])

    def test_restoring_a_removed_agent_is_usable_at_once(self):
        self.manager.apply(self.manager.plan_create("critic", "Finds weaknesses.", "You are a critic."))
        self.manager.apply(self.manager.plan_remove("critic"))
        restored = self.manager.apply(self.manager.plan_restore("critic", 1))
        self.assertTrue(restored["saved"], restored)
        self.assertIn("at once", restored["note"])

    def test_create_renders_a_claude_code_file(self):
        change = self.manager.plan_create("critic", "Finds weaknesses.", "You are a critic.",
                                          tools=["Read", "grep"])
        self.assertEqual(change.errors, [])
        agent, _ = parse_agent_md(change.after[AGENT_FILE], "t", KNOWN)
        self.assertEqual(agent.tools, ("read_file", "grep"))
        self.assertTrue(change.summary().startswith("Agent change requested: CREATE 'critic'"))
        self.assertIn("Tools it uses: read_file, grep", change.summary())

    def test_unknown_tool_is_an_error(self):
        change = self.manager.plan_create("critic", "d", "p", tools=["make_coffee"])
        self.assertTrue(any("make_coffee" in e for e in change.errors), change.errors)

    def test_credentials_are_errors_and_wording_a_warning(self):
        leaked = self.manager.plan_create("critic", "d", "Use key sk-" + "a" * 40)
        self.assertTrue(leaked.errors)
        worded = self.manager.plan_create("critic", "d", "The token is rotated every 90 days.")
        self.assertEqual(worded.errors, [])
        self.assertTrue(worded.warnings)

    def test_update_changes_only_given_fields(self):
        self.create(tools=["read_file"])
        change = self.manager.plan_update("critic", model="nvidia/other")
        changed = [l for l in change.diff().splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---")]
        self.assertEqual(sorted(changed), ["+model: nvidia/other"])
        self.manager.apply(change)
        cleared = self.manager.plan_update("critic", tools=[])
        self.assertNotIn("tools:", cleared.after[AGENT_FILE])

    def test_remove_and_restore_add_versions(self):
        self.create()
        v1 = self.store.get("user", "alice", "critic").files[AGENT_FILE]
        self.manager.apply(self.manager.plan_update("critic", description="Sharper."))
        self.manager.apply(self.manager.plan_remove("critic"))
        self.manager.apply(self.manager.plan_restore("critic", 1))
        self.assertEqual([v.action for v in self.store.history("user", "alice", "critic")],
                         ["create", "update", "remove", "restore"])
        self.assertEqual(self.store.get("user", "alice", "critic").files[AGENT_FILE], v1)

    def test_import_one_file_and_refuse_a_folder(self):
        folder = self.root / "claude-agents"
        folder.mkdir()
        (folder / "reviewer2.md").write_text(
            "---\nname: reviewer2\ndescription: Reviews.\nmodel: sonnet\n---\nReview.", encoding="utf-8")
        change = self.manager.plan_import(str(folder / "reviewer2.md"))
        self.assertEqual((change.errors, change.name), ([], "reviewer2"))
        self.assertTrue(any("sonnet" in w for w in change.warnings), change.warnings)
        refused = self.manager.plan_import(str(folder))
        self.assertTrue(any("reviewer2.md" in e and "one at a time" in e for e in refused.errors), refused.errors)

    def test_imported_windows_file_shows_its_tools_and_can_be_updated(self):
        """Review finding: a BOM or blank first line broke the summary and later updates."""
        path = self.root / "win.md"
        path.write_text("﻿\n---\r\nname: win\r\ndescription: From Windows.\r\ntools: Read\r\n---\r\nHi.\r\n",
                        encoding="utf-8")
        change = self.manager.plan_import(str(path))
        self.assertEqual(change.errors, [])
        self.assertIn("Tools it uses: read_file", change.summary())
        self.manager.apply(change)
        update = self.manager.plan_update("win", description="Still from Windows.")
        self.assertEqual(update.errors, [])

    def test_agents_that_no_longer_load_are_reported(self):
        """Review finding: an agent whose tools disappear vanished without a word."""
        self.create(name="finder", tools=["search_assets"])
        later = AgentManager(self.store, "alice", KNOWN - {"search_assets"})
        _installed, own, notes = later.definitions()
        self.assertEqual(own, [])
        self.assertTrue(any("finder" in n for n in notes), notes)

    def test_skills_and_tools_must_be_lists(self):
        for kwargs in ({"skills": "scene-planning"}, {"tools": "read_file"}):
            with self.subTest(**kwargs):
                change = self.manager.plan_create("critic", "d", "p", **kwargs)
                self.assertTrue(any("list" in e for e in change.errors), change.errors)

    def test_summary_translates_tools_and_shows_read_only(self):
        path = self.root / "a.md"
        path.write_text("---\nname: a\ndescription: d\ntools: Read, Bash\ndisallowedTools: Bash\n---\nx",
                        encoding="utf-8")
        self.assertIn("Tools it uses: read_file, execute (except execute)", self.manager.plan_import(str(path)).summary())
        path.write_text("---\nname: a\ndescription: d\npermissionMode: plan\n---\nx", encoding="utf-8")
        self.assertIn("Tools it uses: read-only (ls, read_file, grep, glob, write_todos)",
                      self.manager.plan_import(str(path)).summary())

    def test_import_checks_size_before_reading(self):
        path = self.root / "big.md"
        path.write_text("---\nname: big\ndescription: d\n---\n" + "x" * 100_001, encoding="utf-8")
        self.assertTrue(any("100000" in e for e in self.manager.plan_import(str(path)).errors))

    def test_import_of_a_huge_folder_stops_counting(self):
        folder = self.root / "many"
        for i in range(30):
            (folder / f"d{i}").mkdir(parents=True)
            (folder / f"d{i}" / f"a{i}.md").write_text("x", encoding="utf-8")
        error = self.manager.plan_import(str(folder)).errors[0]
        self.assertIn("...", error)
        self.assertEqual(error.count(".md"), 20)

    def test_overview_speaks_of_agents(self):
        self.create()
        store_bob = AgentManager(self.store, "bob", KNOWN)
        self.manager.apply(self.manager.plan_publish("critic"))
        self.manager.apply(self.manager.plan_install("critic"))
        note = next(r for r in self.manager.overview() if r["source"] == "marketplace (installed)")["note"]
        self.assertEqual(note, "overridden by your own agent with the same name")
        self.assertIsNone(store_bob.sync_folder())

    def test_apply_marks_changed_and_rejected_does_not(self):
        bad = self.manager.plan_create("critic", "d", "p", tools=["make_coffee"])
        self.assertFalse(self.manager.apply(bad)["saved"])
        self.assertFalse(self.manager.changed)
        self.create()
        self.assertTrue(self.manager.changed)

    def tool_map(self):
        return {tool.__name__: tool for tool in self.manager.tools()}

    def test_a_refused_create_settles_its_call_false_and_a_saved_one_true(self):
        tools = self.tool_map()
        refused = json.loads(tools["create_agent"]("critic", "d", "p", tools=["make_coffee"],
                                                   runtime=SimpleNamespace(tool_call_id="c1")))
        self.assertFalse(refused["saved"])
        self.assertIs(self.manager.settled["c1"], False)
        saved = json.loads(tools["create_agent"]("critic", "d", "p", runtime=SimpleNamespace(tool_call_id="c2")))
        self.assertTrue(saved["saved"])
        self.assertIs(self.manager.settled["c2"], True)
        self.assertIs(self.manager.settled["c1"], False)

    def test_a_create_whose_plan_raises_settles_false_and_still_raises(self):
        tools = self.tool_map()
        with patch.object(self.manager, "plan_create", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                tools["create_agent"]("critic", "d", "p", runtime=SimpleNamespace(tool_call_id="c1"))
        self.assertIs(self.manager.settled["c1"], False)

    def test_an_apply_that_raises_settles_false_and_still_raises(self):
        tools = self.tool_map()
        with patch.object(self.manager, "_apply", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                tools["install_agent"]("critic", runtime=SimpleNamespace(tool_call_id="c1"))
        self.assertIs(self.manager.settled["c1"], False)

    def test_install_and_import_settle_their_calls_too(self):
        tools = self.tool_map()
        tools["install_agent"]("nothing", runtime=SimpleNamespace(tool_call_id="i1"))
        tools["import_agent"](str(self.root / "missing.md"), runtime=SimpleNamespace(tool_call_id="i2"))
        self.assertEqual((self.manager.settled["i1"], self.manager.settled["i2"]), (False, False))

    def test_nothing_is_recorded_without_a_runtime(self):
        tools = self.tool_map()
        tools["create_agent"]("critic", "d", "p", tools=["make_coffee"])
        with patch.object(self.manager, "plan_create", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                tools["create_agent"]("critic", "d", "p")
        self.assertEqual(self.manager.settled, {})

    def test_the_runtime_is_hidden_from_the_models_schema(self):
        from langchain_core.tools import StructuredTool
        for name in ("create_agent", "install_agent", "import_agent"):
            tool = StructuredTool.from_function(self.tool_map()[name])
            self.assertNotIn("runtime", tool.tool_call_schema.model_json_schema()["properties"], name)

    def test_definitions_give_the_users_agents(self):
        self.create()
        installed, own, notes = self.manager.definitions()
        self.assertEqual((installed, notes), ([], []))
        self.assertEqual((own[0].name, own[0].source), ("critic", "yours"))


class MarketplaceTests(Workspace):
    def setUp(self):
        super().setUp()
        self.store = VersionedStore(self.root / "agents.sqlite", AGENT_TABLES)
        self.addCleanup(self.store.close)
        self.alice = AgentManager(self.store, "alice", KNOWN)
        self.bob = AgentManager(self.store, "bob", KNOWN)
        self.alice.apply(self.alice.plan_create("critic", "Finds weaknesses.", "You are a critic."))
        self.alice.apply(self.alice.plan_publish("critic"))

    def test_publish_install_follow_latest(self):
        self.bob.apply(self.bob.plan_install("critic"))
        installed, own, _ = self.bob.definitions()
        self.assertEqual(([a.name for a in installed], own), (["critic"], []))
        self.assertEqual(installed[0].source, "marketplace")
        self.alice.apply(self.alice.plan_update("critic", description="Sharper critic."))
        self.alice.apply(self.alice.plan_publish("critic"))
        self.assertEqual(self.bob.definitions()[0][0].description, "Sharper critic.")

    def test_install_is_refused_twice_and_for_unknown_names(self):
        self.bob.apply(self.bob.plan_install("critic"))
        self.assertIn("already installed", self.bob.plan_install("critic").errors[0])
        unknown = self.bob.plan_install("nope").errors[0]
        self.assertIn("no agent named 'nope'", unknown)
        self.assertIn("browse_agents", unknown)

    def test_removed_from_marketplace(self):
        self.bob.apply(self.bob.plan_install("critic"))
        self.alice.apply(self.alice.plan_remove("critic", scope="marketplace"))
        installed, _own, notes = self.bob.definitions()
        self.assertEqual(installed, [])
        self.assertTrue(any("removed from the marketplace" in n for n in notes), notes)
        row = next(r for r in self.bob.overview() if r["name"] == "critic")
        self.assertIn("removed from the marketplace", row["note"])

    def test_list_agents_reports_removed_marketplace_agents(self):
        """Review finding: in the app list_agents uses the registry, which had no such note."""
        self.bob.apply(self.bob.plan_install("critic"))
        self.alice.apply(self.alice.plan_remove("critic", scope="marketplace"))
        installed, own, _ = self.bob.definitions()
        self.bob.registry = AgentRegistry.load([], KNOWN, installed=installed, own=own)
        list_agents = {tool.__name__: tool for tool in self.bob.tools()}["list_agents"]
        self.assertIn("removed from the marketplace", list_agents())

    def test_uninstalling_a_removed_agent_shows_no_tools_line(self):
        self.bob.apply(self.bob.plan_install("critic"))
        self.alice.apply(self.alice.plan_remove("critic", scope="marketplace"))
        self.assertNotIn("Tools it uses", self.bob.plan_uninstall("critic").summary())

    def test_browse_filters_and_marks_installed(self):
        self.bob.apply(self.bob.plan_install("critic"))
        self.assertEqual([(r["name"], r["installed"]) for r in self.bob.browse("weak")], [("critic", True)])
        self.assertEqual(self.bob.browse("nothing-like-this"), [])
        self.assertEqual(self.bob.browse()[0]["description"], "Finds weaknesses.")


SEEN = []  # the messages of every model call


class Model(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        SEEN.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "id": call_id, "args": args}])


CREATE_HELPER = call("create_agent", {"name": "helper", "description": "Helps with files.",
                                      "prompt": "You help with files."}, "c1")


class ToolTests(Workspace):
    def setUp(self):
        super().setUp()
        self.store = VersionedStore(self.root / "agents.sqlite", AGENT_TABLES)
        self.addCleanup(self.store.close)
        self.manager = AgentManager(self.store, "alice", KNOWN)
        (self.root / "skills").mkdir()

    def run_turn(self, *responses, answers=(), interactive=True):
        model = Model(responses=[*responses, AIMessage(content="done")])
        backend = FilesystemBackend(root_dir=str(self.root), virtual_mode=True)
        agent = build_agent(model, InMemorySaver(), backend, [self.manager.feature()])
        replies = iter(answers)
        approver = Approver(self.manager.plan, ask=lambda _: next(replies), say=lambda *_: None,
                            interactive=interactive)
        with patch("builtins.print"):
            stream_turn(agent, "go", {"configurable": {"thread_id": "t"}}, approver=approver)

    def test_agent_tools_need_approval(self):
        self.run_turn(CREATE_HELPER, answers=["r", ""])
        self.assertIsNone(self.store.get("user", "alice", "helper"))
        self.run_turn(CREATE_HELPER, interactive=False)
        self.assertIsNone(self.store.get("user", "alice", "helper"))
        self.run_turn(CREATE_HELPER, answers=["a"])
        self.assertIsNotNone(self.store.get("user", "alice", "helper"))
        self.assertEqual(list(self.manager.settled.values()), [True])  # the real runtime gave the call id

    def test_prompt_routes_named_agents_to_themselves(self):
        """Live finding: right after creating 'tester', the model asked general-purpose to
        talk to it instead of delegating to tester."""
        self.assertIn("subagent_type is its name", self.manager.feature().prompt)

    def test_registry_precedence_with_database(self):
        folder = self.root / "agents"
        folder.mkdir()
        (folder / "critic.md").write_text("---\nname: critic\ndescription: From a file.\n---\nx", encoding="utf-8")
        self.manager.apply(self.manager.plan_create("critic", "Mine.", "You are a critic."))
        installed, own, _ = self.manager.definitions()
        registry = AgentRegistry.load([folder], KNOWN, installed=installed, own=own)
        self.assertEqual((registry.get("critic").source, registry.get("critic").description), ("yours", "Mine."))
        row = next(r for r in registry.overview() if r["name"] == "critic")
        self.assertEqual(row["overrides"], str(folder / "critic.md"))


class RuntimeTests(Workspace):
    def settings(self):
        return Settings(chat=ChatSettings(api_key="unused", model="unused", base_url=None),
                        memory=MemorySettings(enabled=False), rag_enabled=False,
                        paths=Paths(data=self.root / "data", workspace=self.root / "ws",
                                    checkpoints=self.root / "data" / "checkpoints.sqlite"))

    def runtime(self, model):
        from contextlib import ExitStack
        stack = ExitStack()
        self.addCleanup(stack.close)
        settings = self.settings()
        prepare_workspace(settings)
        with patch.object(app, "chat_model", return_value=model):
            return app.build_runtime(stack.enter_context(app.Resources.open(settings)), "alice"), settings

    def turn(self, runtime, answer="a"):
        with patch("builtins.print"), patch.object(app, "chat_model", return_value=self.model):
            stream_turn(runtime.agent, "go", {"configurable": {"thread_id": "t"}},
                        approver=Approver(runtime.preview, ask=lambda _: answer, say=lambda *_: None))
            return runtime.refresh()

    def test_new_agent_is_used_from_the_next_message(self):
        SEEN.clear()
        self.model = Model(responses=[CREATE_HELPER, AIMessage(content="created"),
                                      call("task", {"description": "go", "subagent_type": "helper"}, "t1"),
                                      AIMessage(content="sub done"), AIMessage(content="done")])
        runtime, _ = self.runtime(self.model)
        self.assertTrue(self.turn(runtime))
        self.assertIsNotNone(runtime.agents.get("helper"))
        self.turn(runtime)
        self.assertTrue(any(m and m[0].type == "system" and "You help with files." in str(m[0].content)
                            for m in SEEN), "the new agent ran")

    def test_a_failed_rebuild_keeps_the_old_agent(self):
        self.model = Model(responses=[CREATE_HELPER, AIMessage(content="ok")])
        runtime, _ = self.runtime(self.model)
        before = runtime.agent
        runtime.rebuild = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        said = []
        runtime.say = said.append
        self.assertFalse(self.turn(runtime))
        self.assertIs(runtime.agent, before)
        self.assertTrue(any("boom" in s for s in said), said)

    def test_rejected_change_does_not_rebuild(self):
        self.model = Model(responses=[CREATE_HELPER, AIMessage(content="ok")])
        runtime, _ = self.runtime(self.model)
        before = runtime.agent
        self.assertFalse(self.turn(runtime, answer="r"))
        self.assertIs(runtime.agent, before)

    def tool_result(self, runtime, call_id):
        messages = runtime.agent.get_state({"configurable": {"thread_id": "t"}}).values["messages"]
        return next(m.content for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == call_id)

    def test_task_runs_an_agent_made_in_the_same_message(self):
        self.model = Model(responses=[CREATE_HELPER,
                                      call("task", {"description": "go", "subagent_type": "helper"}, "t1"),
                                      AIMessage(content="helper says hi"), AIMessage(content="all done")])
        runtime, _ = self.runtime(self.model)
        self.turn(runtime)
        self.assertEqual(self.tool_result(runtime, "t1"), "helper says hi")

    def test_task_still_refuses_an_unknown_agent(self):
        self.model = Model(responses=[CREATE_HELPER,
                                      call("task", {"description": "go", "subagent_type": "nobody"}, "t1"),
                                      AIMessage(content="ok")])
        runtime, _ = self.runtime(self.model)
        self.turn(runtime)
        self.assertIn("does not exist", self.tool_result(runtime, "t1"))

    def test_list_agents_shows_an_agent_made_in_the_same_message(self):
        self.model = Model(responses=[CREATE_HELPER, call("list_agents", {}, "l1"), AIMessage(content="ok")])
        runtime, _ = self.runtime(self.model)
        self.turn(runtime)
        self.assertIn('"helper"', self.tool_result(runtime, "l1"))

    def test_parallel_refreshes_rebuild_once(self):
        from types import SimpleNamespace
        rebuilds = []

        def rebuild():
            rebuilds.append(1)
            time.sleep(0.2)  # the other callers arrive while this one is still rebuilding
            return "agent", "agents", "make"
        runtime = app.Runtime(agent=None, chats=SimpleNamespace(agent=None),
                              agent_manager=SimpleNamespace(changed=True), rebuild=rebuild)
        threads = [threading.Thread(target=runtime.refresh) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(rebuilds), 1)
        self.assertEqual(runtime.agent, "agent")

    def turn_answers(self, runtime, answers):
        """A turn whose approval prompts get ``answers`` in order (the list must be used up)."""
        answers = list(answers)
        config = {"configurable": {"thread_id": "t"}}
        with patch("builtins.print"), patch.object(app, "chat_model", return_value=self.model):
            stream_turn(runtime.agent, "go", config,
                        approver=Approver(runtime.preview, ask=lambda _: answers.pop(0), say=lambda *_: None))
        self.assertEqual(answers, [], "every approval was asked")

    def delegated_delete(self, answers):
        self.model = Model(responses=[CREATE_HELPER, call("task", {"description": "go", "subagent_type": "helper"}, "t1"),
                                      call("delete", {"file_path": "/memories/gone.md"}, "d1"),
                                      AIMessage(content="sub done"), AIMessage(content="all done")])
        runtime, settings = self.runtime(self.model)
        (settings.paths.workspace / "memories").mkdir(exist_ok=True)
        (settings.paths.workspace / "memories" / "gone.md").write_text("bye")
        self.turn_answers(runtime, ["a", *answers])
        return runtime, settings

    def test_an_approval_of_a_delegated_agent_is_asked_and_approve_runs_it(self):
        runtime, settings = self.delegated_delete(["a"])
        self.assertFalse((settings.paths.workspace / "memories" / "gone.md").exists())
        self.assertEqual(self.tool_result(runtime, "t1"), "sub done")

    def test_a_rejected_approval_of_a_delegated_agent_is_passed_through(self):
        runtime, settings = self.delegated_delete(["r", "no"])
        self.assertTrue((settings.paths.workspace / "memories" / "gone.md").exists())
        self.assertEqual(self.tool_result(runtime, "t1"), "sub done")


if __name__ == "__main__":
    unittest.main()
