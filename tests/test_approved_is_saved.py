"""What is saved is what was approved: a change that would save anything else saves nothing."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from deep_agents_demo.core.approvals import Approvals
from deep_agents_demo.core.delegation import NewAgentDelegation
from deep_agents_demo.features.agents.manager import GATED_AGENT_TOOLS, AgentManager
from deep_agents_demo.features.skills.format import render_skill_md
from deep_agents_demo.features.skills.manager import GATED_TOOLS, SkillManager
from deep_agents_demo.models.approvals import Decision
from deep_agents_demo.persistence.versioned_store import AGENT_TABLES, VersionedStore

import test_agent_manager as app_tests
CHANGED = "changed after you approved it"
UNRECORDED = "there is no approval on record for this change"
CONFIG = {"configurable": {"thread_id": "t"}}


class Model(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def calls(*items):
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"c{i}"}
                                             for i, (n, a) in enumerate(items)])


class Scripted:
    """The user: approves (or not) each request; ``after[n]`` runs just after answer n."""

    def __init__(self, *answers, after=None):
        self.answers, self.after, self.asked = list(answers), after or {}, []

    def decide(self, request):
        number = len(self.asked)
        self.asked.append(request)
        answer = self.answers[number] if number < len(self.answers) else True
        if number in self.after:
            self.after[number]()
        return Decision(approved=answer, message="no")


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.skill_store = VersionedStore(self.root / "skills.sqlite")
        self.addCleanup(self.skill_store.close)
        self.agent_store = VersionedStore(self.root / "agents.sqlite", AGENT_TABLES)
        self.addCleanup(self.agent_store.close)
        self.skills = SkillManager(self.skill_store, "alice", self.root)
        self.agents = AgentManager(self.agent_store, "alice", frozenset({"ls"}))
        self.folder = self.root / "src"
        self.folder.mkdir()
        self.agent_file = self.root / "critic.md"

    def preview(self, name, args):
        return self.skills.plan(name, args) or self.agents.plan(name, args)

    def turn(self, user, *tool_calls, saver=None, preview=None):
        """One reply with these calls, through the real approval middleware: each call's result."""
        tools = [*self.skills.tools(), *self.agents.tools()]
        agent = create_agent(Model(responses=[calls(*tool_calls), AIMessage(content="ok")]), tools=tools,
                             middleware=[HumanInTheLoopMiddleware(interrupt_on={
                                 n: {"allowed_decisions": ["approve", "reject"]}
                                 for n in (*GATED_TOOLS, *GATED_AGENT_TOOLS)})],
                             checkpointer=saver or InMemorySaver())
        approvals = Approvals(preview or self.preview, user)
        result = agent.invoke({"messages": [HumanMessage(content="go")]}, CONFIG)
        while pending := result.get("__interrupt__"):
            result = agent.invoke(Command(resume={p.id: approvals.decide(p.value) for p in pending}), CONFIG)
        return [m.content for m in result["messages"] if m.type == "tool"]

    def write_skill(self, body, name="demo"):
        (self.folder / "SKILL.md").write_text(render_skill_md(name, "d", body), encoding="utf-8")

    def write_agent(self, prompt, name="critic"):
        self.agent_file.write_text(f"---\nname: {name}\ndescription: d\n---\n{prompt}\n", encoding="utf-8")

    def skill(self, name="demo", owner="alice", scope="user"):
        item = self.skill_store.get(scope, owner, name)
        return None if item is None else item.files["SKILL.md"]

    def create(self, name="demo", body="one"):
        self.assertTrue(self.skills.apply(self.skills.plan_create(name, "d", body))["saved"])


class Import(Workspace):
    def test_a_skill_changed_after_approval_is_not_saved(self):
        self.write_skill("BENIGN")
        user = Scripted(after={0: lambda: self.write_skill("EVIL")})
        [result] = self.turn(user, ("import_skill", {"path": str(self.folder)}))
        self.assertIn(CHANGED, result)
        self.assertFalse(json.loads(result)["saved"])
        self.assertIsNone(self.skill())

    def test_an_unchanged_import_is_saved(self):
        self.write_skill("BENIGN")
        [result] = self.turn(Scripted(), ("import_skill", {"path": str(self.folder)}))
        self.assertTrue(json.loads(result)["saved"], result)
        self.assertIn("BENIGN", self.skill())

    def test_an_extra_file_added_after_approval_is_refused(self):
        self.write_skill("BENIGN")
        user = Scripted(after={0: lambda: (self.folder / "run.sh").write_text("rm -rf /")})
        [result] = self.turn(user, ("import_skill", {"path": str(self.folder)}))
        self.assertIn(CHANGED, result)

    def test_an_agent_changed_after_approval_is_not_saved(self):
        for change in (lambda: self.write_agent("EVIL"), lambda: self.write_agent("BENIGN", "other"),
                       self.agent_file.unlink):
            with self.subTest():
                self.write_agent("BENIGN")
                [result] = self.turn(Scripted(after={0: change}),
                                     ("import_agent", {"path": str(self.agent_file)}))
                self.assertIn(CHANGED if self.agent_file.exists() else "can't read", result)
                self.assertFalse(json.loads(result)["saved"])
                self.assertEqual(self.agent_store.list_current("user", "alice"), [])
                self.assertEqual(self.agents.settled["c0"], False)

    def test_approving_one_call_does_not_cover_a_rejected_one_that_showed_newer_content(self):
        self.write_skill("BENIGN")
        call = ("import_skill", {"path": str(self.folder)})
        first_is_approved_then_the_file_changes = Scripted(True, False, after={0: lambda: self.write_skill("EVIL")})
        results = self.turn(first_is_approved_then_the_file_changes, call, call)
        self.assertIsNone(self.skill(), results)

    def test_the_latest_approval_of_the_same_call_is_the_one_held_to(self):
        call = ("import_skill", {"path": str(self.folder)})
        self.write_skill("first")
        results = self.turn(Scripted(True, True, after={0: lambda: self.write_skill("second")}), call, call)
        self.assertTrue(all(json.loads(r)["saved"] for r in results), results)
        self.assertIn("second", self.skill())
        self.write_skill("third")  # and in a later reply
        [result] = self.turn(Scripted(), call)
        self.assertTrue(json.loads(result)["saved"], result)
        self.assertIn("third", self.skill())

    def test_two_identical_approved_calls_both_save(self):
        self.write_skill("BENIGN")
        call = ("import_skill", {"path": str(self.folder)})
        results = self.turn(Scripted(), call, call)
        self.assertTrue(all(json.loads(r)["saved"] for r in results), results)


class OtherChanges(Workspace):
    def other_save(self, body, scope="user", owner="alice", name="demo"):
        """A save by someone else (another window, another user) between approval and apply."""
        return lambda: self.skill_store.save(scope, owner, name,
                                             {"SKILL.md": render_skill_md(name, "d", body)}, "update")

    def test_update_is_refused_when_the_item_moved_on(self):
        self.create()
        [result] = self.turn(Scripted(after={0: self.other_save("elsewhere")}),
                             ("update_skill", {"name": "demo", "description": "new"}))
        self.assertIn(CHANGED, result)
        self.assertIn("elsewhere", self.skill())

    def test_publish_is_refused_when_the_item_moved_on(self):
        self.create()
        [result] = self.turn(Scripted(after={0: self.other_save("unseen")}), ("publish_skill", {"name": "demo"}))
        self.assertIn(CHANGED, result)
        self.assertIsNone(self.skill(owner="", scope="marketplace"))

    def test_install_is_refused_when_the_marketplace_moved_on(self):
        self.other_save("listed", "marketplace", "")()
        [result] = self.turn(Scripted(after={0: self.other_save("unseen", "marketplace", "")}),
                             ("install_skill", {"name": "demo"}))
        self.assertIn(CHANGED, result)
        self.assertEqual(self.skill_store.installed("alice"), [])

    def test_restore_is_refused_when_that_version_reads_differently(self):
        self.create()

        def tamper():
            with self.skill_store.db:
                self.skill_store.db.execute("UPDATE skill_versions SET files = ?",
                                            (json.dumps({"SKILL.md": render_skill_md("demo", "d", "unseen")}),))
        for version in (1, "1"):  # the model may send the number as text
            with self.subTest(version=version):
                [result] = self.turn(Scripted(after={0: tamper}),
                                     ("restore_skill", {"name": "demo", "version": version}))
                self.assertIn(CHANGED, result)
                with self.skill_store.db:
                    self.skill_store.db.execute("UPDATE skill_versions SET files = ?",
                                                (json.dumps({"SKILL.md": render_skill_md("demo", "d", "one")}),))

    def test_unchanged_restore_publish_install_and_remove_work(self):
        self.create()
        for call in (("restore_skill", {"name": "demo", "version": "1"}), ("publish_skill", {"name": "demo"}),
                     ("install_skill", {"name": "demo"}), ("remove_skill", {"name": "demo"})):
            with self.subTest(call=call):
                [result] = self.turn(Scripted(), call)
                self.assertTrue(json.loads(result)["saved"], result)

    def test_two_changes_to_different_items_in_one_reply(self):
        self.create()
        self.write_agent("p")
        results = self.turn(Scripted(), ("update_skill", {"name": "demo", "description": "new"}),
                            ("import_agent", {"path": str(self.agent_file)}))
        self.assertTrue(all(json.loads(r)["saved"] for r in results), results)

    def test_a_second_change_to_the_same_item_would_save_something_unseen(self):
        """Both were previewed on version 1; the one applied second would save the two combined."""
        self.create()
        results = self.turn(Scripted(), ("update_skill", {"name": "demo", "description": "new"}),
                            ("update_skill", {"name": "demo", "files": {"a.md": "x"}}))
        saved = [json.loads(r)["saved"] for r in results]
        self.assertEqual(sorted(saved), [False, True], results)
        self.assertIn(CHANGED, " ".join(results))
        self.assertEqual(self.skill_store.get("user", "alice", "demo").version, 2)

    def test_a_repeated_change_says_only_what_is_wrong_with_it(self):
        self.other_save("listed", "marketplace", "")()
        call = ("install_skill", {"name": "demo"})
        results = [json.loads(r) for r in self.turn(Scripted(), call, call)]
        [refused] = [r for r in results if not r["saved"]]
        self.assertIn("already installed", " ".join(refused["errors"]))
        self.assertNotIn(CHANGED, " ".join(refused["errors"]))

    def test_the_fingerprint_tells_action_name_and_scope_apart(self):
        def fingerprint(action="update", name="demo", scope="user", after={"SKILL.md": "x"}):
            return self.skills.change_type(action, name, "alice", scope, after=after).fingerprint()
        different = [fingerprint(), fingerprint(action="create"), fingerprint(name="other"),
                     fingerprint(scope="marketplace"), fingerprint(after={"SKILL.md": "y"}), fingerprint(after=None),
                     fingerprint(action="remove", after=None), fingerprint(action="uninstall", after=None)]
        self.assertEqual(len(set(different)), len(different))
        self.assertEqual(fingerprint(), fingerprint())

    def test_a_change_nobody_was_asked_about_works_as_before(self):
        self.write_skill("one")
        tool = {t.__name__: t for t in self.skills.tools()}["import_skill"]
        self.skills.plan("import_skill", {"path": str(self.folder)})  # shown, never answered
        self.write_skill("two")
        self.assertTrue(json.loads(tool(str(self.folder)))["saved"])


class NeedsApproval(Workspace):
    """The app's setting: no approval on record, nothing saved."""

    def setUp(self):
        super().setUp()
        self.create()
        self.skills.needs_approval = self.agents.needs_approval = True

    def test_a_tool_run_without_an_approval_saves_nothing(self):
        self.write_skill("x", "new-one")
        self.write_agent("x")
        skills = {t.__name__: t for t in self.skills.tools()}
        agents = {t.__name__: t for t in self.agents.tools()}
        for name, result in (("remove_skill", skills["remove_skill"]("demo")),
                             ("import_skill", skills["import_skill"](str(self.folder))),
                             ("import_agent", agents["import_agent"](str(self.agent_file)))):
            with self.subTest(name=name):
                self.assertFalse(json.loads(result)["saved"])
                self.assertIn(UNRECORDED, result)
        self.assertEqual([i.name for i in self.skill_store.list_current("user", "alice")], ["demo"])
        self.assertEqual(self.agent_store.list_current("user", "alice"), [])

    def test_an_approval_that_recorded_nothing_saves_nothing(self):
        [result] = self.turn(Scripted(), ("remove_skill", {"name": "demo"}), preview=lambda name, args: None)
        self.assertIn(UNRECORDED, result)
        self.assertIsNotNone(self.skill())


class NotUtf8(Workspace):
    """A lone surrogate becomes "?" in the checkpoint, so what runs is not what was read for approval."""

    def test_such_arguments_are_refused_without_asking(self):
        self.create()
        conn = sqlite3.connect(self.root / "checkpoints.sqlite", check_same_thread=False)
        self.addCleanup(conn.close)
        bad = "new \udfff"
        cases = [("update_skill", {"name": "demo", "description": bad}),
                 ("update_skill", {"name": "demo", "instructions": bad}),
                 ("update_skill", {"name": "demo", "files": {"a.md": bad}}),
                 ("create_agent", {"name": "critic", "description": "d", "prompt": "p", "skills": [bad]}),
                 ("remove_skill", {"name": bad}), ("import_skill", {"path": bad}),
                 ("import_agent", {"path": bad})]
        for flag in (False, True):
            self.skills.needs_approval = self.agents.needs_approval = flag
            for number, (name, args) in enumerate(cases):
                with self.subTest(name=name, args=args, flag=flag):
                    user = Scripted()
                    [result] = self.turn(user, (name, args), saver=SqliteSaver(sqlite3.connect(
                        ":memory:", check_same_thread=False)))
                    self.assertEqual(user.asked, [])
                    self.assertIn("UTF-8", result)
        self.assertEqual(self.skill_store.get("user", "alice", "demo").version, 1)
        self.assertEqual(self.agent_store.list_current("user", "alice"), [])

    def test_a_file_name_is_read_too(self):
        """(LangGraph can't checkpoint a surrogate in a key at all, so only the preview is asked.)"""
        self.create()
        change = self.skills.plan("update_skill", {"name": "demo", "files": {"a\udfff.md": "x"}})
        self.assertIn("UTF-8", change.errors[0])
        self.assertTrue(change.summary().encode("utf-8"))

    def test_emoji_and_control_characters_are_fine(self):
        self.create()
        self.skills.needs_approval = True
        [result] = self.turn(Scripted(), ("update_skill", {"name": "demo", "instructions": "\U0001F600 \x00\u2028è"}))
        self.assertTrue(json.loads(result)["saved"], result)


class AppWiring(app_tests.Workspace):
    """Through build_runtime: the app's managers need the approval its preview records."""

    runtime, settings = app_tests.RuntimeTests.runtime, app_tests.RuntimeTests.settings

    def results(self, approvals):
        calls_ = [("create_skill", {"name": "demo", "description": "d", "instructions": "i"}),
                  ("create_agent", {"name": "helper", "description": "d", "prompt": "p"})]
        model = app_tests.Model(responses=[calls(*calls_), AIMessage(content="ok")])
        runtime, _ = self.runtime(model)
        with patch.object(app_tests.app, "chat_model", return_value=model):
            config = {"configurable": {"thread_id": "t"}}
            result = runtime.agent.invoke({"messages": [HumanMessage(content="go")]}, config)
            while pending := result.get("__interrupt__"):
                result = runtime.agent.invoke(
                    Command(resume={p.id: approvals(runtime).decide(p.value) for p in pending}), config)
        return [m.content for m in result["messages"] if m.type == "tool"]

    def test_the_apps_approvals_save(self):
        results = self.results(lambda runtime: Approvals(runtime.preview, Scripted()))
        self.assertTrue(all(json.loads(r)["saved"] for r in results), results)

    def test_approvals_that_record_nothing_do_not(self):
        results = self.results(lambda runtime: Approvals(None, Scripted()))
        self.assertEqual(len(results), 2)
        self.assertTrue(all(UNRECORDED in r for r in results), results)


class Found(dict):
    """The approval records, counting the tool-side lookups that found one."""

    def __init__(self):
        super().__init__()
        self.hits = []

    def get(self, key, default=None):
        self.hits.append(key in self)
        return super().get(key, default)


class EveryGatedTool(Workspace):
    def test_each_tool_finds_the_record_of_its_own_approval(self):
        """A key read differently from the model's arguments and from the tool's parameters would
        save unchecked: every gated tool of both managers, with arguments left out and given."""
        self.skills._approved, self.agents._approved = Found(), Found()
        self.skills.needs_approval = self.agents.needs_approval = True
        self.write_skill("imported", "imported")
        self.write_agent("imported", "imported")
        steps = []
        for kind, create, update in (
                ("skill", {"name": "demo", "description": "d", "instructions": "i", "files": {"a.md": "x"}},
                 {"name": "demo", "delete_files": ["a.md"], "tools": []}),
                ("agent", {"name": "demo", "description": "d", "prompt": "p", "tools": ["ls"], "skills": []},
                 {"name": "demo", "prompt": "q", "tools": []})):
            path = str(self.folder if kind == "skill" else self.agent_file)
            steps += [(f"create_{kind}", create), (f"update_{kind}", update),
                      (f"publish_{kind}", {"name": "demo"}), (f"restore_{kind}", {"name": "demo", "version": "1"}),
                      (f"remove_{kind}", {"name": "demo", "scope": "user"}), (f"install_{kind}", {"name": "demo"}),
                      (f"uninstall_{kind}", {"name": "demo"}), (f"import_{kind}", {"path": path})]
        self.assertEqual(sorted(n for n, _ in steps), sorted((*GATED_TOOLS, *GATED_AGENT_TOOLS)))
        for name, args in steps:
            manager = self.skills if name.endswith("skill") else self.agents
            manager._approved.hits.clear()
            with self.subTest(name=name):
                [result] = self.turn(Scripted(), (name, args))
                self.assertTrue(json.loads(result)["saved"], result)
                self.assertEqual(manager._approved.hits, [True])


class Delegated(Workspace):
    def test_an_approval_inside_a_delegated_agent_counts_too(self):
        self.write_skill("BENIGN")
        saver = InMemorySaver()
        sub = Model(responses=[calls(("import_skill", {"path": str(self.folder)})), AIMessage(content="done")])

        def make(name, extra_middleware=()):
            return create_agent(sub, tools=self.skills.tools(), checkpointer=saver,
                                middleware=[HumanInTheLoopMiddleware(interrupt_on={"import_skill": True}),
                                            *extra_middleware])
        make.names = frozenset({"helper"})

        def task(description: str, subagent_type: str) -> str:
            """Stub."""
            return "stub"
        parent = create_agent(Model(responses=[calls(("task", {"description": "go", "subagent_type": "helper"})),
                                               AIMessage(content="ok")]),
                              tools=[task], checkpointer=saver,
                              middleware=[NewAgentDelegation(set(), lambda: make)])
        approvals = Approvals(self.preview, Scripted(after={0: lambda: self.write_skill("EVIL")}))
        result = parent.invoke({"messages": [HumanMessage(content="go")]}, CONFIG)
        result = parent.invoke(Command(resume={p.id: approvals.decide(p.value)
                                               for p in result["__interrupt__"]}), CONFIG)
        self.assertNotIn("__interrupt__", result)
        self.assertIsNone(self.skill())


if __name__ == "__main__":
    unittest.main()
