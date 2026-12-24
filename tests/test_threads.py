"""Chat management: real SQLite checkpoints, the real agent graph, a fake model."""
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from deep_agents_demo.core.assembly import build_agent
from deep_agents_demo.core.turns import turn_input
from deep_agents_demo.persistence.chats import Chats, new_name, thread_id, valid_name
from deep_agents_demo.ui.cli.render import format_table
from deep_agents_demo.ui.cli.session import ChatSession


class ToolFreeFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class ChatsTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "workspace/skills").mkdir(parents=True)
        self.saver_cm = SqliteSaver.from_conn_string(str(root / "checkpoints.sqlite"))
        self.saver = self.saver_cm.__enter__()
        model = ToolFreeFakeModel(responses=[AIMessage(content=f"answer {i}") for i in range(20)])
        self.agent = build_agent(model, self.saver,
                                 FilesystemBackend(root_dir=str(root / "workspace"), virtual_mode=True))
        self.chats = Chats(self.saver, self.agent, "alice")

    def tearDown(self):
        self.saver_cm.__exit__(None, None, None)
        self.tmp.cleanup()

    def say(self, user, name, *prompts):
        for prompt in prompts:
            self.agent.invoke(turn_input(prompt), {"configurable": {"thread_id": thread_id(user, name)}})


class ChatFilesTests(ChatsTestCase):
    """A chat's delivered files go where the chat goes."""

    def setUp(self):
        super().setUp()
        from deep_agents_demo.persistence.outputs import OutputStore
        self.outputs = OutputStore(Path(self.tmp.name) / "outputs")
        self.chats = Chats(self.saver, self.agent, "alice", outputs=self.outputs)
        self.say("alice", "parks", "plan a park")
        self.outputs.save("alice", "parks", "plan.md", b"# Plan")

    def test_deleting_a_chat_removes_its_files(self):
        self.chats.delete("parks")
        self.assertFalse(self.outputs.folder("alice", "parks").exists())

    def test_renaming_a_chat_moves_its_files(self):
        self.chats.rename("parks", "gardens")
        self.assertEqual(self.outputs.read("alice", "gardens", "plan.md"), b"# Plan")
        self.assertFalse(self.outputs.folder("alice", "parks").exists())

    def test_rename_onto_existing_outputs_keeps_both(self):
        self.outputs.save("alice", "gardens", "old.md", b"# Old")  # left from a chat no longer saved
        with self.assertRaisesRegex(ValueError, "gardens"):
            self.chats.rename("parks", "gardens")
        self.assertTrue(self.chats.exists("parks"))
        self.assertEqual(self.outputs.read("alice", "parks", "plan.md"), b"# Plan")
        self.assertEqual(self.outputs.read("alice", "gardens", "old.md"), b"# Old")

    def test_files_command(self):
        said = []
        session = ChatSession(self.chats, "parks", say=said.append, outputs=self.outputs)
        session.handle("/files")
        self.assertTrue(any("plan.md" in line and "v1" in line for line in "\n".join(said).splitlines()), said)
        said.clear()
        ChatSession(self.chats, "roads", say=said.append, outputs=self.outputs).handle("/files")
        self.assertIn("No files delivered in this chat yet.", said[0])

    def test_files_diff_command(self):
        self.outputs.save("alice", "parks", "plan.md", b"# Plan\nnew\n")  # v2; setUp made v1
        said = []
        ChatSession(self.chats, "parks", say=said.append, outputs=self.outputs).handle("/files diff plan.md")
        text = "\n".join(said)
        self.assertIn("--- plan.md v1", text)
        self.assertIn("+++ plan.md v2", text)
        self.assertIn("+new", text)

    def test_files_diff_explicit_versions_and_errors(self):
        self.outputs.save("alice", "parks", "plan.md", b"# Plan\nlast\n")  # v2
        self.outputs.save("alice", "parks", "plan.md", b"# Plan\nfinal\n")  # v3
        said = []
        session = ChatSession(self.chats, "parks", say=said.append, outputs=self.outputs)
        session.handle("/files diff plan.md 2 3")
        self.assertIn("+final", "\n".join(said))
        said.clear()
        session.handle("/files diff plan.md 1 9")
        self.assertIn("plan.md has no v9 (versions: 1–3)", said[0])
        said.clear()
        session.handle("/files diff plan.md 1")
        self.assertIn("Usage: /files diff NAME [V1 V2]", said[0])
        said.clear()
        session.handle("/files diff")
        self.assertIn("Usage: /files diff NAME [V1 V2]", said[0])


class LockedChatFilesTests(ChatFilesTests):
    def setUp(self):
        super().setUp()
        from unittest.mock import patch
        locked = PermissionError("[WinError 32] The file is being used by another process")
        for name in ("delete_thread", "rename_thread"):
            patcher = patch.object(self.outputs, name, side_effect=locked)
            patcher.start()
            self.addCleanup(patcher.stop)

    test_deleting_a_chat_removes_its_files = test_renaming_a_chat_moves_its_files = None
    test_rename_onto_existing_outputs_keeps_both = test_files_command = None
    test_files_diff_command = test_files_diff_explicit_versions_and_errors = None

    def test_locked_files_stop_the_delete_cleanly(self):
        with self.assertRaisesRegex(ValueError, "being used"):
            self.chats.delete("parks")
        self.assertTrue(self.chats.exists("parks"))

    def test_locked_files_stop_the_rename_cleanly(self):
        with self.assertRaisesRegex(ValueError, "being used"):
            self.chats.rename("parks", "gardens")
        self.assertTrue(self.chats.exists("parks"))
        self.assertFalse(self.chats.exists("gardens"))

    def test_delete_command_reports_it(self):
        said = []
        session = ChatSession(self.chats, "roads", ask=lambda _: "y", say=said.append, outputs=self.outputs)
        session.handle("/delete parks")
        self.assertTrue(any("being used" in line for line in said), said)


class ChatAttachmentsTests(ChatsTestCase):
    """A chat's attachment records go where the chat goes, like its delivered files."""

    def setUp(self):
        super().setUp()
        from unittest.mock import MagicMock
        from deep_agents_demo.persistence.attachments import AttachmentStore
        self.attachments = AttachmentStore(Path(self.tmp.name) / "attachments")
        self.runs = MagicMock()
        self.chats = Chats(self.saver, self.agent, "alice", attachments=self.attachments, runs=self.runs)
        self.say("alice", "parks", "plan a park")
        self.attachments.add("alice", "parks", {"name": "plan.pdf"})

    def test_deleting_a_chat_removes_its_attachment_records(self):
        self.chats.delete("parks")
        self.assertEqual(self.attachments.list("alice", "parks"), [])
        self.assertFalse(self.chats.exists("parks"))

    def test_renaming_a_chat_moves_its_attachment_records(self):
        self.chats.rename("parks", "gardens")
        self.assertEqual([r["name"] for r in self.attachments.list("alice", "gardens")], ["plan.pdf"])
        self.assertEqual(self.attachments.list("alice", "parks"), [])

    def test_a_later_rename_failure_puts_the_attachment_records_back(self):
        self.runs.rename_chat.side_effect = OSError("runs database is in use")
        with self.assertRaisesRegex(ValueError, "nothing was changed"):
            self.chats.rename("parks", "gardens")
        self.assertTrue(self.chats.exists("parks"))
        self.assertEqual([r["name"] for r in self.attachments.list("alice", "parks")], ["plan.pdf"])
        self.assertEqual(self.attachments.list("alice", "gardens"), [])


class FakeStore:
    """A per-chat store that records its calls and can be told to fail."""

    def __init__(self, calls, fail_on=None, markers=None):
        self.calls, self.fail_on = calls, fail_on
        if markers is not None:
            self.thread_markers = markers

    def rename_chat(self, user, old, new):
        self.calls.append(("rename", user, old, new))
        if self.fail_on == "rename" and old == "parks":
            raise OSError("fake store is in use")
        if self.fail_on == "undo" and new == "parks":
            raise OSError("fake store undo denied")

    def delete_chat(self, user, chat):
        self.calls.append(("delete", user, chat))
        if self.fail_on == "delete":
            self.fail_on = None  # fails once
            raise OSError("fake store is in use")


class ChatStoresTests(ChatsTestCase):
    """Per-chat stores registered with Chats follow rename and delete."""

    def setUp(self):
        super().setUp()
        from deep_agents_demo.persistence.outputs import OutputStore
        self.calls = []
        self.outputs = OutputStore(Path(self.tmp.name) / "outputs")
        self.fake = FakeStore(self.calls)
        self.chats = Chats(self.saver, self.agent, "alice", outputs=self.outputs, stores=(self.fake,))
        self.say("alice", "parks", "plan a park")
        self.outputs.save("alice", "parks", "plan.md", b"# Plan")

    def test_extra_store_joins_delete(self):
        self.chats.delete("parks")
        self.assertEqual(self.calls, [("delete", "alice", "parks")])
        self.assertFalse(self.chats.exists("parks"))

    def test_extra_store_joins_rename(self):
        self.chats.rename("parks", "gardens")
        self.assertEqual(self.calls, [("rename", "alice", "parks", "gardens")])

    def test_failing_store_undoes_rename(self):
        self.fake.fail_on = "rename"
        with self.assertRaisesRegex(ValueError, "nothing was changed"):
            self.chats.rename("parks", "gardens")
        self.assertTrue(self.chats.exists("parks"))
        self.assertFalse(self.chats.exists("gardens"))
        self.assertEqual(self.outputs.read("alice", "parks", "plan.md"), b"# Plan")

    def test_failing_store_keeps_chat_on_delete(self):
        self.fake.fail_on = "delete"
        with self.assertRaisesRegex(ValueError, "partly deleted"):
            self.chats.delete("parks")
        self.assertIn("parks", self.chats.names())
        self.chats.delete("parks")
        self.assertNotIn("parks", self.chats.names())

    def test_delete_and_rename_run_the_stores_in_order(self):
        """Outputs, attachments, the extra stores, runs last."""
        stores = {key: FakeStore(self.calls) for key in ("outputs", "attachments", "extra1", "extra2", "runs")}
        for key, store in stores.items():
            store.delete_chat = lambda user, chat, key=key: self.calls.append(("delete", key))
            store.rename_chat = lambda user, old, new, key=key: self.calls.append(("rename", key))
        chats = Chats(self.saver, self.agent, "alice", outputs=stores["outputs"], runs=stores["runs"],
                      attachments=stores["attachments"], stores=(stores["extra1"], stores["extra2"]))
        order = ["outputs", "attachments", "extra1", "extra2", "runs"]
        chats.rename("parks", "gardens")
        self.assertEqual(self.calls, [("rename", key) for key in order])
        self.calls.clear()
        chats.delete("gardens")
        self.assertEqual(self.calls, [("delete", key) for key in order])

    def test_a_failed_undo_of_an_extra_store_says_how_to_finish(self):
        undo_fails = FakeStore(self.calls, fail_on="undo")
        later_fails = FakeStore(self.calls, fail_on="rename")
        chats = Chats(self.saver, self.agent, "alice", outputs=self.outputs, stores=(undo_fails, later_fails))
        with self.assertRaisesRegex(ValueError, "putting it back failed .*fake store undo denied.*/switch gardens"):
            chats.rename("parks", "gardens")

    def test_store_thread_markers_moved_and_deleted(self):
        self.fake.thread_markers = (":pipeline:",)
        self.assertIn(":pipeline:", self.chats.markers())
        self.assertIn(":plan:", self.chats.markers())
        extra = thread_id("alice", "parks") + ":pipeline:1"
        self.say_on(extra)
        self.chats.rename("parks", "gardens")
        self.assertEqual(self.thread_ids(), {thread_id("alice", "gardens"),
                                             thread_id("alice", "gardens") + ":pipeline:1"})
        self.chats.delete("gardens")
        self.assertEqual(self.thread_ids(), set())

    def say_on(self, thread):
        self.agent.invoke(turn_input("hello"), {"configurable": {"thread_id": thread}})

    def thread_ids(self):
        with self.saver.cursor() as cur:
            cur.execute("SELECT DISTINCT thread_id FROM checkpoints")
            return {r[0] for r in cur.fetchall()}


class ChatsTests(ChatsTestCase):
    def test_lists_only_this_users_chats_newest_first(self):
        self.say("alice", "parks", "plan a park", "add pine trees")
        self.say("bob", "secret-project", "hello")
        self.say("alice", "roads", "plan a road")
        with self.saver.cursor() as cur:  # a thread not created by this CLI
            cur.execute("INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id) "
                        "VALUES ('not-json', '', 'x')")
        chats = self.chats.list()
        self.assertEqual([c.name for c in chats], ["roads", "parks"])
        parks = chats[1]
        self.assertEqual((parks.turns, parks.first, parks.last), (2, "plan a park", "add pine trees"))

    def test_transcript_has_user_messages_and_final_replies(self):
        self.say("alice", "parks", "plan a park")
        self.assertEqual(self.chats.transcript("parks"), [("You", "plan a park"), ("Agent", "answer 0")])

    def test_rename_moves_history_and_validates(self):
        self.say("alice", "parks", "plan a park")
        self.say("alice", "roads", "plan a road")
        self.chats.rename("parks", "green-spaces")
        self.assertFalse(self.chats.exists("parks"))
        self.assertEqual(self.chats.transcript("green-spaces")[0], ("You", "plan a park"))
        for old, new in (("roads", "green-spaces"), ("missing", "x"), ("roads", "bad name")):
            with self.assertRaises(ValueError):
                self.chats.rename(old, new)

    def test_delete_removes_only_that_chat(self):
        self.say("alice", "parks", "plan a park")
        self.say("alice", "roads", "plan a road")
        self.chats.delete("parks")
        self.assertEqual(self.chats.names(), ["roads"])

    def test_names_and_table(self):
        self.assertTrue(valid_name("chat-2026.v2_a"))
        for bad in ("", "-leading", "has space", "x" * 65, "../up"):
            self.assertFalse(valid_name(bad), bad)
        self.assertEqual(new_name(datetime(2026, 11, 10, 9, 5, 7)), "chat-20261110-090507")
        self.assertIn("No chats yet", format_table([]))


class ChatSessionTests(ChatsTestCase):
    def session(self, answers=()):
        self.out = []
        answers = iter(answers)
        return ChatSession(self.chats, "parks", ask=lambda _: next(answers), say=self.out.append)

    def test_plain_text_is_not_a_command(self):
        self.assertFalse(self.session().handle("plan a park"))

    def test_new_and_switch(self):
        self.say("alice", "roads", "plan a road")
        s = self.session()
        s.reload_skills = False
        s.handle("/new")
        self.assertTrue(s.current.startswith("chat-"))
        self.assertTrue(s.reload_skills, "a new chat must reload skills on its first turn")
        s.handle("/threads")
        self.assertIn(f"*  {s.current} (new: saved after your first message)", self.out[-1])
        s.handle("/new roads")
        self.assertIn("already exists", self.out[-1])
        s.handle("/switch nowhere")
        self.assertIn("No chat named 'nowhere'", self.out[-1])
        s.handle("/switch roads")
        self.assertEqual(s.current, "roads")
        self.assertIn("1 turns", self.out[-1])
        self.assertEqual(s.config["configurable"]["thread_id"], thread_id("alice", "roads"))

    def test_delete_asks_first(self):
        self.say("alice", "roads", "plan a road")
        self.session(answers=["n"]).handle("/delete roads")
        self.assertTrue(self.chats.exists("roads"))
        self.session(answers=["y"]).handle("/delete roads")
        self.assertFalse(self.chats.exists("roads"))

    def test_rename_history_threads_and_unknown(self):
        self.say("alice", "parks", "plan a park")
        s = self.session()
        s.handle("/rename green")
        self.assertEqual(s.current, "green")
        s.handle("/history")
        self.assertIn("You: plan a park", self.out[-1])
        s.handle("/threads")
        self.assertIn("*  green", self.out[-1])
        s.handle("/frobnicate")
        self.assertIn("Unknown command", self.out[-1])


class StoreOnlyChatTests(ChatsTestCase):
    """A chat nobody has talked to in, only a pipeline run, attachment or file in it, is still a chat."""

    def setUp(self):
        super().setUp()
        from deep_agents_demo.persistence.attachments import AttachmentStore
        from deep_agents_demo.persistence.outputs import OutputStore
        from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore
        root = Path(self.tmp.name)
        self.outputs = OutputStore(root / "outputs")
        self.attachments = AttachmentStore(root / "attachments")
        self.pipeline_runs = PipelineRunStore(root / "pipeline_runs.sqlite")
        self.chats = Chats(self.saver, self.agent, "alice", outputs=self.outputs, attachments=self.attachments,
                           stores=(self.pipeline_runs,))
        self.pipeline_runs.create("alice", "solo", "r1", "p", 1, "{}", {}, 1, "h")
        self.pipeline_runs.node_started("r1", "n1", {}, pid=1, host="h")
        self.outputs.save("alice", "solo", "out.md", b"# Out")
        self.attachments.add("alice", "solo", {"name": "a.txt"})
        self.thread = thread_id("alice", "solo") + ":pipeline:r1"
        self.agent.invoke(turn_input("hi"), {"configurable": {"thread_id": self.thread}})
        self.say("alice", "parks", "plan a park")

    def tearDown(self):
        self.pipeline_runs.close()
        super().tearDown()

    def test_it_is_listed_and_exists(self):
        self.assertTrue(self.chats.exists("solo"))
        self.assertFalse(self.chats.exists("nope"))
        self.assertEqual(sorted(self.chats.names()), ["parks", "solo"])
        by_name = {c.name: c for c in self.chats.list()}
        self.assertEqual((by_name["solo"].turns, by_name["solo"].first, by_name["solo"].last), (0, "", ""))
        self.assertEqual(self.chats.list()[0].name, "parks")  # a chat with no checkpoint sorts last
        self.assertIn("solo", format_table(self.chats.list()))

    def test_other_users_chats_are_not_listed(self):
        self.pipeline_runs.create("bob", "bobs", "r2", "p", 1, "{}", {}, 1, "h")
        self.assertNotIn("bobs", self.chats.names())
        self.assertFalse(self.chats.exists("bobs"))

    def test_switch_rename_and_delete_agree(self):
        said = []
        session = ChatSession(self.chats, "parks", say=said.append, outputs=self.outputs)
        session.handle("/switch solo")
        self.assertEqual(session.current, "solo", said)
        self.chats.rename("solo", "duo")
        self.assertEqual(sorted(self.chats.names()), ["duo", "parks"])
        self.assertEqual([r.id for r in self.pipeline_runs.list("alice", "duo")], ["r1"])
        self.assertEqual(self.outputs.read("alice", "duo", "out.md"), b"# Out")
        self.assertEqual(len(self.attachments.list("alice", "duo")), 1)
        moved = {"configurable": {"thread_id": thread_id("alice", "duo") + ":pipeline:r1"}}
        self.assertIsNotNone(self.saver.get_tuple(moved))
        self.chats.delete("duo")
        self.assertFalse(self.chats.exists("duo"))
        self.assertEqual(self.pipeline_runs.list("alice", "duo"), [])
        self.assertEqual(self.pipeline_runs.nodes("r1"), [])
        self.assertFalse(self.outputs.folder("alice", "duo").exists())
        self.assertEqual(self.attachments.list("alice", "duo"), [])
        self.assertIsNone(self.saver.get_tuple(moved))
        self.assertEqual(self.chats.names(), ["parks"])

    def test_renaming_onto_a_store_only_chat_is_refused(self):
        with self.assertRaisesRegex(ValueError, "solo"):
            self.chats.rename("parks", "solo")
        self.assertTrue(self.chats.has_checkpoint("parks"))
        self.assert_solo_intact()
        self.assertEqual(self.pipeline_runs.list("alice", "parks"), [])
        self.assertFalse(self.outputs.folder("alice", "parks").exists())
        self.assertEqual(self.attachments.list("alice", "parks"), [])
        self.assertIsNone(self.saver.get_tuple(self.config(thread_id("alice", "parks") + ":pipeline:r1")))
        self.chats.delete("parks")  # deleting the source afterwards must not touch solo
        self.assert_solo_intact()

    def test_a_refused_rename_leaves_both_chats_their_own_data(self):
        self.pipeline_runs.create("alice", "parks", "r9", "p", 1, "{}", {}, 1, "h")
        self.outputs.save("alice", "parks", "mine.md", b"# Mine")
        self.attachments.add("alice", "parks", {"name": "p.txt"})
        parks_thread = thread_id("alice", "parks") + ":pipeline:r9"
        self.agent.invoke(turn_input("hi"), {"configurable": {"thread_id": parks_thread}})
        with self.assertRaisesRegex(ValueError, "solo"):
            self.chats.rename("parks", "solo")
        self.assert_solo_intact()
        self.assertEqual([r.id for r in self.pipeline_runs.list("alice", "parks")], ["r9"])
        self.assertEqual(self.outputs.read("alice", "parks", "mine.md"), b"# Mine")
        self.assertEqual(len(self.attachments.list("alice", "parks")), 1)
        self.assertIsNotNone(self.saver.get_tuple(self.config(parks_thread)))
        self.assertTrue(self.chats.has_checkpoint("parks"))

    @staticmethod
    def config(thread):
        return {"configurable": {"thread_id": thread}}

    def assert_solo_intact(self):
        self.assertEqual([r.id for r in self.pipeline_runs.list("alice", "solo")], ["r1"])
        self.assertIsNotNone(self.saver.get_tuple(self.config(self.thread)))
        self.assertEqual(self.outputs.read("alice", "solo", "out.md"), b"# Out")
        self.assertEqual(len(self.attachments.list("alice", "solo")), 1)


if __name__ == "__main__":
    unittest.main()
