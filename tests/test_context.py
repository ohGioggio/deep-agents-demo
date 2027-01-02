"""/context and MODEL_CONTEXT_WINDOW: how full a chat is, and when it is summarized."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from rich.cells import cell_len
from rich.console import Console
from support.models import ToolFreeModel

from deep_agents_demo.config import ChatSettings, Settings, SettingsError
from deep_agents_demo.core.assembly import build_agent
from deep_agents_demo.core.context import ContextLimits, ContextUse, context_limits, context_use
from deep_agents_demo.core.turns import turn_input
from deep_agents_demo.providers import context_window as windows
from deep_agents_demo.startup.runtime import sized_model
from deep_agents_demo.ui.cli.context_view import format_context
from deep_agents_demo.ui.cli.richui.tables import RichTables
from deep_agents_demo.ui.cli.session import ChatSession


def answer(text, total):
    return AIMessage(text, usage_metadata={"input_tokens": total - 10, "output_tokens": 10, "total_tokens": total})


PICTURE = [{"type": "text", "text": "look"}, {"type": "image", "base64": "QUJD" * 9000, "mime_type": "image/png"}]


class WindowTests(unittest.TestCase):
    def setUp(self):
        windows._listed.cache_clear()
        self.addCleanup(windows._listed.cache_clear)

    def size(self, listing, model="m", url="https://models.test/v1", window=None):
        chat = ChatSettings(api_key="k", model=model, base_url=url, context_window=window)
        with mock.patch.object(windows, "_fetch", side_effect=[listing]) as self.fetch:
            return windows.context_window(Settings(chat=chat))

    def test_every_name_providers_use(self):
        for entry in ({"context_window": 9000}, {"context_length": 9000}, {"max_model_len": 9000},
                      {"max_context_length": 9000}, {"meta": {"n_ctx": 9000, "n_ctx_train": 99}}):
            with self.subTest(entry=entry):
                windows._listed.cache_clear()
                self.assertEqual((9000, "the provider"),
                                 self.size({"data": [{"id": "other", "context_window": 5}, {"id": "m", **entry}]}))

    def test_a_provider_that_does_not_say_or_fails(self):
        for listing in ({"data": [{"id": "m"}, {"id": "b"}]}, {"data": [{"id": "a", "context_length": 5}, {"id": "b"}]},
                        {"data": [{"id": "m", "context_length": "many", "meta": None}]}, {"models": []}, [],
                        OSError("offline")):
            with self.subTest(listing=listing):
                windows._listed.cache_clear()
                self.assertEqual((None, ""), self.size(listing))

    def test_a_local_server_with_one_model(self):
        self.assertEqual(8192, self.size({"data": [{"id": "C:/a.gguf", "meta": {"n_ctx": 8192}}]})[0])

    def test_the_setting_wins_and_nothing_is_asked(self):
        self.assertEqual((50000, "MODEL_CONTEXT_WINDOW"), self.size({}, window=50000))
        self.fetch.assert_not_called()
        self.assertEqual((None, ""), self.size({}, url=None))
        self.fetch.assert_not_called()

    def test_the_setting_is_for_the_chat_model_only(self):
        chat = ChatSettings(api_key="k", model="m", base_url="https://models.test/v1", context_window=50000)
        listing = {"data": [{"id": "m"}, {"id": "small", "context_length": 8000}]}
        with mock.patch.object(windows, "_fetch", side_effect=[listing]) as fetch:
            self.assertEqual(8000, sized_model(Settings(chat=chat), "small").profile["max_input_tokens"])
            self.assertEqual(50000, sized_model(Settings(chat=chat)).profile["max_input_tokens"])
            self.assertEqual(50000, sized_model(Settings(chat=chat), "m").profile["max_input_tokens"])
        fetch.assert_called_once()

    def test_the_setting_is_read(self):
        env = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        self.assertIsNone(Settings.from_env(env).chat.context_window)
        self.assertEqual(131072, Settings.from_env({**env, "MODEL_CONTEXT_WINDOW": "131072"}).chat.context_window)
        for wrong in ("128k", "0", "-1", "100"):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(SettingsError, "MODEL_CONTEXT_WINDOW"):
                Settings.from_env({**env, "MODEL_CONTEXT_WINDOW": wrong})

    def test_limits_follow_the_window(self):
        model = ToolFreeModel(responses=[])
        self.assertEqual(ContextLimits(None, "", 170000, "the newest 6 messages"), context_limits(model))
        model.profile = {"max_input_tokens": 100000}
        self.assertEqual(ContextLimits(100000, "x", 85000, "the newest 10% of the window"), context_limits(model, "x"))


class UseTests(unittest.TestCase):
    def test_the_providers_count_and_what_came_after_it(self):
        messages = [HumanMessage("a" * 400), answer("b" * 400, 5000), HumanMessage("c" * 400)]
        use = context_use({"messages": messages}, 3)
        self.assertTrue(use.counted)
        self.assertTrue(5100 <= use.tokens <= 5110, use)
        self.assertTrue(300 <= use.text <= 330, use)
        self.assertEqual((3, 0), (use.messages, use.summarized))

    def test_no_count(self):
        use = context_use({"messages": [HumanMessage("a" * 400), AIMessage("b" * 400)]}, 3)
        self.assertEqual((False, use.text), (use.counted, use.tokens))

    def test_images_are_counted_not_measured(self):
        use = context_use({"messages": [*[HumanMessage(PICTURE) for _ in range(5)], answer("ok", 9000)]}, 3)
        self.assertEqual((5, 3), (use.images, use.images_sent))
        self.assertLess(use.text, 100)

    def test_a_count_from_before_the_summary_is_not_used(self):
        messages = [HumanMessage("old", id="1"), answer("x", 90000), HumanMessage("new", id="3")]
        event = {"cutoff_index": 1, "cutoff_message_id": None, "summary_message": HumanMessage("short"),
                 "file_path": "/h.md", "created_at_index": 3}
        use = context_use({"messages": messages, "_summarization_event": event}, 3)
        self.assertEqual((False, 1, 2, "/h.md"), (use.counted, use.summarized, use.messages, use.history))
        self.assertLess(use.tokens, 100)


class CommandTests(unittest.TestCase):
    """The real agent with a small window, a fake model and the command itself."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        (Path(folder.name) / "skills").mkdir()
        model = ToolFreeModel(responses=[AIMessage(content=f"answer {i}") for i in range(20)])
        model.profile = {"max_input_tokens": 20000}
        self.agent = build_agent(model, InMemorySaver(), FilesystemBackend(root_dir=folder.name, virtual_mode=True))
        from deep_agents_demo.persistence.chats import Chats
        self.said, self.failed = [], []
        self.session = ChatSession(Chats(None, self.agent, "alice"), "parks", say=self.said.append,
                                   fail=self.failed.append, limits=context_limits(model, "MODEL_CONTEXT_WINDOW"))

    def test_an_empty_chat(self):
        self.session.handle("/context")
        self.assertIn("Context of parks: empty", self.said[0])
        self.assertIn("starts at 17,000 tokens", self.said[0])

    def test_a_chat_that_was_summarized(self):
        for _ in range(6):
            self.agent.invoke(turn_input("word " * 4000), self.session.config)
        self.session.handle("/context")
        self.assertRegex(self.said[0], r"the first \d+ messages are summarized; the agent keeps their full text in /")
        self.assertIn("of 20,000 tokens", self.said[0])

    def test_without_limits(self):
        self.session.limits = None
        self.session.handle("/context")
        self.assertEqual((["No context information here."], []), (self.failed, self.said))


class ViewTests(unittest.TestCase):
    LIMITS = ContextLimits(128000, "MODEL_CONTEXT_WINDOW", 108800, "the newest 10% of the window")

    def test_the_text_of_the_guide(self):
        shown = format_context("city-demo", ContextUse(41200, True, 24900, 38, 3, 2), self.LIMITS)
        guide = (Path(__file__).parents[1] / "guides/chats.md").read_text(encoding="utf-8")
        self.assertIn(shown, guide)

    def test_an_unknown_window(self):
        shown = format_context("a", ContextUse(500, False, 500, 2), ContextLimits(None, "", 170000, "the newest 6 messages"))
        self.assertIn("about 500 tokens\n", shown)
        self.assertIn("Set MODEL_CONTEXT_WINDOW in .env", shown)
        self.assertNotIn("%", shown)

    def test_more_than_the_window(self):
        shown = format_context("a", ContextUse(200000, True, 100, 2), self.LIMITS)
        self.assertIn("(156%)\n  " + "#" * 24 + "\n", shown)


class PanelTests(unittest.TestCase):
    """The Rich UI's view: bar, legend and limits."""
    KNOWN = ContextLimits(100000, "MODEL_CONTEXT_WINDOW", 85000, "the newest 10% of the window")
    UNKNOWN = ContextLimits(None, "", 170000, "the newest 6 messages")

    def shown(self, use, limits=KNOWN, width=100, encoding="utf-8", chat="parks"):
        console = Console(file=io.TextIOWrapper(io.BytesIO(), encoding=encoding), width=width, record=True,
                          color_system=None)
        RichTables(console).context(chat, use, limits)
        return console.export_text()

    def bar(self, text, marks="█▓░▒"):
        inside = (line.strip("│| ") for line in text.splitlines())
        line = next(line for line in inside if len(line) >= 12 and not set(line) - set(marks))
        return [line.count(mark) for mark in marks]

    def test_the_bar_shows_each_part_at_its_size(self):
        text = self.shown(ContextUse(50000, True, 25000, 38, 3, 2))
        self.assertEqual([16, 16, 22, 10], self.bar(text))
        for part in ("50,000 tokens", "50% of 100,000", "38, with tool results", "2 of 3 images sent", "35,000", "15,000"):
            self.assertIn(part, text)

    def test_every_case_fits_every_width(self):
        uses = (None, ContextUse(10, True, 5, 1), ContextUse(500, False, 500, 2), ContextUse(300000, True, 200000, 9),
                ContextUse(84000, True, 84000, 400, 5, 3, 120, "/conversation_history/session_" + "a" * 32 + ".md"))
        for use in uses:
            for limits in (self.KNOWN, self.UNKNOWN):
                for width in (30, 60, 200):
                    with self.subTest(use=use, window=limits.window, width=width):
                        text = self.shown(use, limits, width)
                        self.assertTrue(all(cell_len(line) <= width for line in text.splitlines()), text)
                        self.assertEqual(max(12, min(64, width - 6)), sum(self.bar(text)), text)

    def test_an_unknown_window_and_an_empty_chat(self):
        text = self.shown(None, self.UNKNOWN)
        self.assertIn("unknown: set MODEL_CONTEXT_WINDOW in .env", text)
        self.assertIn("no messages yet", text)
        self.assertNotIn("Kept free", text)

    def test_a_terminal_without_block_characters(self):
        text = self.shown(ContextUse(50000, True, 25000, 38), encoding="cp1252")
        self.assertEqual([16, 16, 22, 10], self.bar(text, "#=-."))

    def test_names_are_text_not_markup(self):
        self.assertIn("[bold]x", self.shown(None, chat="[bold]x"))


if __name__ == "__main__":
    unittest.main()
