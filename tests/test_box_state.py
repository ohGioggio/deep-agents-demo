"""The input box's state: menus and keys, without a terminal."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from deep_agents_demo.ui.cli.richui.box_state import BoxState
from deep_agents_demo.ui.cli.richui.menu import command_items
from deep_agents_demo.ui.cli.session import COMMANDS


def chat(name):
    return SimpleNamespace(name=name, turns=1, updated="2026-11-10", first="hello")


class BoxStateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("park.png", "plan.md"):
            (self.root / name).write_text("x")
        self.asked = []

        def chats():
            self.asked.append("chats")
            return [chat("parks"), chat("roads")]

        def agents():
            self.asked.append("agents")
            return [("critic", "finds faults"), ("writer", "writes")]
        self.state = BoxState(command_items(COMMANDS), chats, agents, self.root)

    def values(self, text):
        menu = self.state.menu(text)
        return None if menu is None else [item.value for item in menu.items]

    def test_each_command_has_its_own_list(self):
        for text, expected in {"/switch ": ["parks", "roads"], "/delete ro": ["roads"],
                               "/room ": ["critic", "writer"], "/room critic wr": ["writer"],
                               "/image ": ["park.png"], "/attach ": ["park.png", "plan.md"],
                               "/rename ro": None, "/room critic -- wr": None, "/files x": None,
                               "/switch nothing": None, "hello": None, "": None}.items():
            with self.subTest(text=text):
                self.assertEqual(expected, self.values(text))

    def test_providers_are_asked_once_and_only_when_needed(self):
        self.values("/attach ")
        self.assertEqual([], self.asked)
        for text in ("/switch ", "/switch p", "/delete ", "/room "):
            self.values(text)
        self.assertEqual(["chats", "agents"], self.asked)

    def test_enter(self):
        for text, expected in {"hello": ("hello", True), "/hist": ("/history", True), "/sw": ("/switch ", False),
                               "/switch ro": ("/switch roads", True), "/room cr": ("/room critic ", False),
                               "/room critic -- why?": ("/room critic -- why?", True), "/nope": ("/nope", True),
                               "/rename ro": ("/rename ro", True)}.items():
            with self.subTest(text=text):
                self.assertEqual(expected, self.state.entered(text))

    def test_tab(self):
        for text, expected in {"/hist": "/history", "/sw": "/switch ", "/switch ro": "/switch roads",
                               "/room critic wr": "/room critic writer", "hello": "hello"}.items():
            with self.subTest(text=text):
                self.assertEqual(expected, self.state.completed(text))

    def test_the_row_stays_in_the_list(self):
        self.assertFalse(self.state.move("hello", 1))
        self.assertTrue(self.state.move("/switch ", -1))
        self.assertEqual(0, self.state.row("/switch "))
        for _ in range(3):
            self.state.move("/switch ", 1)
        self.assertEqual(1, self.state.row("/switch "))
        self.assertEqual(("/switch roads", True), self.state.entered("/switch "))
        self.assertEqual(0, self.state.row("/switch pa"))  # a shorter list
        self.state.changed()
        self.assertEqual(0, self.state.row("/switch "))

    def test_esc_closes_until_the_text_changes(self):
        self.state.dismiss()
        self.assertIsNone(self.state.menu("/sw"))
        self.assertEqual(("/sw", True), self.state.entered("/sw"))
        self.state.changed()
        self.assertIsNotNone(self.state.menu("/swi"))

    def test_a_recalled_line_starts_closed(self):
        with self.state.recalling():
            self.state.changed()
        self.assertIsNone(self.state.menu("/sw"))
        self.state.changed()
        self.assertIsNotNone(self.state.menu("/sw"))

    def test_ghost(self):
        self.assertEqual("ory", self.state.ghost("/hist", True))
        self.assertEqual("", self.state.ghost("/hist", False))  # the cursor is not at the end
        self.assertEqual("", self.state.ghost("hello", True))

    def test_a_new_file_shows_at_the_next_key(self):
        self.assertEqual(["plan.md"], self.values("/attach pl"))
        (self.root / "place.md").write_text("x")
        self.assertEqual(["place.md", "plan.md"], self.values("/attach pla"))


if __name__ == "__main__":
    unittest.main()
