"""Names that start with a dot (.env, .hidden/) follow the same rules as any other: Deep Agents has
changed how its globs and searches treat them more than once."""
import tempfile
import unittest
from pathlib import Path

from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from deep_agents_demo.core.assembly import build_agent
from deep_agents_demo.features.sandbox.local_filter import UserScopedBackend


class Scripted(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class DotNames(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_the_agent_cannot_write_them_in_the_skill_and_agent_folders(self):
        self.put("skills/s/SKILL.md", "---\nname: s\ndescription: d\n---\nhi")
        denied = ["/skills/.env", "/skills/s/.env", "/skills/.hidden/SKILL.md", "/skills/s/.a/.b",
                  "/agents/.env", "/agents/.hidden/a.md", "/skills/s/plain.md"]
        calls = [{"id": f"c{n}", "name": "write_file", "args": {"file_path": path, "content": "x"}}
                 for n, path in enumerate([*denied, "/notes/.ok"])]
        model = Scripted(responses=[AIMessage("", tool_calls=calls), AIMessage("done")])
        agent = build_agent(model, InMemorySaver(), FilesystemBackend(root_dir=str(self.root), virtual_mode=True))
        result = agent.invoke({"messages": [("user", "write")]}, {"configurable": {"thread_id": "t"}})
        answers = {m.tool_call_id: m for m in result["messages"] if m.type == "tool"}
        for n, path in enumerate(denied):
            with self.subTest(path=path):
                self.assertEqual(answers[f"c{n}"].status, "error", answers[f"c{n}"].content)
                self.assertFalse((self.root / path.lstrip("/")).exists())
        self.assertTrue((self.root / "notes/.ok").exists())  # elsewhere a dot name is fine

    def test_a_search_never_shows_another_users(self):
        for name in ("uploads/bob/.env", "uploads/bob/.h/x.txt", "rooms/bob/.r", ".env", ".git/config",
                     "private/.p"):
            self.put(name, "needle secret")
        self.put("uploads/alice/.mine", "needle mine")
        backend = UserScopedBackend(FilesystemBackend(root_dir=str(self.root), virtual_mode=True), "alice")
        for path in (None, "/", "/uploads"):
            found = {match["path"] for match in backend.grep("needle", path).matches or []}
            self.assertLessEqual(found, {"/uploads/alice/.mine"}, path)
        for pattern in ("**/*", "**/.*", "**/.*/**", "uploads/bob/.*", "/uploads/bob/.h/*"):
            listed = {match["path"] for match in backend.glob(pattern, "/").matches or []}
            self.assertFalse({p for p in listed if "bob" in p or "private" in p or p.startswith("/.")}, pattern)


if __name__ == "__main__":
    unittest.main()
