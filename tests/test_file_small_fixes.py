"""send_file's size check, names Windows can't hold, JSON with a BOM, a locked output index."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from deepagents.backends import CompositeBackend, FilesystemBackend
from openshell import ExecResult

from deep_agents_demo.features.files import validate as validate_module
from deep_agents_demo.features.files.feature import DeliveredFilesNote, make_send_file
from deep_agents_demo.features.files.validate import validate
from deep_agents_demo.features.sandbox.chat_files import ChatFilesBackend
from deep_agents_demo.features.sandbox.local_filter import UserScopedBackend
from deep_agents_demo.features.sandbox.openshell import OpenShellBackend
from deep_agents_demo.features.sandbox.providers import LazySandbox
from deep_agents_demo.features.sandbox.scope import ChatScope
from deep_agents_demo.persistence.chat_folders import INDEX
from deep_agents_demo.persistence.outputs import OutputStore


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = OutputStore(self.root / "outputs")

    def send(self, backend, path):
        tool = make_send_file(backend, self.store, "alice", lambda: "parks")
        return tool.func(path=path, runtime=None)[0]


class SizeBeforeDownloadTests(Base):
    def test_a_huge_sandbox_file_is_refused_without_reading_it(self):
        def run(argv, **_):
            self.assertNotIn("base64", argv[2])
            return ExecResult(exit_code=0, stdout=f"{3 * 1024 ** 3}\n", stderr="")
        sandbox = LazySandbox(lambda: OpenShellBackend(Mock(exec=run)), "box")
        backend = CompositeBackend(default=sandbox, routes={})
        self.assertIn("larger than 50 MB", self.send(backend, "/sandbox/big.pdf"))
        self.assertIn("larger than 5 MB", self.send(backend, "/sandbox/big.csv"))

    def test_a_large_local_file_is_refused_without_reading_it(self):
        (self.root / "ws" / "chats" / "alice" / "parks").mkdir(parents=True)
        (self.root / "ws" / "big.md").write_bytes(b"x" * 2000)
        (self.root / "ws" / "chats" / "alice" / "parks" / "big.md").write_bytes(b"x" * 2000)
        plain = FilesystemBackend(root_dir=str(self.root / "ws"), virtual_mode=True)
        chat = ChatFilesBackend(self.root / "ws", ChatScope("alice", "parks"))
        scoped = CompositeBackend(default=UserScopedBackend(plain, "alice"), routes={"/chat-files/": chat})
        with patch.object(validate_module, "TEXT_LIMIT", 1000), \
                patch.object(FilesystemBackend, "download_files", side_effect=AssertionError("read")):
            for backend, path in ((plain, "/big.md"), (scoped, "/chat-files/big.md")):
                with self.subTest(path=path):
                    self.assertIn("larger than", self.send(backend, path))

    def test_small_and_missing_files_are_as_before(self):
        (self.root / "ws").mkdir()
        (self.root / "ws" / "a.md").write_bytes(b"# a")
        backend = FilesystemBackend(root_dir=str(self.root / "ws"), virtual_mode=True)
        self.assertIn('"name": "a.md"', self.send(backend, "/a.md"))
        self.assertIn("Write the file first", self.send(backend, "/gone.md"))


@unittest.skipUnless(os.name == "nt", "Windows names")
class WindowsNameTests(Base):
    BAD = ("/NUL", "/sub/nul.txt", "\\sub\\con", "/ab:c", "/trailing.", "/a?b.txt")

    def test_names_the_disk_cannot_hold_are_refused(self):
        chat = ChatFilesBackend(self.root, ChatScope("alice", "c1"))
        memories = UserScopedBackend(FilesystemBackend(root_dir=str(self.root), virtual_mode=True), "alice")
        for backend, prefix in ((chat, ""), (memories, "/memories")):
            for path in self.BAD:
                path = prefix + path
                with self.subTest(path=path):
                    self.assertIsNotNone(backend.write(path, "z").error)
                    self.assertIsNotNone(backend.upload_files([(path, b"z")])[0].error)
        self.assertEqual([p.name for p in self.root.rglob("*") if p.is_file()], [])

    def test_ordinary_names_are_written(self):
        chat = ChatFilesBackend(self.root, ChatScope("alice", "c1"))
        for path in ("/a.md", "/sub/.hidden", "città 1.txt", "/console.log"):
            with self.subTest(path=path):
                self.assertIsNone(chat.write(path, "z").error)
        [first, second] = chat.upload_files([("/NUL", b"1"), ("/b.txt", b"2")])
        self.assertEqual((bool(first.error), second.error), (True, None))


class BomTests(unittest.TestCase):
    def test_json_with_a_bom_passes(self):
        self.assertIsNone(validate("a.json", b"\xef\xbb\xbf{}"))
        for name in ("a.md", "a.json"):
            self.assertIn("empty", validate(name, b"\xef\xbb\xbf \n"))
        self.assertIn("not valid JSON", validate("a.json", b"\xef\xbb\xbf{"))


class LockedIndexTests(Base):
    def setUp(self):
        super().setUp()
        self.store.save("alice", "parks", "plan.md", b"one", caption="Quarterly report")

    def locked(self):
        real_bytes, real_text = Path.read_bytes, Path.read_text

        def check(path):
            if path.name == INDEX:
                raise PermissionError("in use")

        def read_bytes(path):
            check(path)
            return real_bytes(path)

        def read_text(path, *args, **kwargs):
            check(path)
            return real_text(path, *args, **kwargs)
        return (patch.object(Path, "read_bytes", read_bytes), patch.object(Path, "read_text", read_text))

    def test_a_locked_index_is_left_alone(self):
        first, second = self.locked()
        with first, second, self.assertRaises(PermissionError):
            self.store.list("alice", "parks")
        self.assertEqual(self.store.list("alice", "parks")[0].caption, "Quarterly report")
        self.assertEqual(list(self.store.folder("alice", "parks").glob(f"{INDEX}.broken-*")), [])

    def test_the_reply_goes_on_without_the_file_note(self):
        note = DeliveredFilesNote(self.store, "alice", lambda: "parks")
        request = SimpleNamespace(system_message=None)
        first, second = self.locked()
        with first, second:
            self.assertIs(note.wrap_model_call(request, lambda r: r), request)


if __name__ == "__main__":
    unittest.main()
