"""Pipelines: the chat folder (confined paths), the file ops, and the shared delivery."""
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse
from test_word_fields import complex_field, docx

from deep_agents_demo.features.files.feature import DeliveryRefused, deliver_file
from deep_agents_demo.features.pipelines.folder import ChatFolder, PathError, folder_for
from deep_agents_demo.features.pipelines.ops import CATALOG, NodeFailed, OpContext
from deep_agents_demo.persistence.outputs import OutputStore


def reply(code=0, output=""):
    return ExecuteResponse(output=output, exit_code=code, truncated=False)


class FakeBackend:
    """A sandbox: files in a dict keyed by absolute path, commands recorded and emulated
    (``[ -e P ]``, ``ln -- A B``, ``rm -f -- P``, ``mkdir``); ``before_ln`` can race a writer."""

    def __init__(self, base="/b"):
        self.base, self.files, self.commands, self.fail_code, self.before_ln = base, {}, [], None, None
        self.dirs = set()

    def download_files(self, paths):
        return [FileDownloadResponse(path=p, content=self.files.get(p),
                                     error=None if p in self.files else "file_not_found") for p in paths]

    def upload_files(self, items):
        for path, data in items:
            self.files[path] = data
        return [FileUploadResponse(path=p, error=None) for p, _ in items]

    def _abs(self, rel):
        return f"{self.base}/{rel}"

    def execute(self, command, timeout=None):
        self.commands.append(command)
        if self.fail_code is not None:
            return reply(self.fail_code, "sandbox down\nmore")
        words = shlex.split(command)
        if "ln" in words:
            i = words.index("ln")
            source, target = self._abs(words[i + 3]), self._abs(words[i + 4])
            if self.before_ln:
                self.before_ln(target)
            if target in self.files:
                return reply(17)
            self.files[target] = self.files[source]
            if "rm" in words:  # a move: the source goes
                del self.files[source]
            return reply(0)
        if "[" in words and "-d" in words:
            return reply(20 if self._abs(words[words.index("-d") + 1]) in self.dirs else 0)
        if "[" in words and "-ef" in words:
            return reply(1)
        if "[" in words:
            return reply(17 if self._abs(words[words.index("-e") + 1]) in self.files else 0)
        if "rm" in words:
            self.files.pop(self._abs(words[-1]), None)
        return reply()


class LocalFolderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = ChatFolder(FilesystemBackend(root_dir=self.root, virtual_mode=True), "", "local", self.root)
        (self.root / "inbox").mkdir()
        (self.root / "inbox" / "m.txt").write_text("one")

    def test_model_value_cannot_escape_the_folder(self):
        for bad in ("../x", "/abs", "a/../../b", "a\\..\\b", "a\x00b", "", "C:/x", "C:x", "."):
            with self.subTest(bad=bad):
                with self.assertRaises(PathError):
                    self.folder.move("inbox/m.txt", bad)
                with self.assertRaises(PathError):
                    self.folder.write_new(bad, b"x")
                with self.assertRaises(PathError):
                    self.folder.read(bad)

    def test_safe_normalises(self):
        self.assertEqual(self.folder.safe("a//b/./c.txt"), "a/b/c.txt")

    def test_move_keeps_name_avoids_clash_and_is_idempotent(self):
        self.assertEqual(self.folder.move("inbox/m.txt", "billing"), "billing/m.txt")
        self.assertEqual(self.folder.move("billing/m.txt", "billing"), "billing/m.txt")
        (self.root / "inbox" / "m.txt").write_text("two")
        self.assertEqual(self.folder.move("inbox/m.txt", "billing"), "billing/m-2.txt")
        self.assertEqual((self.root / "billing" / "m.txt").read_text(), "one")
        self.assertEqual((self.root / "billing" / "m-2.txt").read_text(), "two")

    def test_a_completed_move_run_again_returns_where_it_went(self):
        self.assertEqual(self.folder.move("inbox/m.txt", "billing"), "billing/m.txt")
        self.assertEqual(self.folder.move("inbox/m.txt", "billing"), "billing/m.txt")  # the source is gone
        self.assertEqual((self.root / "billing" / "m.txt").read_text(), "one")
        self.assertEqual(sorted(p.name for p in (self.root / "billing").iterdir()), ["m.txt"])

    def test_move_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            self.folder.move("inbox/none.txt", "billing")

    def test_symlink_out_of_the_folder_is_refused(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        try:
            (self.root / "link").symlink_to(outside.name, target_is_directory=True)
        except OSError:
            self.skipTest("no symlinks here")
        with self.assertRaises(PathError):
            self.folder.move("inbox/m.txt", "link/sub")

    def test_local_move_refuses_a_folder(self):
        with self.assertRaises(NodeFailed) as caught:
            self.folder.move("inbox", "billing")
        self.assertEqual(caught.exception.code, "not_a_file")
        self.assertTrue((self.root / "inbox" / "m.txt").exists())

    def test_local_rerun_after_an_interrupted_move_drops_the_source(self):
        (self.root / "billing").mkdir()
        os.link(self.root / "inbox" / "m.txt", self.root / "billing" / "m.txt")  # linked, not yet unlinked
        self.assertEqual(self.folder.move("inbox/m.txt", "billing", recalled="billing/m.txt"), "billing/m.txt")
        self.assertFalse((self.root / "inbox" / "m.txt").exists())
        self.assertEqual(sorted(p.name for p in (self.root / "billing").iterdir()), ["m.txt"])

    def test_local_rerun_with_a_symlink_target_to_the_source_keeps_the_source(self):
        (self.root / "billing").mkdir()
        try:
            (self.root / "billing" / "m.txt").symlink_to(self.root / "inbox" / "m.txt")
        except OSError:
            self.skipTest("no symlinks here")
        moved = self.folder.move("inbox/m.txt", "billing", recalled="billing/m.txt")  # not finished as an old move
        self.assertEqual(moved, "billing/m-2.txt")
        self.assertEqual((self.root / moved).read_text(), "one")

    def test_local_rerun_with_a_different_file_at_the_recorded_target_keeps_going(self):
        (self.root / "billing").mkdir()
        (self.root / "billing" / "m.txt").write_text("other")
        self.assertEqual(self.folder.move("inbox/m.txt", "billing", recalled="billing/m.txt"), "billing/m-2.txt")
        self.assertEqual((self.root / "billing" / "m.txt").read_text(), "other")

    def test_local_rerun_through_a_symlinked_folder_keeps_the_only_copy(self):
        (self.root / "a").mkdir()
        (self.root / "a" / "x.txt").write_text("only")
        try:
            (self.root / "b").symlink_to(self.root / "a", target_is_directory=True)
        except OSError:
            self.skipTest("no symlinks here")
        self.folder.move("a/x.txt", "b", recalled="b/x.txt")
        self.assertEqual([p.read_text() for p in (self.root / "a").iterdir()], ["only"])

    def test_local_rerun_with_a_hard_link_in_another_folder_still_recovers(self):
        (self.root / "c").mkdir()
        os.link(self.root / "inbox" / "m.txt", self.root / "c" / "m.txt")
        self.assertEqual(self.folder.move("inbox/m.txt", "c", recalled="c/m.txt"), "c/m.txt")
        self.assertFalse((self.root / "inbox" / "m.txt").exists())
        self.assertEqual((self.root / "c" / "m.txt").read_text(), "one")

    def test_local_move_never_overwrites(self):
        (self.root / "billing").mkdir()
        (self.root / "billing" / "m.txt").write_text("old")
        self.assertEqual(self.folder.move("inbox/m.txt", "billing"), "billing/m-2.txt")
        self.assertEqual((self.root / "billing" / "m.txt").read_text(), "old")
        self.assertFalse((self.root / "inbox" / "m.txt").exists())

    def test_local_move_survives_a_racing_creator(self):
        real = os.link

        def racing(src, dst, *a, **k):
            if str(dst).endswith("m.txt") and "billing" in str(dst) and not Path(dst).exists():
                Path(dst).write_text("racer")
            return real(src, dst, *a, **k)

        with mock.patch("os.link", racing):
            self.assertEqual(self.folder.move("inbox/m.txt", "billing"), "billing/m-2.txt")
        self.assertEqual((self.root / "billing" / "m.txt").read_text(), "racer")
        self.assertEqual((self.root / "billing" / "m-2.txt").read_text(), "one")

    def test_local_move_without_hard_links_copies_exclusively(self):
        with mock.patch("os.link", side_effect=OSError("no links")):
            self.assertEqual(self.folder.move("inbox/m.txt", "billing"), "billing/m.txt")
        self.assertEqual((self.root / "billing" / "m.txt").read_text(), "one")
        self.assertFalse((self.root / "inbox" / "m.txt").exists())

    def test_local_write_loses_a_race_without_overwriting(self):
        real = open

        def racing(path, mode="r", *a, **k):
            if mode == "xb" and Path(path).name == "r.md" and not Path(path).exists():
                Path(path).write_text("racer")
            return real(path, mode, *a, **k)

        with mock.patch("builtins.open", racing):
            self.assertEqual(self.folder.write_new("r.md", b"mine"), "r-2.md")
        self.assertEqual((self.root / "r.md").read_text(), "racer")

    def test_write_never_overwrites(self):
        self.assertEqual(self.folder.write_new("r.md", b"a"), "r.md")
        self.assertEqual(self.folder.write_new("r.md", b"b"), "r-2.md")
        self.assertEqual(self.folder.read("r.md"), b"a")
        self.assertTrue(self.folder.exists("r-2.md"))


HOSTILE = ["r'; touch PWNED; echo '.md", "a'b.md", 'a"b.md', "a $(touch PWNED).md", "a`touch PWNED`.md",
           "a;b c.md"]


class RemoteFolderTests(unittest.TestCase):
    def test_sandbox_move_links_then_removes_the_source(self):
        backend = FakeBackend("/w/c")
        backend.files["/w/c/inbox/m.txt"] = b"x"
        folder = ChatFolder(backend, "/w/c", "sandbox")
        self.assertEqual(folder.move("inbox/m.txt", "billing"), "billing/m.txt")
        self.assertIn(f"ln -T -- {shlex.quote('inbox/m.txt')} {shlex.quote('billing/m.txt')}", backend.commands[-1])
        self.assertNotIn("cd ", backend.commands[-1])
        self.assertNotIn("/w/c/inbox/m.txt", backend.files)
        self.assertEqual(backend.files["/w/c/billing/m.txt"], b"x")

    def test_move_into_a_folder_holding_the_name_gets_2_and_the_source_is_gone(self):
        backend = FakeBackend("/b")
        backend.files.update({"/b/in/m.txt": b"new", "/b/to/m.txt": b"old"})
        self.assertEqual(ChatFolder(backend, "/b", "sandbox").move("in/m.txt", "to"), "to/m-2.txt")
        self.assertEqual((backend.files["/b/to/m.txt"], backend.files["/b/to/m-2.txt"]), (b"old", b"new"))
        self.assertNotIn("/b/in/m.txt", backend.files)

    def test_a_completed_move_run_again_returns_where_it_went(self):
        backend = FakeBackend("/w/c")
        backend.files["/w/c/inbox/m.txt"] = b"x"
        folder = ChatFolder(backend, "/w/c", "sandbox")
        self.assertEqual(folder.move("inbox/m.txt", "billing"), "billing/m.txt")
        self.assertEqual(folder.move("inbox/m.txt", "billing"), "billing/m.txt")
        self.assertEqual(backend.files, {"/w/c/billing/m.txt": b"x"})
        with self.assertRaises(FileNotFoundError):  # neither the source nor the target: still an error
            folder.move("inbox/other.txt", "billing")

    def test_remote_move_of_a_folder_is_not_a_file(self):
        backend = FakeBackend("/b")
        folder = ChatFolder(backend, "/b", "sandbox")
        backend.dirs.add("/b/inbox")
        backend.files["/b/inbox"] = b""  # the fake lists a folder as a path that exists
        with self.assertRaises(NodeFailed) as caught:
            folder.move("inbox", "billing")
        self.assertEqual(caught.exception.code, "not_a_file")
        self.assertEqual(caught.exception.message, "inbox is a folder, not a file")

    @unittest.skipUnless(shutil.which("sh"), "needs a POSIX sh")
    def test_remote_rerun_through_a_symlinked_folder_keeps_the_file_and_a_real_leftover_is_cleaned(self):
        class Shell:
            def __init__(self, cwd):
                self.cwd = cwd

            def execute(self, command, timeout=None):
                done = subprocess.run(["sh", "-c", command], cwd=self.cwd, capture_output=True, text=True)
                return reply(done.returncode, done.stdout + done.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "a" / "x.txt").write_text("only")
            try:
                (root / "b").symlink_to(root / "a", target_is_directory=True)
            except OSError:
                self.skipTest("no symlinks here")
            folder = ChatFolder(Shell(tmp), root.as_posix(), "sandbox")
            folder.move("a/x.txt", "b", recalled="b/x.txt")
            self.assertEqual([p.read_text() for p in (root / "a").iterdir()], ["only"])
            (root / "c").mkdir()
            (root / "a" / "y.txt").write_text("y")
            os.link(root / "a" / "y.txt", root / "c" / "y.txt")
            self.assertEqual(folder.move("a/y.txt", "c", recalled="c/y.txt"), "c/y.txt")
            self.assertFalse((root / "a" / "y.txt").exists())
            self.assertEqual((root / "c" / "y.txt").read_text(), "y")

    @unittest.skipUnless(shutil.which("sh"), "needs a POSIX sh")
    def test_remote_rerun_after_an_interrupted_move_drops_the_source(self):
        class Shell:
            def __init__(self, cwd):
                self.cwd = cwd

            def execute(self, command, timeout=None):
                done = subprocess.run(["sh", "-c", command], cwd=self.cwd, capture_output=True, text=True)
                return reply(done.returncode, done.stdout + done.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inbox").mkdir()
            (root / "billing").mkdir()
            (root / "inbox" / "m.txt").write_text("one")
            os.link(root / "inbox" / "m.txt", root / "billing" / "m.txt")
            folder = ChatFolder(Shell(tmp), root.as_posix(), "sandbox")
            self.assertEqual(folder.move("inbox/m.txt", "billing", recalled="billing/m.txt"), "billing/m.txt")
            self.assertFalse((root / "inbox" / "m.txt").exists())
            self.assertEqual(sorted(p.name for p in (root / "billing").iterdir()), ["m.txt"])
            # a different file at the recorded target: today's behaviour (a -2 name)
            (root / "inbox" / "m.txt").write_text("two")
            (root / "billing" / "m.txt").write_text("other")
            self.assertEqual(folder.move("inbox/m.txt", "billing", recalled="billing/m.txt"), "billing/m-2.txt")
            self.assertEqual((root / "billing" / "m.txt").read_text(), "other")
            # a symlink at the recorded target that points to the source: the source stays
            (root / "inbox" / "n.txt").write_text("n")
            (root / "billing" / "n.txt").symlink_to(root / "inbox" / "n.txt")
            moved = folder.move("inbox/n.txt", "billing", recalled="billing/n.txt")
            self.assertEqual(moved, "billing/n-2.txt")
            self.assertEqual((root / moved).read_text(), "n")
            # a real directory is refused
            (root / "dir").mkdir()
            with self.assertRaises(NodeFailed) as caught:
                folder.move("dir", "billing")
            self.assertEqual(caught.exception.code, "not_a_file")

    def test_move_already_there_is_a_noop_without_commands(self):
        backend = FakeBackend()
        self.assertEqual(ChatFolder(backend, "/b", "sandbox").move("to/m.txt", "to"), "to/m.txt")
        self.assertEqual(backend.commands, [])

    def test_commands_quote_hostile_names_as_one_word(self):
        for name in HOSTILE:
            with self.subTest(name=name):
                backend = FakeBackend()
                backend.files[f"/b/{name}"] = b"x"
                folder = ChatFolder(backend, "/b", "shared")
                folder.exists(name)
                folder.move(name, "to")
                folder.write_new(name, b"y")
                for command in backend.commands:
                    words = [w.removesuffix(";") for w in shlex.split(command)]  # "'x';" parses as "x;"
                    self.assertTrue(any(w in (name, f"to/{name}") for w in words) or "rm" in words or "mkdir" in words, command)
                    self.assertFalse([w for w in words if "touch" in w and w not in (name, f"to/{name}")], command)

    @unittest.skipUnless(shutil.which("sh"), "needs a POSIX sh")
    def test_hostile_names_run_through_a_real_shell_without_side_effects(self):
        class Shell:
            def __init__(self, cwd):
                self.cwd = cwd

            def execute(self, command, timeout=None):
                done = subprocess.run(["sh", "-c", command], cwd=self.cwd, capture_output=True, text=True)
                return reply(done.returncode, done.stdout + done.stderr)

            def upload_files(self, items):
                for path, data in items:
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    Path(path).write_bytes(data)
                return [FileUploadResponse(path=p, error=None) for p, _ in items]

            def download_files(self, paths):
                return [FileDownloadResponse(path=p, content=Path(p).read_bytes(), error=None) for p in paths]

        with tempfile.TemporaryDirectory() as tmp:
            folder = ChatFolder(Shell(tmp), Path(tmp).as_posix(), "sandbox")
            for name in [HOSTILE[0], HOSTILE[1], HOSTILE[3], HOSTILE[4]]:
                with self.subTest(name=name):
                    self.assertEqual(folder.write_new(name, b"1"), name)
                    self.assertEqual(folder.write_new(name, b"2"), name.replace(".md", "-2.md"))
                    self.assertTrue(folder.exists(name))
                    moved = folder.move(name, "sub folder")
                    self.assertEqual(moved, f"sub folder/{name}")
                    self.assertEqual(Path(tmp, moved).read_bytes(), b"1")
                    self.assertFalse(Path(tmp, name).exists())
            self.assertFalse(Path(tmp, "PWNED").exists())
            self.assertEqual([p.name for p in Path(tmp).iterdir() if p.name.startswith(".pipeline-")], [])

    @unittest.skipUnless(shutil.which("sh"), "needs a POSIX sh")
    def test_a_folder_at_the_target_name_counts_as_taken(self):
        class Shell:
            def __init__(self, cwd):
                self.cwd = cwd

            def execute(self, command, timeout=None):
                done = subprocess.run(["sh", "-c", command], cwd=self.cwd, capture_output=True, text=True)
                return reply(done.returncode, done.stdout + done.stderr)

            def upload_files(self, items):
                for path, data in items:
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    Path(path).write_bytes(data)
                return [FileUploadResponse(path=p, error=None) for p, _ in items]

        with tempfile.TemporaryDirectory() as tmp:
            folder = ChatFolder(Shell(tmp), Path(tmp).as_posix(), "sandbox")
            Path(tmp, "reports").mkdir()
            self.assertEqual(folder.write_new("reports", b"data"), "reports-2")
            self.assertEqual(Path(tmp, "reports-2").read_bytes(), b"data")
            self.assertEqual(list(Path(tmp, "reports").iterdir()), [])
            Path(tmp, "in").mkdir()
            Path(tmp, "in", "m.txt").write_bytes(b"mine")
            Path(tmp, "to", "m.txt").mkdir(parents=True)
            self.assertEqual(folder.move("in/m.txt", "to"), "to/m-2.txt")
            self.assertEqual(Path(tmp, "to", "m-2.txt").read_bytes(), b"mine")
            self.assertFalse(Path(tmp, "in", "m.txt").exists())
            self.assertEqual(list(Path(tmp, "to", "m.txt").iterdir()), [])

    def test_names_with_control_characters_are_refused(self):
        folder = ChatFolder(FakeBackend(), "/b", "sandbox")
        for bad in ("a\nb.md", "a\tb.md", "a\x7fb.md", "a\rb.md"):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(PathError):
                    folder.write_new(bad, b"x")
                with self.assertRaises(PathError):
                    folder.move("m.txt", bad)

    def test_write_loses_a_race_without_overwriting(self):
        backend = FakeBackend()
        backend.before_ln = lambda target: backend.files.setdefault(target, b"racer") if target == "/b/r.md" else None
        folder = ChatFolder(backend, "/b", "sandbox")
        self.assertEqual(folder.write_new("r.md", b"mine"), "r-2.md")
        self.assertEqual((backend.files["/b/r.md"], backend.files["/b/r-2.md"]), (b"racer", b"mine"))
        self.assertEqual([k for k in backend.files if ".pipeline-" in k], [])  # the temp file is gone

    def test_move_loses_a_race_without_overwriting(self):
        backend = FakeBackend()
        backend.files["/b/in/m.txt"] = b"mine"
        backend.before_ln = lambda target: backend.files.setdefault(target, b"racer") if target == "/b/to/m.txt" else None
        self.assertEqual(ChatFolder(backend, "/b", "sandbox").move("in/m.txt", "to"), "to/m-2.txt")
        self.assertEqual((backend.files["/b/to/m.txt"], backend.files["/b/to/m-2.txt"]), (b"racer", b"mine"))

    def test_exists_fails_closed(self):
        backend = FakeBackend()
        backend.fail_code = 1
        with self.assertRaises(NodeFailed) as caught:
            ChatFolder(backend, "/b", "sandbox").exists("m.txt")
        self.assertEqual(caught.exception.code, "folder_unavailable")
        self.assertIn("sandbox down", caught.exception.message)
        with self.assertRaises(NodeFailed):
            ChatFolder(backend, "/b", "sandbox").move("a/m.txt", "t")

    def test_failed_link_is_an_error(self):
        backend = FakeBackend()
        backend.fail_code = 2
        with self.assertRaises(OSError):
            ChatFolder(backend, "/b", "sandbox").write_new("n.txt", b"x")

    def test_shared_mode_runs_under_the_base(self):
        backend = FakeBackend("/work/uploads/u/c")
        backend.files["/work/uploads/u/c/m.txt"] = b"x"
        ChatFolder(backend, "/work/uploads/u/c", "shared").move("m.txt", "billing")
        self.assertTrue(all(c.startswith(f"cd {shlex.quote('/work/uploads/u/c')} && ") for c in backend.commands))

    def test_folder_for_uses_the_service_base_and_backend(self):
        backend = FakeBackend("/w/c1")
        service = SimpleNamespace(mode="sandbox", backend_for=lambda chat: backend, base=lambda chat: f"/w/{chat}")
        folder_for(service, SimpleNamespace(chat="c1")).write_new("a.txt", b"x")
        self.assertEqual(backend.files["/w/c1/a.txt"], b"x")


class OpTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.backend = FakeBackend()
        self.folder = ChatFolder(self.backend, "/b", "sandbox")
        self.records = {}
        self.attachments = SimpleNamespace(
            user="u", store=SimpleNamespace(get=lambda user, chat, id: self.records.get((user, chat, id))),
            read_bytes=lambda record, chat=None: self.backend.files["/b/" + record["path"]])
        self.outputs = OutputStore(Path(tmp.name) / "out")
        self.ctx = OpContext(run_id="r1", node_id="n1", model=None, folder=self.folder,
                             deliver=partial(deliver_file, self.outputs, "u", "chat"),
                             attachments=self.attachments, chat="chat")

    def attach(self, id="a1", data=b"hello", markdown=None, sha=None):
        self.backend.files["/b/uploads/f.txt"] = data
        record = {"id": id, "name": "f.txt", "stored_name": "f.txt", "path": "uploads/f.txt", "kind": "txt",
                  "sha256": sha or hashlib.sha256(data).hexdigest(), "markdown": None}
        if markdown is not None:
            self.backend.files["/b/uploads/f.txt.md"] = markdown
            record["markdown"] = {"path": "uploads/f.txt.md", "sha256": hashlib.sha256(markdown).hexdigest()}
        self.records[("u", "chat", id)] = record
        return record

    def run_op(self, op, **args):
        return CATALOG[op].run(self.ctx, args)

    def test_read_text_attachment_uses_markdown_copy_and_checks_sha(self):
        self.attach(markdown=b"# md text")
        out = self.run_op("file.read_text@1", file="a1")
        self.assertEqual((out["text"], out["kind"], out["stem"], out["chars"]), ("# md text", "attachment", "f", 9))
        self.attach(id="a2", data=b"plain")
        self.assertEqual(self.run_op("file.read_text@1", file="a2")["text"], "plain")
        self.attach(id="a3", data=b"plain", sha="0" * 64)
        with self.assertRaisesRegex(NodeFailed, "changed since the run started"):
            self.run_op("file.read_text@1", file="a3")

    def test_read_text_unknown_attachment_and_chat_file(self):
        with self.assertRaisesRegex(NodeFailed, "not found in this chat"):
            self.run_op("file.read_text@1", file="a9")
        self.backend.files["/b/notes/n.md"] = b"ciao"
        out = self.run_op("file.read_text@1", file="notes/n.md")
        self.assertEqual((out["kind"], out["name"], out["text"]), ("chat_file", "n.md", "ciao"))
        with self.assertRaises(NodeFailed) as caught:
            self.run_op("file.read_text@1", file="../secret.txt")
        self.assertEqual(caught.exception.code, "bad_path")

    def test_read_text_limit(self):
        self.attach(data=b"x" * 200_001)
        with self.assertRaisesRegex(NodeFailed, "PIPELINE_TEXT_MAX"):
            self.run_op("file.read_text@1", file="a1")
        self.attach(data=b"x" * 200_000)
        self.assertEqual(self.run_op("file.read_text@1", file="a1")["chars"], 200_000)

    def test_attachment_move_is_a_copy(self):
        record = self.attach()
        out = self.run_op("file.move@1", file="a1", to_folder="review")
        self.assertEqual(out, {"path": "review/f.txt", "copied": True})
        self.assertEqual(self.attachments.read_bytes(record), b"hello")
        self.assertEqual(self.backend.files["/b/review/f.txt"], b"hello")

    def memo_ctx(self):
        memo = {}
        self.ctx.memo_set = lambda value: memo.update(value) or True
        self.ctx.memo_get = lambda: dict(memo) or None
        return memo

    def test_a_rerun_move_returns_the_target_the_first_run_chose(self):
        memo = self.memo_ctx()
        self.backend.files.update({"/b/inbox/m.txt": b"new", "/b/billing/m.txt": b"unrelated"})
        self.assertEqual(self.run_op("file.move@1", file="inbox/m.txt", to_folder="billing"),
                         {"path": "billing/m-2.txt"})
        self.assertEqual(memo, {"target": "billing/m-2.txt"})
        # a crash after the move, then a re-run: the source is gone and an unrelated billing/m.txt is there
        self.assertEqual(self.run_op("file.move@1", file="inbox/m.txt", to_folder="billing"),
                         {"path": "billing/m-2.txt"})
        self.assertEqual(self.backend.files["/b/billing/m.txt"], b"unrelated")

    def test_a_rerun_move_with_no_record_still_checks_the_plain_name(self):
        self.memo_ctx()
        self.backend.files["/b/billing/m.txt"] = b"x"
        self.assertEqual(self.run_op("file.move@1", file="inbox/m.txt", to_folder="billing"),
                         {"path": "billing/m.txt"})
        del self.backend.files["/b/billing/m.txt"]
        with self.assertRaisesRegex(NodeFailed, "not in the chat folder") as caught:
            self.run_op("file.move@1", file="inbox/m.txt", to_folder="billing")
        self.assertEqual(caught.exception.code, "move_failed")

    def test_a_recorded_target_that_is_not_there_fails(self):
        memo = self.memo_ctx()
        memo["target"] = "billing/m-2.txt"
        self.backend.files["/b/billing/m.txt"] = b"unrelated"
        with self.assertRaises(NodeFailed) as caught:
            self.run_op("file.move@1", file="inbox/m.txt", to_folder="billing")
        self.assertEqual(caught.exception.code, "move_failed")

    def test_move_rejects_an_escaping_folder(self):
        self.attach()
        for file in ("a1", "x/y.txt"):
            with self.assertRaises(NodeFailed):
                self.run_op("file.move@1", file=file, to_folder="../out")

    def test_write_never_overwrites_and_writes_json(self):
        self.assertEqual(self.run_op("file.write@1", path="r.md", content="a")["path"], "r.md")
        out = self.run_op("file.write@1", path="r.md", content={"k": 1})
        self.assertEqual(out["path"], "r-2.md")
        self.assertEqual(json.loads(self.backend.files["/b/r-2.md"]), {"k": 1})
        with self.assertRaises(NodeFailed):
            self.run_op("file.write@1", path="../r.md", content="a")

    def test_deliver_uses_the_key_and_the_send_file_checks(self):
        out1 = self.run_op("file.deliver@1", name="t.md", content="# hi")
        out2 = self.run_op("file.deliver@1", name="t.md", content="# hi")
        self.assertEqual(out1["artifact"]["version"], out2["artifact"]["version"])
        self.ctx.node_id = "n2"
        self.assertEqual(self.run_op("file.deliver@1", name="t.md", content="# hi")["artifact"]["version"], 2)
        self.ctx.node_id = "n3"
        self.assertEqual(self.run_op("file.deliver@1", name="../x.md", content="# hi")["artifact"]["name"], "x.md")
        self.ctx.node_id = "n4"
        with self.assertRaisesRegex(NodeFailed, "Not sent"):
            self.run_op("file.deliver@1", name="e.md", content="")
        self.assertIn("file_output", CATALOG["file.deliver@1"].needs)

    def test_deliver_file_strips_outside_fields(self):
        data = docx("<w:p>" + complex_field(" INCLUDEPICTURE x ") + "</w:p>")
        delivered = deliver_file(self.outputs, "u", "chat", "../d.docx", data, key="pipeline:r:n")
        self.assertEqual(delivered.saved.name, "d.docx")
        self.assertEqual(delivered.removed, ["INCLUDEPICTURE"])
        with self.assertRaises(DeliveryRefused):
            deliver_file(self.outputs, "u", "chat", "bad", b"x")


if __name__ == "__main__":
    unittest.main()
