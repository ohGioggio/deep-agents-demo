"""Pipelines: the chat folder (confined paths), the file ops, and the shared delivery."""
import hashlib
import json
import shlex
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace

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
    """A sandbox: files in a dict, ``execute`` recorded (``[ -e path ]`` answered from the dict)."""

    def __init__(self):
        self.files, self.commands, self.mv_code = {}, [], 0

    def download_files(self, paths):
        return [FileDownloadResponse(path=p, content=self.files.get(p),
                                     error=None if p in self.files else "file_not_found") for p in paths]

    def upload_files(self, items):
        for path, data in items:
            self.files[path] = data
        return [FileUploadResponse(path=p, error=None) for p, _ in items]

    def execute(self, command, timeout=None):
        self.commands.append(command)
        if "[ -e " in command:
            path = shlex.split(command.split("[ -e ", 1)[1].split(" ]", 1)[0])[0]
            return reply(0 if any(k.endswith("/" + path) for k in self.files) else 1)
        if "mv -n" in command:
            return reply(self.mv_code, "boom" if self.mv_code else "")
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

    def test_write_never_overwrites(self):
        self.assertEqual(self.folder.write_new("r.md", b"a"), "r.md")
        self.assertEqual(self.folder.write_new("r.md", b"b"), "r-2.md")
        self.assertEqual(self.folder.read("r.md"), b"a")
        self.assertTrue(self.folder.exists("r-2.md"))


class RemoteFolderTests(unittest.TestCase):
    def test_sandbox_move_uses_mv_without_overwrite(self):
        backend = FakeBackend()
        backend.files["/w/c/inbox/m.txt"] = b"x"
        folder = ChatFolder(backend, "/w/c", "sandbox")
        self.assertEqual(folder.move("inbox/m.txt", "billing"), "billing/m.txt")
        self.assertIn("mv -n -- 'inbox/m.txt' 'billing/m.txt'", backend.commands[-1])
        self.assertNotIn("cd ", backend.commands[-1])

    def test_quoting_keeps_odd_names_one_argument(self):
        backend = FakeBackend()
        backend.files["/w/c/in/a b;rm.txt"] = b"x"
        ChatFolder(backend, "/w/c", "sandbox").move("in/a b;rm.txt", "to")
        self.assertIn("mv -n -- 'in/a b;rm.txt' 'to/a b;rm.txt'", backend.commands[-1])

    def test_shared_mode_move_uses_execute_under_the_shared_base(self):
        backend = FakeBackend()
        backend.files["/work/uploads/u/c/m.txt"] = b"x"
        ChatFolder(backend, "/work/uploads/u/c", "shared").move("m.txt", "billing")
        self.assertIn("cd '/work/uploads/u/c' && ", backend.commands[-1])
        self.assertIn("mv -n -- 'm.txt' 'billing/m.txt'", backend.commands[-1])

    def test_failed_mv_is_an_error(self):
        backend = FakeBackend()
        backend.files["/b/m.txt"] = b"x"
        backend.mv_code = 1
        with self.assertRaises(OSError):
            ChatFolder(backend, "/b", "sandbox").move("m.txt", "t")

    def test_folder_for_uses_the_service_base_and_backend(self):
        backend = FakeBackend()
        service = SimpleNamespace(mode="sandbox", backend_for=lambda chat: backend, base=lambda chat: f"/w/{chat}")
        folder_for(service, SimpleNamespace(chat="c1")).write_new("a.txt", b"x")
        self.assertIn("/w/c1/a.txt", backend.files)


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
