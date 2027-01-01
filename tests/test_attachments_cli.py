import contextlib
import os
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import HumanMessage
from support.images import images_in, picture

from deep_agents_demo.features.attachments.service import AttachError
from deep_agents_demo.features.images.uploads import Uploads, _is_bare_name, file_paths
from deep_agents_demo.ui.cli.session import ChatSession


class FakeAttachments:
    """Stands in for the Attachments service: records what it was asked to attach."""
    mode = "sandbox"

    def __init__(self, error=None):
        self.error, self.records, self.paths, self.base = error, [], [], "/w"

    def note(self, record, chat=None):
        """Rendered when asked, from the record and wherever the chat's folder is now."""
        return f"[Attached file {record['id']}: {record['name']} at {self.base}/uploads/{record['name']}]"

    def attach(self, path, on_convert=None):
        if isinstance(self.error, BaseException):
            raise self.error
        if self.error:
            raise AttachError(self.error)
        if on_convert is not None and str(path).endswith(".pdf"):
            on_convert(Path(path).name)
        self.paths.append(str(path))
        name = Path(path).name
        n = len(self.records) + 1
        kind = Path(path).suffix.lstrip(".").upper()
        record = {"id": f"a{n}", "name": name, "kind": kind.lower(), "bytes": 2150, "markdown": None}
        if name.endswith(".pdf"):
            record["markdown"] = {"status": "ok", "warnings": [], "path": f"uploads/{name}.md", "bytes": 10}
        self.records.append(record)
        return record

    def list(self):
        return self.records


class AttachCliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.said = []

    def session(self, service="fake", uploads=None):
        service = FakeAttachments() if service == "fake" else service
        self.service = service
        return ChatSession(chats=None, current="c", say=self.said.append, attachments=service, uploads=uploads)

    def file(self, name, data=b"a,b\n1,2\n"):
        path = self.root / name
        path.write_bytes(data)
        return path

    def text(self, content):
        return content if isinstance(content, str) else content[0]["text"]

    def test_attach_confirms_and_the_next_message_carries_the_note(self):
        session = self.session()
        session.handle(f"/attach {self.file('d.csv')}")
        self.assertEqual(self.said[0], f"Attached d.csv (CSV, 2.1 KB) from {(self.root / 'd.csv').resolve()}.")
        content = session.content("plot it")
        self.assertIn("[Attached file a1: d.csv at /w/uploads/d.csv]", self.text(content))
        self.assertTrue(self.text(content).startswith("plot it"))
        self.assertEqual(session.content("again"), "again", "sent once")

    def test_confirmation_says_whether_readable_text_is_ready(self):
        session = self.session()
        session.handle(f"/attach {self.file('r.pdf', b'%PDF- x')}")
        where = (self.root / "r.pdf").resolve()
        self.assertEqual(self.said[1], f"Attached r.pdf (PDF, 2.1 KB) from {where}; readable text ready.")
        self.service.records[0]["markdown"] = {"status": "failed", "warnings": ["timed out after 300 s"]}
        self.service.attach = lambda path, on_convert=None: self.service.records[0]
        session.handle(f"/attach {self.root / 'r.pdf'}")
        self.assertEqual(self.said[3], f"Attached r.pdf (PDF, 2.1 KB) from {where}; "
                                       "no readable text: timed out after 300 s.")

    def test_confirmation_uses_the_display_safe_name(self):
        service = FakeAttachments()
        service.attach = lambda path, on_convert=None: {"id": "a1", "name": "x\u0007[y].csv", "kind": "csv", "bytes": 5,
                                       "markdown": None, "note": "n"}
        session = self.session(service)
        session.handle(f"/attach {self.file('d.csv')}")
        self.assertEqual(self.said[0], f"Attached x__y_.csv (CSV, 5 B) from {(self.root / 'd.csv').resolve()}.")

    def test_two_attachments_give_two_notes_in_order(self):
        session = self.session()
        session.handle(f"/attach {self.file('a.csv')}")
        session.handle(f'/attach "{self.file("b.csv")}"')
        text = self.text(session.content("go"))
        self.assertLess(text.index("file a1: a.csv"), text.index("file a2: b.csv"))

    def test_an_attach_error_says_why_and_nothing_is_pending(self):
        session = self.session(FakeAttachments(error="d.csv is larger than 50 MB"))
        session.handle(f"/attach {self.file('d.csv')}")
        self.assertEqual(self.said[0], "Not attached: d.csv is larger than 50 MB.")
        self.assertEqual(session.content("go"), "go")

    def test_without_a_sandbox_no_download_is_announced(self):
        attachments = FakeAttachments()
        attachments.mode = "local"
        session = self.session(attachments)
        session.handle(f"/attach {self.file('r.pdf', b'%PDF- x')}")
        self.assertEqual(self.said[0], "Converting r.pdf to readable text…")

    def test_a_converted_file_says_it_is_converting_before_the_conversion(self):
        session = self.session()
        session.handle(f"/attach {self.file('r.pdf', b'%PDF- x')}")
        self.assertEqual(self.said[0], "Converting r.pdf to readable text "
                                       "(the first time in a chat downloads the converter)…")
        self.assertTrue(self.said[1].startswith("Attached r.pdf"))
        self.said.clear()
        session.handle(f"/attach {self.file('d.csv')}")
        self.assertEqual(len(self.said), 2)  # confirmation and the next-message line only

    def test_ctrl_c_or_a_crash_while_attaching_is_reported_and_the_session_lives(self):
        for error, why in ((KeyboardInterrupt(), "stopped by Ctrl+C"), (RuntimeError("boom"), "boom"),
                           (OSError(), "OSError")):
            with self.subTest(why=why):
                self.said.clear()
                session = self.session(FakeAttachments(error=error))
                self.assertFalse(session.attach(self.file("d.csv")))
                self.assertEqual(self.said, [f"Not attached: {why}."])
                self.assertEqual(session.pending, [])
                self.said.clear()
                text = session.content(f"read {self.root / 'd.csv'} now")  # the auto-attach path
                self.assertEqual(self.said, [f"Not attached: {why}."])
                self.assertEqual(text, f"read {self.root / 'd.csv'} now")

    def test_notes_are_made_when_the_message_is_sent_from_the_current_folder(self):
        session = self.session()
        session.handle(f"/attach {self.file('d.csv')}")
        self.assertEqual(session.pending, [(None, self.service.records[0])])  # records, not note strings
        self.service.base = "/w/renamed"  # /rename moved the chat's folder
        self.assertIn("at /w/renamed/uploads/d.csv", self.text(session.content("go")))

    def test_a_path_with_spaces_in_a_message_is_attached(self):
        session = self.session()
        path = self.file("sales report.csv")
        text = self.text(session.content(f'summarise "{path}" please'))
        self.assertEqual(self.service.paths, [str(path)])
        self.assertIn("file a1: sales report.csv", text)

    def test_a_bare_file_name_attaches_only_for_images(self):
        session = self.session()
        self.file("README.md", b"# hi")
        self.file("data.csv")
        picture(self.root / "shot.png")
        with self.cwd(self.root):
            self.assertEqual(session.content("update README.md and data.csv"), "update README.md and data.csv")
            self.assertEqual(self.service.paths, [])
            session.content("look at shot.png")
        self.assertEqual(self.service.paths, ["shot.png"])

    def test_a_file_name_written_as_a_path_or_quoted_attaches(self):
        for written in ("./README.md", '"README.md"', "'README.md'", "(./README.md)", "sub/../README.md"):
            session = self.session()
            self.file("README.md", b"# hi")
            (self.root / "sub").mkdir(exist_ok=True)
            with self.cwd(self.root):
                session.content(f"update {written} now")
            self.assertEqual(len(self.service.paths), 1, written)

    def test_an_absolute_path_attaches(self):
        session = self.session()
        path = self.file("x.csv")
        session.content(f"read {path}.")
        self.assertEqual(self.service.paths, [str(path)])

    def test_a_windows_drive_path_counts_as_a_path(self):
        self.assertTrue(_is_bare_name("README.md"))
        for written in ("C:data.csv", r"C:\data\x.csv", "C:/data/x.csv", "./a.md", r"..\a.md"):
            self.assertFalse(_is_bare_name(written), written)

    def test_a_url_is_never_attached(self):
        session = self.session()
        self.assertEqual(session.content("see https://x/y.pdf and \"https://x/z.csv\""),
                         "see https://x/y.pdf and \"https://x/z.csv\"")
        self.assertEqual(self.service.paths, [])

    @contextlib.contextmanager
    def cwd(self, folder):
        before = os.getcwd()
        os.chdir(folder)
        try:
            yield
        finally:
            os.chdir(before)

    def test_attach_of_an_image_whose_storing_failed_does_not_say_it_goes_as_a_file(self):
        session = self.session(FakeAttachments(error="sandbox is down"), uploads=Uploads(self.root, "alice"))
        session.handle(f"/attach {picture(self.root / 'a.png')}")
        self.assertIn("Not stored as a file: sandbox is down.", self.said)
        self.assertEqual(self.said[-1], "The image will be sent with your next message.")

    def test_pending_attachments_are_dropped_with_a_note_when_the_chat_changes(self):
        session = self.session()
        session.handle(f"/attach {self.file('a.csv')}")
        session.handle(f"/attach {self.file('b.csv')}")
        self.said.clear()
        session._enter("other", "Switched to 'other'.")
        self.assertEqual(self.said, ["Dropped 2 attachment(s) not yet sent: they belonged to the previous chat.",
                                     "Switched to 'other'."])
        self.assertEqual(session.content("hi"), "hi")
        self.assertEqual(len(self.service.records), 2, "the files and records stay in the previous chat")

    def test_changing_chat_with_nothing_pending_says_nothing_extra(self):
        session = self.session()
        session._enter("other", "Switched.")
        self.assertEqual(self.said, ["Switched."])

    def test_unquoted_paths_and_every_listed_extension_are_found(self):
        names = ["a.pdf", "a.docx", "a.xlsx", "a.pptx", "a.doc", "a.xls", "a.ppt", "a.rtf", "a.odt", "a.ods", "a.odp",
                 "a.csv", "a.tsv", "a.txt", "a.md", "a.json", "a.html"]
        paths = [str(self.file(n, b"x")) for n in names]
        self.assertEqual(file_paths(" ".join(paths)), paths)

    def test_a_path_that_does_not_exist_stays_text(self):
        session = self.session()
        self.assertEqual(session.content(f"read {self.root / 'nope.csv'}"), f"read {self.root / 'nope.csv'}")
        self.assertEqual(self.service.paths, [])

    def test_an_image_goes_inline_and_is_stored(self):
        session = self.session(uploads=Uploads(self.root, "alice"))
        png = picture(self.root / "a.png")
        content = session.content(f"look at {png}")
        self.assertEqual(len(images_in(HumanMessage(content=content))), 1)
        self.assertIn("[Attached image: /uploads/alice/", self.text(content))
        self.assertIn("[Attached file a1: a.png", self.text(content))
        self.assertEqual(self.service.paths, [str(png)])

    def test_an_image_stays_inline_when_storing_it_fails(self):
        session = self.session(FakeAttachments(error="sandbox is down"), uploads=Uploads(self.root, "alice"))
        png = picture(self.root / "a.png")
        content = session.content(f"look at {png}")
        self.assertEqual(len(images_in(HumanMessage(content=content))), 1)
        self.assertIn("Not stored as a file: sandbox is down.", self.said)

    def test_an_image_alone_is_stored_when_the_image_flow_is_off(self):
        session = self.session()
        text = self.text(session.content(f"look at {picture(self.root / 'a.png')}"))
        self.assertIn("[Attached file a1: a.png", text)

    def test_attachments_lists_the_records(self):
        session = self.session()
        session.handle(f"/attach {self.file('d.csv')}")
        session.handle(f"/attach {self.file('r.pdf', b'%PDF- x')}")
        self.said.clear()
        session.handle("/attachments")
        lines = self.said[0].splitlines()
        self.assertEqual(lines[0].split(), ["id", "name", "kind", "size", "text"])
        self.assertEqual(lines[1].split(), ["a1", "d.csv", "csv", "2.1", "KB", "-"])
        self.assertEqual(lines[2].split(), ["a2", "r.pdf", "pdf", "2.1", "KB", "ok"])

    def test_attachments_with_none_says_so(self):
        session = self.session()
        session.handle("/attachments")
        self.assertEqual(self.said, ["No files attached in this chat."])

    def test_without_a_service_files_cannot_be_attached(self):
        session = self.session(None)
        session.handle(f"/attach {self.file('d.csv')}")
        self.assertEqual(self.said, ["Files can't be attached here."])
        session.handle("/attachments")
        self.assertEqual(self.said[-1], "Files can't be attached here.")

    def test_attach_without_a_path_shows_usage(self):
        session = self.session()
        session.handle("/attach")
        self.assertIn("Usage: /attach PATH", self.said[0])


if __name__ == "__main__":
    unittest.main()
