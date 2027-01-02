"""The voice files: downloaded after a yes, checked, and never left half done."""
import gzip
import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import httpx

from deep_agents_demo.config import Paths, Settings
from deep_agents_demo.features.voice import VoiceError, download
from deep_agents_demo.features.voice.download import FILES, VoiceFile, fetch, missing, read
from deep_agents_demo.ui.cli import commands


def made(name, content, unpacked=None, url=None):
    return VoiceFile(name, url or f"https://files.example/{name}", len(content), hashlib.sha256(content).hexdigest(),
                     len(content) if unpacked is None else unpacked)


PROGRAM, PACK = b"program", gzip.compress(b"words" * 100)
GOOD = (made("a.wasm", PROGRAM), made("b.gz", PACK, 500))


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "models" / "tinyasr"
        self.asked = []
        self.answers = {"/a.wasm": PROGRAM, "/b.gz": PACK}

    def client(self):
        def respond(request):
            self.asked.append(str(request.url))
            answer = self.answers[request.url.path]
            if isinstance(answer, Exception):
                raise answer
            return answer if isinstance(answer, httpx.Response) else httpx.Response(200, stream=httpx.ByteStream(answer))
        return httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=True)

    def left(self):
        return sorted(p.name for p in self.folder.iterdir()) if self.folder.is_dir() else []

    def test_what_is_missing_is_fetched_and_read_back(self):
        fetch(self.folder, self.client(), GOOD)
        self.assertEqual(["a.wasm", "b.gz"], self.left())
        self.assertEqual([PROGRAM, b"words" * 100], read(self.folder, GOOD))
        self.asked.clear()
        fetch(self.folder, self.client(), GOOD)
        self.assertEqual([], self.asked)

    def test_a_bad_answer_leaves_nothing(self):
        cases = {"other content": b"PROGRAM", "too long": PROGRAM * 1000, "too short": b"pro",
                 "cut": httpx.ReadError("cut"), "not found": httpx.Response(404)}
        for name, answer in cases.items():
            with self.subTest(name):
                self.answers["/a.wasm"] = answer
                with self.assertRaises(VoiceError):
                    fetch(self.folder, self.client(), GOOD)
                self.assertEqual([], self.left())

    def test_a_full_disk_leaves_nothing(self):
        with mock.patch.object(download.os, "replace", side_effect=OSError(28, "No space left on device")), \
                self.assertRaisesRegex(VoiceError, "No space left"):
            fetch(self.folder, self.client(), GOOD)
        self.assertEqual([], self.left())

    def test_a_file_that_unpacks_to_more_is_refused(self):
        with self.assertRaisesRegex(VoiceError, "unpacked"):
            fetch(self.folder, self.client(), (made("b.gz", PACK, 499),))
        self.assertEqual([], self.left())

    def test_only_https_also_after_a_redirect(self):
        self.answers["/a.wasm"] = httpx.Response(302, headers={"location": "http://files.example/b.gz"})
        with self.assertRaisesRegex(VoiceError, "https"):
            fetch(self.folder, self.client(), GOOD)
        self.assertEqual(["https://files.example/a.wasm"], self.asked)

    def test_a_damaged_file_is_found_when_read(self):
        fetch(self.folder, self.client(), GOOD)
        (self.folder / "a.wasm").write_bytes(b"PROGRAM")
        self.assertEqual([], missing(self.folder, GOOD))  # same size
        with self.assertRaisesRegex(VoiceError, "--setup-voice"):
            read(self.folder, GOOD)

    def test_the_real_list_names_exact_versions(self):
        for file in FILES:
            self.assertRegex(file.url, r"^https://.*/[0-9a-f]{40}/")
            self.assertTrue(file.url.endswith(file.name))

    def setup_voice(self, answer, **values):
        out, settings = io.StringIO(), Settings(chat=mock.Mock(), paths=Paths(data=self.folder.parents[1]))
        questions = []

        def ask(question):
            questions.append(question)
            if isinstance(answer, type):
                raise answer
            return answer
        with redirect_stdout(out), redirect_stderr(out), \
                mock.patch.object(download, "FILES", GOOD), \
                mock.patch.object(download.missing, "__defaults__", (GOOD, False)), \
                mock.patch.object(download.fetch, "__defaults__", (None, GOOD, print)):
            commands.setup_voice(settings, ask=ask, client=self.client(), **values)
        return out.getvalue(), questions

    def test_the_command_repairs_a_damaged_file(self):
        self.setup_voice("y")
        (self.folder / "a.wasm").write_bytes(b"PROGRAM")  # same size
        self.asked.clear()
        out, _ = self.setup_voice("y")
        self.assertIn("a.wasm is ready", out)
        self.assertEqual(["https://files.example/a.wasm"], self.asked)
        read(self.folder, GOOD)

    def test_the_command_asks_first(self):
        for answer in ("", "n", EOFError):
            out, questions = self.setup_voice(answer)
            self.assertIn("files.example", out)
            self.assertIn("Nothing was downloaded", out)
            self.assertEqual(1, len(questions))
        self.assertEqual([], self.asked)
        self.assertIn("ready", self.setup_voice("y")[0])
        self.assertEqual(["a.wasm", "b.gz"], self.left())
        self.assertEqual([], self.setup_voice("n")[1])  # nothing left to ask about


if __name__ == "__main__":
    unittest.main()
