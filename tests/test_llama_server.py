"""The local embedding model: settings, labels, and the program's whole life (with a stand-in program)."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from deep_agents_demo.config import Settings, SettingsError
from deep_agents_demo.providers import llama_server
from deep_agents_demo.providers.embeddings import CompatibleEmbeddings
from deep_agents_demo.providers.llama_server import LlamaServer, LocalModelError, find_program, local_server

FAKE = str(Path(__file__).parent / "support" / "fake_llama_server.py")


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "my-model.gguf"

    def server(self, mode="ok", **options):
        self.model.write_text(mode)
        server = LlamaServer("unused", str(self.model), **options)
        server.command[:1] = [sys.executable, FAKE]
        self.addCleanup(server.close)
        return server

    def seen(self):
        return [json.loads(line) for line in self.model.with_suffix(".seen").read_text("utf-8").splitlines()]


class ServerTests(Folder):
    def test_it_answers_with_the_labels(self):
        embed = CompatibleEmbeddings("m", None, "", "local", client=self.server())
        self.assertEqual([1.0, 0.0], embed.embed_query("where do I live?"))
        self.assertEqual(2, len(embed.embed_documents(["lives in Milan", "has a dog"])))
        first, second = self.seen()
        self.assertEqual(["task: search result | query: where do I live?"], first["texts"])
        self.assertEqual(["title: none | text: lives in Milan", "title: none | text: has a dog"], second["texts"])
        self.assertEqual(first["pid"], second["pid"])

    def test_it_is_closed_to_others_and_gets_no_keys(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "made-up", "EMBEDDING_API_KEY": "made-up"}):
            self.server().create(model="m", input=["x"])
        [seen] = self.seen()
        self.assertEqual("127.0.0.1", seen["args"][seen["args"].index("--host") + 1])
        self.assertNotIn("OPENAI_API_KEY", seen["env"])
        self.assertNotIn("EMBEDDING_API_KEY", seen["env"])
        self.assertFalse([a for a in seen["args"] if "key" in a.lower()], "a key in the arguments is public")

    def test_a_proxy_never_sees_the_texts(self):
        proxies = dict.fromkeys(("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"), "http://127.0.0.1:9")
        with mock.patch.dict(os.environ, {**proxies, "NO_PROXY": "", "no_proxy": ""}):
            self.server().create(model="m", input=["x"])
        self.assertEqual(["x"], self.seen()[0]["texts"])

    def test_start_does_not_wait(self):
        server = self.server("slow")
        began = time.monotonic()
        server.start()
        self.assertLess(time.monotonic() - began, 0.9)
        server.create(model="m", input=["x"])
        self.assertEqual(1, len(self.seen()))

    def test_close_stops_the_program(self):
        server = self.server()
        server.create(model="m", input=["x"])
        server.close()
        self.assertIsNotNone(server._process.poll())
        with self.assertRaisesRegex(LocalModelError, "closed"):
            server.create(model="m", input=["x"])

    def test_close_does_not_wait_for_a_model_that_loads(self):
        server, errors = self.server("slow"), []

        def ask():
            try:
                server.create(model="m", input=["x"])
            except Exception as error:
                errors.append(error)
        thread = threading.Thread(target=ask)
        thread.start()
        time.sleep(0.4)
        server.close()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], LocalModelError)

    def test_a_broken_model_says_why(self):
        with self.assertRaisesRegex(LocalModelError, "this is not a model"):
            self.server("broken").create(model="m", input=["x"])

    def test_it_is_started_once_more_and_then_given_up(self):
        server = self.server("once")
        for _ in range(2):
            server.create(model="m", input=["x"])
            server._process.wait(5)
        self.assertEqual(2, len({line["pid"] for line in self.seen()}))
        with self.assertRaisesRegex(LocalModelError, "stopped by itself"):
            server.create(model="m", input=["x"])

    def test_a_model_never_ready_ends_the_wait(self):
        with self.assertRaisesRegex(LocalModelError, "not ready"):
            self.server("slow", ready_seconds=0.3).create(model="m", input=["x"])

    def test_cpu_uses_no_card(self):
        self.assertIn("none", self.server(device="cpu").command)
        self.assertNotIn("--device", self.server().command)

    def test_has_card(self):
        for text, expected in (("Available devices:\n  (none)\n", False), ("Available devices:\n", False),
                               ("log line\nAvailable devices:\n  CUDA0: RTX 4050 (6140 MiB, 3591 MiB free)", True), ("", False)):
            with self.subTest(text=text), mock.patch.object(llama_server.subprocess, "run") as run:
                run.return_value = mock.Mock(stdout=text, stderr="")
                self.assertEqual(expected, llama_server.has_card("x"))


class SettingsTests(Folder):
    def test_a_model_file_wins_over_what_a_hosted_provider_left(self):
        s = Settings.from_env({"EMBEDDING_PROVIDER": "local", "EMBEDDING_MODEL_FILE": str(self.model),
                               "EMBEDDING_BASE_URL": "https://integrate.api.nvidia.com/v1", "OPENAI_API_KEY": "k",
                               "OPENAI_BASE_URL": "https://integrate.api.nvidia.com/v1",
                               "EMBEDDING_API_KEY": "old", "EMBEDDING_MODEL": "nvidia/x"})
        self.assertEqual(("my-model", "", None, 768), (s.embeddings.model, s.embeddings.base_url,
                                                       s.embeddings.api_key, s.embeddings.dimensions))
        self.assertIsNone(s.embedding_key_problem())

    def test_without_a_file_only_this_computer_is_accepted(self):
        for url in ("", "https://integrate.api.nvidia.com/v1", "http://localhost.evil.example/v1", "http://192.168.1.5/v1"):
            with self.subTest(url=url), self.assertRaisesRegex(SettingsError, "EMBEDDING_MODEL_FILE"):
                Settings.from_env({"EMBEDDING_PROVIDER": "local", "EMBEDDING_BASE_URL": url})
        s = Settings.from_env({"EMBEDDING_PROVIDER": "local", "EMBEDDING_BASE_URL": "http://127.0.0.1:8080/v1"})
        self.assertEqual("local", s.embeddings.api_key)

    def test_other_providers_are_as_before(self):
        s = Settings.from_env({"OPENAI_API_KEY": "k", "EMBEDDING_MODEL_FILE": "x.gguf"}).embeddings
        self.assertEqual(("text-embedding-3-small", 1536, None), (s.model, s.dimensions, s.model_file))

    def test_what_is_missing_is_named(self):
        s = Settings.from_env({"EMBEDDING_PROVIDER": "local", "EMBEDDING_MODEL_FILE": str(self.model),
                               "LLAMA_SERVER": sys.executable}).embeddings
        with self.assertRaisesRegex(SettingsError, "EMBEDDING_MODEL_FILE"):
            local_server(s)
        with self.assertRaisesRegex(SettingsError, "LLAMA_SERVER"):
            find_program("no/such/program")
        with mock.patch.object(llama_server.shutil, "which", return_value=None), \
                mock.patch.object(Path, "home", return_value=self.model.parent), \
                self.assertRaisesRegex(SettingsError, "Install llama.cpp"):
            find_program(None)
        self.model.write_text("ok")
        with mock.patch.object(llama_server, "has_card", return_value=False), \
                self.assertRaisesRegex(SettingsError, "no graphics card"):
            local_server(Settings.from_env({"EMBEDDING_PROVIDER": "local", "EMBEDDING_MODEL_FILE": str(self.model),
                                            "LLAMA_SERVER": sys.executable, "EMBEDDING_DEVICE": "gpu"}).embeddings)


if __name__ == "__main__":
    unittest.main()
