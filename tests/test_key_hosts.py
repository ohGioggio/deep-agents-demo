"""The chat key goes to embeddings and memory only on the chat's own scheme, host and port."""
import dataclasses
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deep_agents_demo.config import Paths, Settings
from deep_agents_demo.features.memory.service import make_memory
from deep_agents_demo.providers.chat import chat_model, memory_chat_model
from deep_agents_demo.providers.embeddings import CompatibleEmbeddings
from deep_agents_demo.startup.resources import Resources, document_index, embeddings

KEY = "nvapi-CHAT-key-0123456789"
NVIDIA = "https://integrate.api.nvidia.com/v1"
OPENAI = "https://api.openai.com/v1"
BASE = {"OPENAI_API_KEY": KEY, "AGENT_MODEL": "m"}


def settings(chat_url=None, **env):
    return Settings.from_env({**BASE, **({"OPENAI_BASE_URL": chat_url} if chat_url else {}), **env})


def memory_key(s):
    return memory_chat_model(s).openai_api_key.get_secret_value()


# (chat URL, the other URL): the same scheme, host and port
SAME = [
    (None, None), (None, OPENAI), (None, "https://API.OPENAI.COM:443/v1/"), (OPENAI, None),
    (NVIDIA, NVIDIA), (NVIDIA, "https://integrate.api.nvidia.com/other"),
    ("http://localhost:8000/v1", "http://localhost:8000/embed"),
    ("http://local/v1", "http://LOCAL:80/v1"), ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
]
# (chat URL, the other URL): somewhere else, so the chat key stays
ELSEWHERE = [
    (NVIDIA, OPENAI), (None, NVIDIA), (NVIDIA, "http://integrate.api.nvidia.com/v1"),
    (NVIDIA, "https://integrate.api.nvidia.com:8443/v1"), (NVIDIA, "https://integrate.api.nvidia.com./v1"),
    (NVIDIA, "https://integrate.api.nvidia.com.evil.example/v1"),
    ("https://h.example:8000/v1", "http://h.example:8000/v1"),  # the scheme alone
    ("http://h.example:8000/v1", "https://h.example:8000/v1"),
    (NVIDIA, "https://integrate.api.nvidia.com@evil.example/v1"),
    (NVIDIA, "https://evil.example/https://integrate.api.nvidia.com/v1"),
    (NVIDIA, "integrate.api.nvidia.com/v1"), ("http://localhost:8000/v1", "http://localhost:8001/v1"),
    ("http://localhost:8000/v1", "http://127.0.0.1:8000/v1"), (OPENAI, "https://xn--pi-7kc.openai.com/v1"),
]


class SettingsKeyTests(unittest.TestCase):
    def test_the_same_scheme_host_and_port_reuse_the_chat_key(self):
        for chat_url, other in SAME:
            with self.subTest(chat=chat_url, other=other):
                s = settings(chat_url, **({"EMBEDDING_BASE_URL": other} if other else {}),
                             **({"MEMORY_BASE_URL": other} if other else {}))
                if other is None and chat_url not in (None, OPENAI):
                    continue
                self.assertEqual(embeddings(s).client.api_key, KEY)
                self.assertEqual(memory_key(s), KEY)

    def test_anywhere_else_never_gets_the_chat_key(self):
        for chat_url, other in ELSEWHERE:
            with self.subTest(chat=chat_url, other=other):
                s = settings(chat_url, EMBEDDING_BASE_URL=other, MEMORY_BASE_URL=other)
                self.assertIsNone(s.embeddings.api_key)
                self.assertIsNone(s.memory.api_key)
                with patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):  # the clients' own fallback
                    with self.assertRaisesRegex(ValueError, "EMBEDDING_API_KEY"):
                        embeddings(s)
                    with self.assertRaisesRegex(ValueError, "MEMORY_API_KEY"):
                        memory_chat_model(s)

    def test_a_blank_embedding_url_is_openai(self):
        s = settings(NVIDIA)
        self.assertIsNone(s.embeddings.api_key)
        self.assertEqual(s.memory.api_key, KEY)  # memory follows the chat's URL

    def test_a_memory_url_inherited_from_the_chat_keeps_the_key(self):
        for chat_url in ("localhost:8000/v1", NVIDIA, "http://local/v1"):
            with self.subTest(chat_url=chat_url):
                self.assertEqual(settings(chat_url).memory.api_key, KEY)

    def test_keys_of_their_own_work_anywhere(self):
        s = settings(NVIDIA, EMBEDDING_API_KEY="embed", MEMORY_API_KEY="mem",
                     MEMORY_BASE_URL="https://other.example/v1")
        self.assertEqual(embeddings(s).client.api_key, "embed")
        self.assertEqual(memory_key(s), "mem")

    def test_an_embeddings_client_is_never_built_on_the_environments_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": KEY}), self.assertRaisesRegex(ValueError, "EMBEDDING_API_KEY"):
            CompatibleEmbeddings("m", None, NVIDIA)

    def test_a_memory_built_by_hand_does_not_borrow_the_key_for_another_host(self):
        s = settings(NVIDIA)
        s = dataclasses.replace(s, memory=dataclasses.replace(s.memory, api_key=None,
                                                              base_url="https://other.example/v1"))
        with self.assertRaisesRegex(ValueError, "MEMORY_API_KEY"):
            memory_chat_model(s)


class ApiBaseTests(unittest.TestCase):
    """OPENAI_API_BASE moves the chat too (the client honours it), unless OPENAI_BASE_URL is set."""
    MINE = "https://my.host/v1"

    def test_the_chat_key_of_that_host_is_not_sent_to_openai(self):
        for blank in ({}, {"OPENAI_BASE_URL": "  "}):
            with self.subTest(blank=blank):
                s = settings(OPENAI_API_BASE=self.MINE, **blank)
                self.assertEqual(s.chat.base_url, self.MINE)
                self.assertIsNone(s.embeddings.api_key)
                with self.assertRaisesRegex(ValueError, "EMBEDDING_API_KEY"):
                    embeddings(s)
                self.assertEqual(str(chat_model(s).openai_api_base), self.MINE)
                memory = memory_chat_model(s)
                self.assertEqual((str(memory.openai_api_base), memory_key(s)), (self.MINE, KEY))

    def test_embeddings_on_that_host_reuse_it(self):
        client = embeddings(settings(OPENAI_API_BASE=self.MINE, EMBEDDING_BASE_URL=self.MINE)).client
        self.assertEqual((client.api_key, client.base_url.host), (KEY, "my.host"))

    def test_openai_base_url_wins(self):
        s = settings(NVIDIA, OPENAI_API_BASE=self.MINE, EMBEDDING_BASE_URL=self.MINE)
        self.assertEqual(s.chat.base_url, NVIDIA)
        self.assertIsNone(s.embeddings.api_key)

    def test_the_decision_model_compares_against_it_too(self):
        self.assertEqual(settings(OPENAI_API_BASE=NVIDIA).decider.api_key, KEY)
        self.assertIsNone(settings(OPENAI_API_BASE=self.MINE).decider.api_key)

    def test_mem0_is_given_the_url_rather_than_reading_the_environment(self):
        for env, url in (({}, OPENAI), ({"OPENAI_API_BASE": self.MINE}, self.MINE)):
            s = settings(**env)
            with self.subTest(env=env), patch("mem0.Memory.from_config") as built, \
                    tempfile.TemporaryDirectory() as tmp:
                make_memory(Path(tmp), s.memory, s.embeddings, object())
                self.assertEqual(built.call_args.args[0]["llm"]["config"]["openai_base_url"], url)


class OpenTests(unittest.TestCase):
    """The error appears when the feature is opened, names the variable and never the key."""

    def open(self, **env):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "data").mkdir()
        s = dataclasses.replace(settings(NVIDIA, **env), paths=Paths(
            data=root / "data", workspace=root / "ws", checkpoints=root / "cp.sqlite"))
        with Resources.open(s):
            pass

    def assert_refused(self, variable, **env):
        with self.assertRaisesRegex(ValueError, variable) as caught:
            self.open(**env)
        self.assertNotIn(KEY, str(caught.exception))
        self.assertNotIn("\n", str(caught.exception))

    def test_documents_alone_need_the_embedding_key(self):
        self.assert_refused("EMBEDDING_API_KEY", MEMORY_ENABLED="false")

    def test_memory_alone_needs_the_embedding_key(self):
        self.assert_refused("EMBEDDING_API_KEY", RAG_ENABLED="false")

    def test_memory_on_another_host_needs_its_key(self):
        self.assert_refused("MEMORY_API_KEY", RAG_ENABLED="false", EMBEDDING_API_KEY="e",
                            MEMORY_BASE_URL="https://other.example/v1")

    def test_nothing_is_asked_for_when_the_features_are_off(self):
        self.open(MEMORY_ENABLED="false", RAG_ENABLED="false", MEMORY_BASE_URL="https://other.example/v1")

    def test_indexing_asks_for_the_embedding_key_too(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            s = dataclasses.replace(settings(NVIDIA, RAG_ENABLED="false"), paths=Paths(
                data=root / "data", workspace=root / "ws", checkpoints=root / "cp.sqlite"))
            with self.assertRaisesRegex(ValueError, "EMBEDDING_API_KEY"):
                document_index(s)


if __name__ == "__main__":
    unittest.main()
