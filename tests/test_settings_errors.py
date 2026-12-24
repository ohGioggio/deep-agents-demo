"""A settings or key error has its own class: it ends a one-shot command with one line, and a bug's
plain ValueError keeps its traceback."""
import dataclasses
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

from test_joins_start_errors import index_docs, prompt, settings

from deep_agents_demo.config import Settings


class SettingsErrorTests(unittest.TestCase):
    def assert_settings_error(self, run, words):
        from deep_agents_demo.config import SettingsError
        with self.assertRaisesRegex(SettingsError, words) as caught:
            run()
        self.assertIsInstance(caught.exception, ValueError)

    def test_a_bugs_plain_value_error_keeps_its_traceback(self):
        bug = ValueError("a bug")
        self.assertEqual(prompt(opened=bug), (ValueError, "", ""))
        self.assertEqual(index_docs(bug), (ValueError, "", ""))

    def test_a_wrong_setting(self):
        for env, words in (({"MEMORY_RECALL": "no"}, "MEMORY_RECALL"),
                           ({"EMBEDDING_BATCH_SIZE": "x"}, "must be a number"),
                           ({"MEMORY_ENABLED": "maybe"}, "true or false"),
                           ({"DECIDER_PATH": "x"}, "DECIDER_PATH")):
            with self.subTest(env=env):
                self.assert_settings_error(lambda: Settings.from_env(env), words)

    def test_the_errors_raised_while_features_open(self):
        from deep_agents_demo.features.memory.service import make_memory
        from deep_agents_demo.features.sandbox.providers import make_backend
        from deep_agents_demo.providers.chat import memory_chat_model
        from deep_agents_demo.providers.embeddings import CompatibleEmbeddings
        from deep_agents_demo.startup.resources import embeddings
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        data = Path(tmp.name)
        base = settings()
        keyless = Settings.from_env({})
        other_host = Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m",
                                        "MEMORY_BASE_URL": "https://elsewhere.invalid/v1"})
        nvidia = dataclasses.replace(base.embeddings, model="nvidia/nemotron-3.5-embed-8b")
        unknown = dataclasses.replace(base.sandbox, provider="nope")
        with ExitStack() as stack:
            for run, words in (
                    (lambda: embeddings(keyless), "EMBEDDING_API_KEY"),
                    (lambda: CompatibleEmbeddings("m", None, "https://api.openai.com/v1"), "EMBEDDING_API_KEY"),
                    (lambda: CompatibleEmbeddings("m", "k", "https://api.openai.com/v1", provider="x"),
                     "EMBEDDING_PROVIDER"),
                    (lambda: memory_chat_model(other_host), "MEMORY_API_KEY"),
                    (lambda: make_memory(data, base.memory, nvidia, None), "4096"),
                    (lambda: make_backend(unknown, data, data, stack, print), "Unknown sandbox provider")):
                with self.subTest(words=words):
                    self.assert_settings_error(run, words)


if __name__ == "__main__":
    unittest.main()
