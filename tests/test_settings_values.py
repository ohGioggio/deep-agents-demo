"""Settings are checked up front: booleans, embedding dimensions and provider, requests per minute."""
import unittest

from deep_agents_demo.config import Settings

FLAGS = (("MEMORY_ENABLED", lambda s: s.memory.enabled), ("RAG_ENABLED", lambda s: s.rag_enabled),
         ("DECIDER_ENABLED", lambda s: s.decider.enabled), ("ROOM_OPENING_ROUND", lambda s: s.room_opening_round))


class BooleanTests(unittest.TestCase):
    def test_every_boolean_accepts_the_usual_words_in_any_case(self):
        for name, read in FLAGS:
            for value in ("true", "TRUE", "1", "yes", "On", " on "):
                with self.subTest(name=name, value=value):
                    self.assertIs(read(Settings.from_env({name: value})), True)
            for value in ("false", "False", "0", "no", "OFF"):
                with self.subTest(name=name, value=value):
                    self.assertIs(read(Settings.from_env({name: value})), False)

    def test_anything_else_is_refused_with_the_setting_named(self):
        for name, _ in FLAGS:
            for value in ("maybe", "2", "enabled"):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    Settings.from_env({name: value})

    def test_blank_keeps_the_default(self):
        for name, read in FLAGS:
            with self.subTest(name=name):
                self.assertEqual(read(Settings.from_env({name: "  "})), read(Settings.from_env({})))


class NumberAndProviderTests(unittest.TestCase):
    def test_refused_values(self):
        for name, value in (("EMBEDDING_DIMENSIONS", "0"), ("EMBEDDING_DIMENSIONS", "-5"),
                            ("EMBEDDING_PROVIDER", "nvidea"), ("API_REQUESTS_PER_MINUTE", "nan"),
                            ("API_REQUESTS_PER_MINUTE", "inf"), ("API_REQUESTS_PER_MINUTE", "-3")):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                Settings.from_env({name: value})

    def test_the_provider_is_checked_in_any_case(self):
        for value, kept in (("NVIDIA", "nvidia"), ("OpenAI", "openai"), ("Auto", "auto"), ("", "auto")):
            with self.subTest(value=value):
                self.assertEqual(Settings.from_env({"EMBEDDING_PROVIDER": value}).embeddings.provider, kept)

    def test_normal_values(self):
        self.assertEqual(Settings.from_env({"EMBEDDING_DIMENSIONS": "1"}).embeddings.dimensions, 1)
        for value, kept in (("", 0), ("0", 0), ("40", 40), ("0.5", 0.5)):
            with self.subTest(value=value):
                self.assertEqual(Settings.from_env({"API_REQUESTS_PER_MINUTE": value}).requests_per_minute, kept)


if __name__ == "__main__":
    unittest.main()
