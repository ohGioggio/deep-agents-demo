"""The embeddings' retry waits are exactly what they were before the shared retry policy.

Expected values come from the pre-extraction loop (4fa1188): wait = (Retry-After, if any and not
0, else min(60, 2 ** attempt)) + jitter. Since v0.10.2 no wait is longer than 120 s, Retry-After
included. Jitter is pinned to 0.5 here."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import openai

from deep_agents_demo.providers.embeddings import CompatibleEmbeddings

URL = "https://integrate.api.nvidia.com/v1"


def error(cls, status, headers=None):
    response = httpx.Response(status, headers=headers or {}, request=httpx.Request("POST", URL))
    return cls("simulated", response=response, body=None)


def ok():
    return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0])])


class EmbeddingWaitTests(unittest.TestCase):
    def sleeps_for(self, *outcomes):
        client = Mock()
        client.embeddings.create.side_effect = list(outcomes)
        sleeps = []
        embed = CompatibleEmbeddings("m", "k", URL, client=client, sleep=sleeps.append)
        with patch("deep_agents_demo.providers.retry.random.uniform", return_value=0.5):
            try:
                embed.embed_query("hi")
            except openai.OpenAIError:
                pass
        return sleeps

    def test_a_retry_after_above_a_minute_is_honoured_up_to_two_minutes(self):
        sleeps = self.sleeps_for(error(openai.RateLimitError, 429, {"retry-after": "90"}), ok())
        self.assertEqual(sleeps, [90.5])
        sleeps = self.sleeps_for(error(openai.RateLimitError, 429, {"retry-after": "3600"}), ok())
        self.assertEqual(sleeps, [120])

    def test_a_retry_after_just_under_a_minute_keeps_its_jitter(self):
        self.assertEqual(self.sleeps_for(error(openai.RateLimitError, 429, {"retry-after": "59.8"}), ok()),
                         [60.3])

    def test_the_backoff_doubles_and_the_last_step_is_sixty_plus_jitter(self):
        failing = error(openai.InternalServerError, 500)
        sleeps = self.sleeps_for(*[failing] * 7)
        self.assertEqual(sleeps, [2.5, 4.5, 8.5, 16.5, 32.5, 60.5])


if __name__ == "__main__":
    unittest.main()
