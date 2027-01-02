"""A failed memory search says why: the provider's reason, in whatever shape it came."""
import unittest

import httpx
from openai import OpenAI

from deep_agents_demo.features.memory.service import MemoryService
from deep_agents_demo.providers.embeddings import CompatibleEmbeddings


def failure(**reply):
    """The error the embeddings raise when the server answers 400 with ``reply``."""
    http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(400, **reply)))
    client = OpenAI(api_key="made-up", base_url="https://example.invalid/v1", max_retries=0, http_client=http)
    try:
        CompatibleEmbeddings("m", "made-up", "https://example.invalid/v1", "nvidia", client=client).embed_query("q")
    except Exception as error:
        return error
    raise AssertionError("the request did not fail")


class MemoryErrorReasonTests(unittest.TestCase):
    def setUp(self):
        self.why = MemoryService(None, "alice").why

    def test_the_reason_is_shown_in_every_shape(self):
        for reply in ({"json": {"error": {"message": "bad input"}}}, {"json": {"error": "bad input"}},
                      {"json": {"detail": "bad input"}}, {"json": {"message": "bad input"}},
                      {"text": "bad\n  input"}):
            with self.subTest(reply=reply):
                self.assertEqual("Error code: 400 - bad input", self.why(failure(**reply)))

    def test_an_unknown_shape_is_shown_whole(self):
        self.assertEqual('Error code: 400 - {"detail": [{"msg": "too long"}]}',
                         self.why(failure(json={"detail": [{"msg": "too long"}]})))

    def test_no_reason_says_so(self):
        self.assertEqual("Error code: 400, with no reason given", self.why(failure(content=b"")))

    def test_the_reason_is_redacted_and_short(self):
        key = "sk-" + "a1B2" * 10
        shown = self.why(failure(json={"detail": f"key {key} refused " + "x" * 900}))
        self.assertNotIn(key, shown)
        self.assertLessEqual(len(shown), 300)

    def test_other_errors_are_unchanged(self):
        self.assertEqual("disk full", self.why(OSError("disk full")))


if __name__ == "__main__":
    unittest.main()
