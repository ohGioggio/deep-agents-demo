"""Through the real ChatOpenAI client on a mock transport: a refusal is a bad reply, a 500 is the provider's."""
import unittest

import httpx2
from langchain_openai import ChatOpenAI
from test_pipeline_llm import run

from deep_agents_demo.features.pipelines.ops import NodeFailed


def completion(finish="stop", **message):
    return httpx2.Response(200, json={
        "id": "c", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": None, **message},
                     "finish_reason": finish}]})


class ClientTests(unittest.TestCase):
    def failure(self, response):
        requests = []

        def handler(request):
            requests.append(request)
            return response()
        with httpx2.Client(transport=httpx2.MockTransport(handler), trust_env=False) as http:
            model = ChatOpenAI(model="gpt-4o-mini", api_key="k", base_url="http://model.test/v1",
                               max_retries=0, http_client=http)
            with self.assertRaises(NodeFailed) as cm:
                run("llm.summarize@1", {"text": "t"}, model)
        return cm.exception.code, len(requests)

    def test_a_refusal_is_retried_as_a_bad_reply(self):
        self.assertEqual(self.failure(lambda: completion(refusal="I will not")), ("invalid_output", 2))

    def test_a_content_filter_is_retried_as_a_bad_reply(self):
        self.assertEqual(self.failure(lambda: completion("content_filter", content="")), ("invalid_output", 2))

    def test_a_server_error_is_the_providers_and_is_not_asked_again(self):
        self.assertEqual(self.failure(lambda: httpx2.Response(500, json={"error": {"message": "busy"}})),
                         ("model_error", 1))


if __name__ == "__main__":
    unittest.main()
