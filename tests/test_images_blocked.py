"""The provider's image check is down: a chat with an image still gets an answer, without the image."""
import unittest
from unittest import mock

import httpx2
import openai
from langchain_core.messages import HumanMessage, ToolMessage

from deep_agents_demo.config import Settings
from deep_agents_demo.features.images import window
from deep_agents_demo.features.images.window import ImageWindow
from deep_agents_demo.providers.chat import _client

DOWN = "content safety screening is temporarily unavailable"
PICTURE = {"type": "image", "base64": "aGk=", "mime_type": "image/png"}


class Request:
    def __init__(self, messages):
        self.messages = messages

    def override(self, messages):
        return Request(messages)


def asked(text="what is that", picture=True):
    return HumanMessage([{"type": "text", "text": text}, *([PICTURE] if picture else [])])


def images(request):
    return sum(block == PICTURE for m in request.messages if isinstance(m.content, list) for block in m.content)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.said, self.sent = [], []
        self.window = ImageWindow(notify=self.said.append, provider="NVIDIA")

    def provider(self, request):
        """Refuses every image, as NVIDIA does while its check is down."""
        self.sent.append(images(request))
        if images(request):
            raise RuntimeError(f"Error code: 503 - {DOWN}")
        return "answer"

    def test_the_answer_comes_without_the_images(self):
        request = Request([asked(), ToolMessage([PICTURE], tool_call_id="1")])
        self.assertEqual("answer", self.window.wrap_model_call(request, self.provider))
        self.assertEqual([2, 0], self.sent)
        self.assertEqual(1, len(self.said))
        self.assertIn("NVIDIA is not accepting images at the moment", self.said[0])
        self.assertEqual(2, images(request), "the chat keeps its images")

    def test_images_are_left_out_for_a_while_then_tried_again(self):
        with mock.patch.object(window.time, "monotonic") as now:
            for now.return_value in (1000, 1010, 1000 + window.BLOCKED_SECONDS + 1):
                self.window.wrap_model_call(Request([asked()]), self.provider)
        self.assertEqual([1, 0, 0, 1, 0], self.sent)

    def test_the_user_is_told_once_per_picture_sent(self):
        first, second = asked().model_copy(update={"id": "1"}), asked().model_copy(update={"id": "2"})
        text = asked(picture=False).model_copy(update={"id": "3"})
        for messages, told in (([first], 1), ([first], 1), ([first, second], 2), ([first, second], 2),
                               ([first, second, text], 2)):
            self.window.wrap_model_call(Request(messages), self.provider)
            self.assertEqual(told, len(self.said))

    def test_the_model_is_told(self):
        seen = []
        with self.assertRaises(ZeroDivisionError):  # any other error of the second try is not hidden
            def provider(request):
                seen.append(request)
                if images(request):
                    raise RuntimeError(DOWN)
                raise ZeroDivisionError
            self.window.wrap_model_call(Request([asked()]), provider)
        self.assertIn("can't check images", seen[1].messages[0].content[1]["text"])
        self.assertEqual("what is that", seen[1].messages[0].content[0]["text"])

    def test_other_errors_and_text_chats_are_as_before(self):
        for request, text in ((Request([asked()]), "Error code: 503 - overloaded"), (Request([asked(picture=False)]), DOWN)):
            calls = []

            def provider(r, calls=calls, text=text):
                calls.append(r)
                raise RuntimeError(text)
            with self.subTest(text=text), self.assertRaisesRegex(RuntimeError, text):
                self.window.wrap_model_call(request, provider)
            self.assertEqual(1, len(calls))
        self.assertEqual([], self.said)


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_same_when_async(self):
        sent = []

        async def provider(request):
            sent.append(images(request))
            if images(request):
                raise RuntimeError(DOWN)
            return "answer"
        self.assertEqual("answer", await ImageWindow().awrap_model_call(Request([asked()]), provider))
        self.assertEqual([1, 0], sent)


class RetryTests(unittest.TestCase):
    def attempts(self, text, stream):
        sent = []

        def respond(request):
            sent.append(request)
            return httpx2.Response(503, json={"error": {"message": text}})
        http = httpx2.Client(transport=httpx2.MockTransport(respond))
        settings = Settings.from_env({"OPENAI_API_KEY": "made-up", "AGENT_MODEL": "m",
                                      "OPENAI_BASE_URL": "https://example.invalid/v1"})
        model = _client(settings, "m", "made-up", "https://example.invalid/v1", http_client=http)
        with mock.patch("time.sleep"), self.assertRaisesRegex(openai.InternalServerError, text):
            list(model.stream("hi")) if stream else model.invoke("hi")
        return len(sent)

    def test_only_this_error_is_given_up_early(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(2, self.attempts(DOWN, stream))
                self.assertEqual(7, self.attempts("overloaded", stream))


if __name__ == "__main__":
    unittest.main()
