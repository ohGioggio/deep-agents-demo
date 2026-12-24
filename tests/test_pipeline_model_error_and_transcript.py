"""A provider error is called one, not a bad reply; a room keeps its result when its transcript can't be written."""
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import openai
from langchain_core.exceptions import OutputParserException
from support.models import reply
from support.orchestration import RoomBase
from support.pipelines import ScriptedModel, run

from deep_agents_demo.features.pipelines.ops import NodeFailed


def status_error(cls, status):
    response = httpx.Response(status, request=httpx.Request("POST", "http://x/v1/chat/completions"))
    return cls(f"Error code: {status} invalid api key", response=response, body=None)


class ProviderErrorTests(unittest.TestCase):
    def failure(self, error):
        model = ScriptedModel([error] * 2)
        with self.assertRaises(NodeFailed) as cm:
            run("llm.summarize@1", {"text": "t"}, model)
        return cm.exception, len(model.calls)

    def test_a_provider_error_is_named_and_not_asked_again(self):
        for error in (status_error(openai.AuthenticationError, 401), RuntimeError("Error code: 401 invalid api key"),
                      openai.APIConnectionError(request=httpx.Request("POST", "http://x"))):
            failed, calls = self.failure(error)
            self.assertEqual((failed.code, calls), ("model_error", 1), error)
        self.assertIn("401", self.failure(status_error(openai.AuthenticationError, 401))[0].message)

    def test_a_bad_reply_is_still_retried_as_invalid_output(self):
        length = openai.LengthFinishReasonError.__new__(openai.LengthFinishReasonError)
        filtered = openai.ContentFilterFinishReasonError()
        for error in (ValueError("bad"), OutputParserException("bad"), length, filtered):
            failed, calls = self.failure(error)
            self.assertEqual((failed.code, calls), ("invalid_output", 2), type(error))


class TranscriptTests(RoomBase):
    def test_a_folder_that_cannot_be_written_keeps_the_result(self):
        (self.root / "rooms").write_text("a file, not a folder")
        runner = self.runner(reply("END\nTwo points."), transcripts=self.root / "rooms")
        outcome = self.room(runner)
        self.assertEqual((outcome["summary"], outcome["transcript"]), ("Two points.", ""))
        self.assertTrue(outcome["report_error"])
        self.assertTrue(any("could not be saved" in line for line in self.said))

    def test_a_failed_json_copy_keeps_the_markdown(self):
        real = Path.write_text

        def write(path, *args, **kwargs):
            if path.suffix == ".json":
                raise OSError("disk full")
            return real(path, *args, **kwargs)

        runner = self.runner(reply("END\nTwo points."), transcripts=self.root / "rooms")
        with patch.object(Path, "write_text", write):
            outcome = self.room(runner)
        self.assertTrue(Path(outcome["transcript"]).is_file())
        self.assertEqual(outcome["report_error"], "disk full")


if __name__ == "__main__":
    unittest.main()
