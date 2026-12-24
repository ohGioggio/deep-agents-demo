"""Dropped connections are retried by the decider, and its key never shows in part."""
import unittest

import httpx

from deep_agents_demo.providers.decisions import DecisionError
from test_decisions_provider import KEY, DeciderCase, good


class DroppedConnectionTests(DeciderCase):
    def test_a_dropped_connection_is_retried(self):
        for failure in (httpx.ReadError("reset"), httpx.WriteError("x"), httpx.RemoteProtocolError("gone"),
                        httpx.ProxyError("p"), httpx.CloseError("c")):
            with self.subTest(failure=type(failure).__name__):
                decider = self.make(failure, good())
                self.assertIsNotNone(self.ask(decider))
                self.assertEqual(len(self.wire.requests), 2)

    def test_it_gives_up_after_three_retries_naming_the_error(self):
        decider = self.make(httpx.ReadError("reset"))
        with self.assertRaisesRegex(DecisionError, "ReadError"):
            self.ask(decider)
        self.assertEqual(len(self.wire.requests), 4)

    def test_errors_that_cannot_change_are_not_retried(self):
        for failure in (httpx.UnsupportedProtocol("ftp"), httpx.LocalProtocolError("bad header")):
            with self.subTest(failure=type(failure).__name__):
                decider = self.make(failure, good())
                with self.assertRaisesRegex(DecisionError, type(failure).__name__):
                    self.ask(decider)
                self.assertEqual(len(self.wire.requests), 1)


class CutMessageTests(DeciderCase):
    def error_for(self, message):
        with self.assertRaises(DecisionError) as caught:
            self.ask(self.make(httpx.Response(400, json={"error": {"message": message}})))
        return str(caught.exception)

    def test_no_part_of_the_key_survives_the_cut(self):
        for before in (260, 285, 299):
            with self.subTest(before=before):
                self.assertNotIn(KEY[:6], self.error_for("x" * before + f" {KEY} tail"))

    def test_a_long_message_is_still_cut(self):
        self.assertEqual(self.error_for("y" * 500),
                         "the decision provider answered 400: " + "y" * 300)


if __name__ == "__main__":
    unittest.main()
