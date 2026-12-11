"""The shared retry policy (providers/retry.py), without any provider."""
import unittest

import httpx

from deep_agents_demo.providers.retry import retry_after, with_retries


class Failure(Exception):
    def __init__(self, headers=None):
        super().__init__("boom")
        self.response = httpx.Response(429, headers=headers or {})


class Limiter:
    def __init__(self):
        self.acquired = 0

    def acquire(self, blocking=True):
        self.acquired += 1


class RetryAfterTests(unittest.TestCase):
    def test_seconds_from_the_header(self):
        self.assertEqual(retry_after(httpx.Headers({"Retry-After": "30"})), 30.0)
        self.assertEqual(retry_after({"retry-after": "1.5"}), 1.5)

    def test_missing_or_unreadable_header_is_none(self):
        self.assertIsNone(retry_after(httpx.Headers({})))
        self.assertIsNone(retry_after({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}))
        self.assertIsNone(retry_after(None))

    def test_negative_is_zero(self):
        self.assertEqual(retry_after({"retry-after": "-5"}), 0.0)


class WithRetriesTests(unittest.TestCase):
    def run_policy(self, outcomes, **kwargs):
        self.sleeps, self.notes, self.calls = [], [], 0
        outcomes = list(outcomes)

        def attempt():
            self.calls += 1
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        options = dict(retryable=lambda error: isinstance(error, Failure), max_retries=3,
                       sleep=self.sleeps.append, notify=self.notes.append, limiter=None,
                       label="Test request", max_wait=30)
        options.update(kwargs)
        return with_retries(attempt, **options)

    def test_returns_the_result_at_once(self):
        self.assertEqual(self.run_policy(["ok"]), "ok")
        self.assertEqual((self.calls, self.sleeps, self.notes), (1, [], []))

    def test_backoff_doubles_with_jitter_and_notifies(self):
        self.assertEqual(self.run_policy([Failure(), Failure(), "ok"]), "ok")
        self.assertTrue(2 <= self.sleeps[0] < 3 and 4 <= self.sleeps[1] < 5, self.sleeps)
        self.assertEqual(len(self.notes), 2)
        self.assertIn("Test request", self.notes[0])
        self.assertIn("1/3", self.notes[0])

    def test_retry_after_wins_over_backoff(self):
        self.run_policy([Failure({"retry-after": "7"}), "ok"])
        self.assertTrue(7 <= self.sleeps[0] < 8, self.sleeps)

    def test_a_retry_after_of_zero_means_now_not_a_backoff(self):
        self.run_policy([Failure({"retry-after": "0"}), Failure({"retry-after": "-3"}), "ok"])
        self.assertTrue(all(0 <= wait < 1 for wait in self.sleeps), self.sleeps)  # only the jitter
        self.assertEqual(len(self.sleeps), 2)

    def test_every_wait_is_capped_at_max_wait(self):
        with self.assertRaises(Failure):
            self.run_policy([Failure({"retry-after": "3600"})] * 4, max_wait=30)
        self.assertEqual(len(self.sleeps), 3)
        self.assertTrue(all(s <= 30 for s in self.sleeps), self.sleeps)

    def test_without_max_wait_nothing_cuts_a_long_retry_after(self):
        self.run_policy([Failure({"retry-after": "3600"}), "ok"], max_wait=None)
        self.assertTrue(3600 <= self.sleeps[0] < 3601, self.sleeps)

    def test_the_backoff_base_stops_at_a_minute_by_default(self):
        with self.assertRaises(Failure):
            self.run_policy([Failure()] * 8, max_retries=7, max_wait=None)
        self.assertTrue(60 <= self.sleeps[-1] < 61 and self.sleeps[5] < 61, self.sleeps)

    def test_a_describer_names_the_cause_in_the_warning(self):
        self.run_policy([Failure(), "ok"], describe=lambda error: "server error 503")
        self.assertIn("server error 503", self.notes[0])
        self.assertNotIn("probably a rate limit", self.notes[0])
        self.assertNotIn("Failure", self.notes[0])

    def test_backoff_is_capped_too(self):
        with self.assertRaises(Failure):
            self.run_policy([Failure()] * 7, max_retries=6, max_wait=10)
        self.assertTrue(all(s <= 10 for s in self.sleeps) and self.sleeps[-1] == 10, self.sleeps)

    def test_gives_up_after_max_retries_by_reraising(self):
        with self.assertRaises(Failure):
            self.run_policy([Failure()] * 4, max_retries=3)
        self.assertEqual((self.calls, len(self.sleeps)), (4, 3))

    def test_an_error_that_is_not_retryable_is_raised_at_once(self):
        with self.assertRaises(ValueError):
            self.run_policy([ValueError("no")])
        self.assertEqual((self.calls, self.sleeps), (1, []))

    def test_the_predicate_can_refuse_a_retry(self):
        with self.assertRaises(Failure):
            self.run_policy([Failure(), "ok"], retryable=lambda error: False)
        self.assertEqual(self.calls, 1)

    def test_the_limiter_is_acquired_before_every_attempt(self):
        limiter = Limiter()
        self.run_policy([Failure(), Failure(), "ok"], limiter=limiter)
        self.assertEqual(limiter.acquired, 3)

    def test_before_attempt_runs_before_every_attempt_and_can_stop_the_retries(self):
        checks = []

        def stop_after_first():
            checks.append(1)
            if len(checks) > 1:
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_policy([Failure(), "ok"], before_attempt=stop_after_first)
        self.assertEqual((self.calls, len(checks)), (1, 2))

    def test_an_error_without_a_response_still_backs_off(self):
        class Plain(Exception):
            pass
        self.run_policy([Plain(), "ok"], retryable=lambda error: True)
        self.assertTrue(2 <= self.sleeps[0] < 3)


if __name__ == "__main__":
    unittest.main()
