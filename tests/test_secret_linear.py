"""The URL and JSON web token rules take linear time and find what their single patterns found; with
them, find_secrets and redact stay fast on long text."""
import random
import re
import time
import unittest

from deep_agents_demo.core import secrets
from deep_agents_demo.core.secrets import find_secrets, redact

# The two patterns as they were (27e199a). Quadratic: only ever run them on short text.
OLD = {
    "credentials in a URL": re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s/:@]+:[^\s/@]+@"),
    "JSON web token": re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
}
PIECES = ["eyJ", "eyJ", ".", ".", "-", "-", "_", "://", "://", ":", ":", "@", "@", "a", "http", "Z", "9",
          "abcdefgh", "abcdefgh", "1234567", "+", "/", " ", "\n", "\u00e9"]
SIZE = 200_000


class SameSpansTests(unittest.TestCase):
    def test_on_random_text(self):
        rng, found = random.Random(27), dict.fromkeys(OLD, 0)
        for _ in range(30_000):
            text = "".join(rng.choice(PIECES) for _ in range(rng.randint(1, 30)))
            if rng.random() < 0.2:
                text = "eyJabcdefgh.abcdefgh.abcdefgh" + text + "ftp://u:p@"
            old = sorted((name, *m.span()) for name, rx in OLD.items() for m in rx.finditer(text))
            self.assertEqual(sorted(secrets._in_runs(text)), old, repr(text))
            for name, _, _ in old:
                found[name] += 1
        self.assertGreater(min(found.values()), 1000, found)

    def test_both_are_reported_and_masked(self):
        token = "eyJabcdefgh.abcdefgh.abcdefgh"
        self.assertEqual(find_secrets(token), ["JSON web token"])
        self.assertEqual(redact(f"<{token}>"), "<[REDACTED]>")
        self.assertEqual(redact("see postgres://bob:hunter@db/x"), "see [REDACTED]db/x")


class SpeedTests(unittest.TestCase):
    """200,000 characters of each worst case, in processor time: other test files run beside this one."""

    def inputs(self):
        units = ["a.", "a-", "a+", "a", "eyJ-", "eyJ.", "eyJ", "-eyJ", "eyJaaaaaaaa.", "eyJaaaaaaaa-", "://", "a://",
                 "a://b:", "a://b:c", ":", "@", ".", "-", "A_", "PASSWORD_", "DB_PASSWORD=", "DB_PASSWORD: ",
                 "A_PIN: ", 'x="', "x='", 'password="', 'password = "a b" ', '"password": "', '"a":', '"',
                 "password ", "password: ", "password: a1b2 ", "pwd=a1b2c ", "pwd: [REDACTED] ", "[REDACTED] ",
                 "token is ", "1 ", "4111 ", "sk-", "bearer ", "-----BEGIN ", "aZ9/"]
        inputs = [unit * (SIZE // len(unit) + 1) for unit in units]
        return inputs + [head + fill * (SIZE // len(fill)) for head, fill in (
            ("password: a1b2", " a1b2"), ("password: [REDACTED]", " [REDACTED]"), ("password:", " "),
            ("password = ", " "), ('password = "', "a "), ("DB_PASSWORD: a", " "), ("://", "a"),
            ("eyJ", "a."), ("a://a:", "a:"))]

    def test_find_secrets_and_redact_take_linear_time(self):
        for text in self.inputs():
            for fn, limit in ((find_secrets, 1.0), (redact, 3.0)):  # redact looks two to three times
                with self.subTest(fn=fn.__name__, start=text[:30]):
                    started = time.process_time()
                    fn(text)
                    self.assertLess(time.process_time() - started, limit)


if __name__ == "__main__":
    unittest.main()
