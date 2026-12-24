"""Secrets behind an ENV_NAME or a quoted key are caught and masked; ordinary text stays as it was."""
import json
import random
import re
import time
import unittest

from support.memory import FakeMemory, tools_for

from deep_agents_demo.core import secrets
from deep_agents_demo.core.secrets import find_secrets, redact

KIND = "password or secret value"

# (text, redacted)
CAUGHT = [
    ("DB_PASSWORD=hunter22x", "DB_PASSWORD=[REDACTED]"),
    ("OPENAI_API_KEY=abcd1234efgh", "OPENAI_API_KEY=[REDACTED]"),
    ('{"password": "hunter22x"}', '{"password": "[REDACTED]"}'),
    ("'client_secret': 'abcd1234'", "'client_secret': '[REDACTED]'"),
    ('export MY_TOKEN="abcd1234"', 'export MY_TOKEN="[REDACTED]"'),
    ("MY_SECRET=correcthorse", "MY_SECRET=[REDACTED]"),
    ('{"api_key": "abcd1234efgh", "n": 1}', '{"api_key": "[REDACTED]", "n": 1}'),
    ("OPENAI_API_KEY=your-key-here", "OPENAI_API_KEY=[REDACTED]"),
    ("api_key=your-key-here", "api_key=[REDACTED]"),
    ("AWS_SECRET_ACCESS_KEY = wJalrXUtnFEMI/K7MDENG", "AWS_SECRET_ACCESS_KEY = [REDACTED]"),
    ('{"DB_PASSWORD":\n  "hunter22x"}', '{"DB_PASSWORD":\n  "[REDACTED]"}'),
    ('{"Password": "hunter22x"}', '{"Password": "[REDACTED]"}'),
    ("docker run -e DB_PASSWORD=p@ss.w0rd! img", "docker run -e DB_PASSWORD=[REDACTED] img"),
    ("GITHUB_TOKEN=0123abcd4567", "GITHUB_TOKEN=[REDACTED]"),
    ("ADMIN_PIN=482913", "ADMIN_PIN=[REDACTED]"),
    ("ROOT_PASSWORD=12345678", "ROOT_PASSWORD=[REDACTED]"),
    ("password: Tr0ub4dor&3", "password: [REDACTED]"),
    ('{"password": "abcd,ef;gh"}', '{"password": "[REDACTED]"}'),
    ("DB_PASSWORD='ab,cd\"efgh' x", "DB_PASSWORD='[REDACTED]' x"),
    ('{"password":"hunter22x","user":"bo"}', '{"password":"[REDACTED]","user":"bo"}'),
    ("the password is hunter22x, ok?", "the password is [REDACTED], ok?"),
    # a lower-case or mixed name with a quoted value
    ('db_password = "hunter22x"', 'db_password = "[REDACTED]"'),
    ("self.api_key = 'abcd1234'", "self.api_key = '[REDACTED]'"),
    ('{"user_password": "hunter22x"}', '{"user_password": "[REDACTED]"}'),
    ('dbPassword: "hunter22x"', 'dbPassword: "[REDACTED]"'),
    ('{"apiKey": "abcd1234efgh"}', '{"apiKey": "[REDACTED]"}'),
    ('secret_key="abcd1234"', 'secret_key="[REDACTED]"'),
    ('--db-password="hunter22x"', '--db-password="[REDACTED]"'),
    # YAML, PGPASSWORD, MYSQL_PWD, SECRET_KEY
    ("DB_PASSWORD: hunter22x", "DB_PASSWORD: [REDACTED]"),
    ("  DB_PASSWORD: hunter22x  # prod\r\n", "  DB_PASSWORD: [REDACTED]  # prod\r\n"),
    ("{DB_PASSWORD: hunter22x}", "{DB_PASSWORD: [REDACTED]"),
    ("PGPASSWORD=hunter22x psql", "PGPASSWORD=[REDACTED] psql"),
    ("MYSQL_PWD=hunter22x", "MYSQL_PWD=[REDACTED]"),
    ("SECRET_KEY=abcd1234efgh", "SECRET_KEY=[REDACTED]"),
    ("DJANGO_SECRET_KEY: abcd1234efgh", "DJANGO_SECRET_KEY: [REDACTED]"),
    # passphrases
    ('db_password = "correct horse battery staple"', 'db_password = "[REDACTED]"'),
    ('password = "correct horse battery staple"', 'password = "[REDACTED]"'),
    ('{"passphrase": "my dog rex"}', '{"passphrase": "[REDACTED]"}'),
    ('DB_PASSWORD="ab cd ef"', 'DB_PASSWORD="[REDACTED]"'),
    # what follows a password, or the mask of one
    ("password: hunter22x abc123 ok", "password: [REDACTED] [REDACTED] ok"),
    ("password: [REDACTED] hunter22x", "password: [REDACTED] [REDACTED]"),
    ("password: [REDACTED][REDACTED]  p@ssw then", "password: [REDACTED]  [REDACTED] then"),
    ("password: [redacted]", "password: [REDACTED]"),
    # two kinds on one value
    ("DB_PASSWORD=sk-abcdefghijklmnopqrstuvwx.more", "DB_PASSWORD=[REDACTED]"),
    ("the password is bearer abcdefghijklmnop/xyz1", "the password is [REDACTED]"),
]

# none of these is flagged, before this change or after it
ORDINARY = """
max_tokens=4096
token_count: 1200
{"password": null}
the password policy is documented here
tokenizer = tiktoken
API_KEY=
password_hash_rounds=12
password: str
secret_name: db
api_key: str | None
self._token = token
db_password = db_password
"password": password
next_token = lexer.next()
PAD_TOKEN = "[PAD]"
EOS_TOKEN = "</s>"
EOS_TOKEN=50256
MAX_TOKEN = 100000
{"eos_token": "</s>", "pad_token": "<|endoftext|>"}
{"eos_token": "</s>"}
{"password": ""}
{"password": "Password", "token": "Token"}
{"password": "This field is required"}
{"password": "required"}
{"token": "string", "password": "${DB_PASSWORD}"}
DB_PASSWORD=
DB_PASSWORD=""
DB_PASSWORD=$DB_PASSWORD
export DB_PASSWORD="${PASSWORD}"
MY_TOKEN=$(cat /run/secrets/t)
DB_PASSWORD=%DB_PASSWORD%
DB_PASSWORD={{ vault }}
DB_PASSWORD = None
DB_PASSWORD=true
DB_PASSWORD = os.environ["DB_PASSWORD"]
DB_PASSWORD = os.getenv("DB_PASSWORD")
API_TOKEN = args.token
API_TOKEN = token
ADMIN_PASSWORD = secrets.token_hex(16)
DB_PASSWORD = DEFAULT_PASSWORD
DB_PASSWORD: Optional[str] = None
DB_PASSWORD = db_password
RESET_PASSWORD = "reset_password"
if USER_TOKEN == expected:
connect(DB_PASSWORD=password)
ENV_API_KEY = "ANTHROPIC_API_KEY"
GRANT_TYPE_REFRESH_TOKEN = "refresh_token"
"client_secret": "clientSecret"
"Secret": "daytona_api_client.models.secret",
X_API_KEY = "x-api-key"
"CreateApiKey": "client.models.create_api_key",
db_password = "password"
token_type = "bearer"
password_field = "user_pass"
secret_name = "db"
key = "abcd1234"
cache_key = "user:1234"
spin = "abcd1234"
db_password = "${DB_PASSWORD}"
"eos_token": "<|im_end|>"
{"password": "This field is required"}
{"password": "Enter your password"}
{"password": "Must be at least 8 characters"}
message = "password: " + name + " saved"
DB_PASSWORD: Final = "x"
DB_PASSWORD: SecretStr
DB_PASSWORD: must be set in production
password: [REDACTED] and then log in
password: [REDACTED], see runbook2
{"api_key": "[redacted]"}
"""


class CaughtTests(unittest.TestCase):
    def test_each_format_is_flagged_and_only_the_value_is_masked(self):
        for text, masked in CAUGHT:
            with self.subTest(text=text):
                self.assertIn(KIND, find_secrets(text))
                self.assertEqual(redact(text), masked)

    def test_redacted_text_is_clean(self):
        for text, masked in CAUGHT:
            with self.subTest(text=masked):
                self.assertEqual(find_secrets(masked), [])
                self.assertEqual(redact(masked), masked)

    def test_something_after_the_mask_is_still_a_secret(self):
        for text in ("password: [REDACTED]hunter22x", "DB_PASSWORD=[REDACTED]hunter22x"):
            with self.subTest(text=text):
                self.assertNotIn("hunter22x", redact(text))

    def test_two_secrets_on_two_lines(self):
        self.assertEqual(redact("DB_PASSWORD=hunter22x\nDB_HOST=db\nAPI_TOKEN='abcd1234'\n"),
                         "DB_PASSWORD=[REDACTED]\nDB_HOST=db\nAPI_TOKEN='[REDACTED]'\n")

    def test_remember_refuses_them(self):
        mem = FakeMemory()
        for text in ("DB_PASSWORD=hunter22x", '{"password": "hunter22x"}', "OPENAI_API_KEY=abcd1234efgh"):
            with self.subTest(text=text):
                self.assertFalse(json.loads(tools_for(mem)["remember"](text))["stored"])
        self.assertEqual(mem.add_calls, 0)


class OrdinaryTests(unittest.TestCase):
    def test_ordinary_lines_are_not_flagged(self):
        for line in ORDINARY.strip().splitlines():
            with self.subTest(line=line):
                self.assertEqual(find_secrets(line), [])
                self.assertEqual(redact(line), line)

    def test_an_env_file_with_blank_keys(self):
        text = "EMBEDDING_API_KEY=\nEMBEDDING_BASE_URL=\nMEMORY_API_KEY=\nMEMORY_BASE_URL=\n"
        self.assertEqual(find_secrets(text), [])


class EscapeTests(unittest.TestCase):
    def check(self, text, masked):
        self.assertEqual(find_secrets(text), [KIND])
        self.assertEqual(redact(text), masked)
        self.assertEqual(find_secrets(masked), [])

    def test_an_escaped_quote_does_not_end_the_value(self):
        for head, tail, quote in (('{"password": ', "}", '"'), ("db_password = ", "", '"'), ("DB_PASSWORD=", " x", '"'),
                                  ("{'password': ", "}", "'"), ("db_password = ", "", "'"), ("DB_PASSWORD=", " x", "'")):
            for value in (r"Zq9x\QmK2pL7vR", r"sa\Qy9xyzKw", r"abc\\\Qdefg", r"abcd\\", r"my \Qdog\Q rex"):
                if " " in value and head == "DB_PASSWORD=":
                    continue  # an unquoted-space value is the passphrase rule's, tested below
                value = value.replace("Q", quote)
                with self.subTest(text=head + quote + value):
                    self.check(f"{head}{quote}{value}{quote}{tail}", f"{head}{quote}[REDACTED]{quote}{tail}")

    def test_a_quoted_passphrase_with_an_escaped_quote(self):
        self.check(r'db_password = "my \"dog\" rex"', 'db_password = "[REDACTED]"')
        self.check(r'DB_PASSWORD="ab \"cd ef"', 'DB_PASSWORD="[REDACTED]"')

    def test_an_escaped_backslash_ends_the_value_at_the_quote(self):
        self.check(r'{"password": "abcd\\", "user": "bo"}', r'{"password": "[REDACTED]", "user": "bo"}')

    def test_a_backslash_before_the_last_quote_masks_no_less(self):
        for text in (r'db_password = "abcd\"', r'DB_PASSWORD="abcd\"', r'{"password": "abcd\"}', 'DB_PASSWORD="abcd\\'):
            with self.subTest(text=text):
                self.assertNotIn("abcd", redact(text))

    def test_json_inside_a_string(self):
        self.check(r'"{\"password\": \"hunter22x\"}"', r'"{\"password\": \"[REDACTED]\"}"')
        self.check(r'{\"user\": \"bo\", \"api_key\":\"abcd1234\"}', r'{\"user\": \"bo\", \"api_key\":\"[REDACTED]\"}')
        self.assertEqual(find_secrets(r'"{\"password\": \"required\", \"token_type\": \"bearer\"}"'), [])


class OverlapTests(unittest.TestCase):
    """One pass of the masking: redact() repeats it, which would hide a broken merge."""
    def test_overlapping_findings_become_one_mask(self):
        for text, masked in (("DB_PASSWORD=sk-abcdefghijklmnopqrstuvwx.more", "DB_PASSWORD=[REDACTED]"),
                             ('password = "ab sk-abcdefghijklmnopqrstuvwx cd"', 'password = "[REDACTED]"')):
            with self.subTest(text=text):
                self.assertEqual(secrets._mask(text), masked)


class UnchangedTests(unittest.TestCase):
    def test_what_the_older_rule_flagged_is_still_flagged(self):
        for line in ("token = next(tokens)", "api_key=api_key", "API_KEY = None", "password: ${DB_PASSWORD}"):
            with self.subTest(line=line):
                self.assertEqual(find_secrets(line), [KIND])

    def test_the_new_rules_need_four_characters(self):
        for text in ("DB_PASSWORD={}", 'DB_PASSWORD="{}"', '{{"password": "{}"}}'):
            with self.subTest(text=text):
                self.assertEqual(find_secrets(text.format("x7q")), [])
                self.assertEqual(find_secrets(text.format("x7qz")), [KIND])


# The wording rule as it was before this change (27e199a). Do not update it.
OLD_WORDING = re.compile(
    r"(?i)\b(?:password|passwd|passphrase|passcode|pwd|pin|secret|token|api[_ -]?key|"
    r"access[_ -]?key|client[_ -]?secret|private[_ -]?key)\b"
    r"\s*(?:is|was|=|:|->)\s*[\"']?([^\s\"',;]{4,})"
)
PIECES = ["password", "Password", "DB_PASSWORD", "db_password", "secret_key", "token", "api key", "pin", "pwd",
          "is", "was", "=", ":", "->", " ", " ", " ", " ", "\n", "\r\n", "\u00a0", "\t", '"', "'", ",", ";",
          "[REDACTED]", "[REDACTED]", "[redacted]", "hunter22x", "abc123", "p@ss!", "correct", "horse",
          "and", "caf\u00e9", "x7", "{", "}", "(", ")", "/", ".", "-", "#", "$", "<", ">", "bearer ",
          "sk-abcdefghijklmnopqrstuvwx", "abcdefghijklmnop", "eyJ", "://", "@", "4111 1111 1111 1111"]


def random_texts(count=20_000, seed=27):
    rng = random.Random(seed)
    for _ in range(count):
        head = rng.choice(["", "", "password: ", "password is ", "token=", 'api_key = "', "password: [REDACTED] "])
        yield head + "".join(rng.choice(PIECES) for _ in range(rng.randint(1, 14)))


class RandomTextTests(unittest.TestCase):
    def test_what_the_older_rule_flagged_is_still_flagged(self):
        flagged = exempt = 0
        for text in random_texts():
            values = [m.group(1) for m in OLD_WORDING.finditer(text)]
            if not values:
                continue
            if all(value == "[REDACTED]" for value in values):  # the only finding was the mask itself
                exempt += 1
                continue
            flagged += 1
            self.assertIn(KIND, find_secrets(text), repr(text))
        self.assertGreater(flagged, 3000)
        self.assertGreater(exempt, 300)

    def test_redaction_leaves_nothing_to_find_and_is_stable(self):
        for text in random_texts(seed=199):
            masked = redact(text)
            self.assertEqual(find_secrets(masked), [], repr(text))
            self.assertEqual(redact(masked), masked, repr(text))


class SpeedTests(unittest.TestCase):
    """200,000 characters. The wording rules are timed alone on their worst inputs: two older rules
    (credentials in a URL, JSON web token) are quadratic on some of them, which C1 does not change."""
    SIZE = 200_000

    def inputs(self):
        units = ["A_", "A", "_", "-", "a.", "PASSWORD_", "A_PASSWORD", "DB_PASSWORD=", "DB_PASSWORD= ",
                 "TOKEN=a.", "TOKEN=a", '"', '""', '"A_', '"password"', '"password":', '"password": "', "'a'", " ",
                 "password ", "password=[", "A_TOKEN='a,", "\\", 'x="\\', 'x="\\"', 'A_PIN="\\', 'A_PIN="\\\\', '\\"a\\": \\"', '\\"', '\\"password\\": \\"a', '"password":"a,', "A_TOKEN=[", "X_PIN=a(", "X_PIN=a.a.", "api_", "$", "X_PIN=$a"]
        inputs = [unit * (self.SIZE // len(unit) + 1) for unit in units]
        return inputs + [head + fill * (self.SIZE // len(fill)) for head, fill in (
            ("DB_PASSWORD=", "a"), ("DB_PASSWORD=", "a."), ("DB_PASSWORD=", "A_"), ("DB_PASSWORD=", "a_"),
            ("DB_PASSWORD=", " "), ('"password"', " "), ('"password":', " "), ('"password": "', "a"),
            ('"A_', "A_"), ("DB_PASSWORD=a", ")"), ("MY_TOKEN=<", ">"), ("MY_PIN=$", "a"), ("password", " "))]

    def test_the_wording_rules_take_linear_time(self):
        for text in self.inputs():
            with self.subTest(start=text[:30]):
                started = time.perf_counter()
                list(secrets._wording(text))
                self.assertLess(time.perf_counter() - started, 1.0)

    def test_redaction_of_many_secrets_takes_linear_time(self):
        text = "DB_PASSWORD=hunter22x\n" * (self.SIZE // 22)
        started = time.perf_counter()
        self.assertEqual(find_secrets(text), [KIND])
        self.assertNotIn("hunter22x", redact(text))
        self.assertLess(time.perf_counter() - started, 2.0)


if __name__ == "__main__":
    unittest.main()
