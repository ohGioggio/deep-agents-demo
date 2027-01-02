"""Write policy for long-term memory: secrets are never stored.

``find_secrets`` names what looks secret in a text (never the value itself), and
``redact`` masks it. The memory tools refuse to store anything ``find_secrets``
flags, re-check what Mem0 actually stored after its own LLM rewrite, and redact
memory text before showing it, as a last line of defence for memories written
before this policy existed.

Detection is deliberately conservative: a false positive costs one refused
"remember", a false negative leaks a credential into a vector store.
"""
import math
import re
from collections import Counter

_PATTERNS = {
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)",
    "OpenAI or Anthropic API key": r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}",
    "NVIDIA API key": r"\bnvapi-[A-Za-z0-9_\-]{20,}",
    "AWS access key": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
    "Slack token": r"\bxox[abprs]-[A-Za-z0-9\-]{10,}",
    "Google API key": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "Stripe key": r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}",
    "bearer token": r"(?i)\bbearer\s+[A-Za-z0-9_\-.=]{16,}",
}
_COMPILED = {name: re.compile(rx) for name, rx in _PATTERNS.items()}

# The wording rules: a name that says "secret" and the value given to it. Only the value is masked.
_WORDING = "password or secret value"
_MASK = "[REDACTED]"
_WORDS = (r"password|passwd|passphrase|passcode|pwd|pin|secret|token|api[_ -]?key|"
          r"access[_ -]?key|client[_ -]?secret|private[_ -]?key")
_CHARS = r"""[^\s"',;]{4,}"""
_UNMASKED = r"""(?!(?i:\[REDACTED\])(?![^\s"',;]))"""  # what redact() left is not a secret again
# Within quotes a password may hold , ; the other quote, and its own quote after a backslash. A backslash
# that only precedes the closing quote ("C:\dir\") is part of the value when no later quote closes it.
_INSIDE = r"(?:\\\S|(?!(?P=quote))\S){4,}"
_QUOTED = (r"""(?P<quote>["'])(?:(?P<value>(?:\\[^\r\n]|(?!(?P=quote))[^\r\n\\])++)(?P=quote)"""
           r"""|(?P<plain>(?:(?!(?P=quote))[^\r\n])++)(?P=quote))""")
# "password is x", "api_key = x": the name on its own.
_PROSE = re.compile(rf"""(?i)\b(?:{_WORDS})\b\s*(?:is|was|=|:|->)\s*["']?(?P<value>{_CHARS})""")
_NEXT = re.compile(r"""[^\S\r\n]+(?P<word>[^\s"',;]+)""")  # the next word on the same line
# Upper-case names: DB_PASSWORD, APP_SECRET_KEY, PGPASSWORD. One start per name keeps this linear.
_UPPER = (r"(?<![A-Za-z0-9_])(?P<name>(?:[A-Z0-9]+_)+(?:PASSWORD|PASSWD|PASSPHRASE|PASSCODE|PWD|PIN|SECRET|TOKEN|"
          r"API_?KEY|ACCESS_?KEY|CLIENT_?SECRET|PRIVATE_?KEY)|(?:[A-Z0-9]+_)*SECRET_?KEY|PGPASSWORD)")
# DB_PASSWORD=x, export MY_TOKEN="x", on one line.
_ENV_NAME = re.compile(
    _UPPER + rf"""[ \t]*=(?!=)[ \t]*(?P<quote>["'])?{_UNMASKED}(?P<value>(?(quote){_INSIDE}|{_CHARS}))""")
# YAML: DB_PASSWORD: x, where x ends the line (so that a type annotation or a sentence does not count).
_YAML = re.compile(_UPPER + rf"""[ \t]*:[ \t]+{_UNMASKED}(?P<value>{_CHARS})(?=[ \t]*(?:[#,}}\r\n]|$))""")
# A quoted value given to any name, db_password = "x", or to a quoted key, {"user_password": "x"}.
# Whether the name says "secret" is decided by _SECRET_NAME.
_ASSIGNED = re.compile(
    r"(?<![A-Za-z0-9_\-])(?P<name>[A-Za-z0-9_\-]++)"
    r"(?:[ \t]*(?:=(?!=)|:(?!=)|->)|[ \t]+(?:is|was)(?=[ \t]))[ \t]*" + _QUOTED)
_QUOTED_KEY = re.compile(
    r"""(?P<q>["'])(?P<name>[A-Za-z0-9_\- ]{1,80}+)(?P=q)[ \t]*:\s*""" + _QUOTED)
# JSON written inside a string: {\"password\": \"x\"}.
_NESTED = re.compile(
    r"""\\"(?P<name>[A-Za-z0-9_\- ]{1,80}+)\\"[ \t]*:\s*\\"(?P<value>[^"\\\r\n]++)\\\"""")
# The name is one of the words, or ends in one after _ - or a space, or in camelCase.
_SECRET_NAME = re.compile(
    rf"(?:^|[_ -])(?i:{_WORDS}|secret[_ -]?key)$"
    r"|[a-z0-9](?:Password|Passwd|Passphrase|Passcode|Pwd|Pin|Secret|Token|ApiKey|APIKey|AccessKey|SecretKey|"
    r"PrivateKey|ClientSecret)$|^PGPASSWORD$")
_PASSPHRASE_NAME = re.compile(r"(?i)(?:password|passwd|passphrase)$")

# Not a secret, for every rule but the first: words for "nothing" and type names, and references.
_NOTHING = frozenset("none null nil true false undefined str string bytes secretstr required optional "
                     "int float bool final any".split())
_REFERENCE = re.compile(r"\$(?:[{(]|env:|[A-Za-z_]\w*$)|\{|%\w+%$")  # $VAR, ${VAR}, $(cmd), {{ x }}, %VAR%
_CONSTANT = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$")  # DEFAULT_PASSWORD, "ANTHROPIC_API_KEY"
_CODE = re.compile(
    r"[A-Za-z_][\w.]*[(\[]"                                  # a call or a subscript: os.getenv(, env[
    r"|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$"                      # args.token
    r"|(?:[a-z]+_)*(?:password|passwd|pwd|secret|token|key)$")  # token, db_password
# No exception for decimals: "0.4111111111111111" is a number and a way to hide a card, and nothing
# tells the two apart. A long fraction that passes the card check is refused (callers round theirs).
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_TOKEN = re.compile(r"[A-Za-z0-9+/_\-=]{32,}")


def _luhn(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _entropy(s: str) -> float:
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


def _random_tokens(text):
    """Long, mixed-character, high-entropy strings: probably keys, not words."""
    for m in _TOKEN.finditer(text):
        tok = m.group()
        classes = sum(bool(re.search(rx, tok)) for rx in (r"[a-z]", r"[A-Z]", r"\d"))
        if classes == 3 and _entropy(tok) >= 4.0:
            yield m


def _is_passphrase(name, value, words) -> bool:
    """A quoted value of 2 to 4 words given to a password; not a label such as "Enter your password"."""
    if len(words) > 4 or not _PASSPHRASE_NAME.search(name) or value != value.strip():
        return False
    plain = [word.strip(".,:;!?()").lower() for word in words]
    return all(plain) and not _NOTHING.union({"password", "passwords", "passphrase"}).intersection(plain) \
        and all(any(ch.isalnum() for ch in word) for word in words) and not _REFERENCE.match(value)


def _is_secret(name, value, quoted) -> bool:
    """Whether a named value is one, not code, a reference or a word for nothing."""
    words = value.split()
    if len(words) > 1:
        return _is_passphrase(name, value, words)
    name = name.lower()
    if len(value) < 4 or words != [value] or value.upper() == _MASK:
        return False
    if value.lower().rstrip(")]}.:") in _NOTHING or _REFERENCE.match(value):
        return False
    # The name said again is not its value: RESET_PASSWORD = "reset_password", "Secret": "models.secret".
    said = value.rstrip(")]}:?").lower()
    bare = re.sub("[_ -]", "", name)
    if bare.endswith(re.sub("[_ -]", "", said)) or ("." in said and re.sub("[_-]", "", said.rsplit(".", 1)[1]) == bare):
        return False
    if _CONSTANT.match(value.rstrip(")]}:")):  # the name of another setting
        return False
    if name.endswith("token"):  # tokenizers: eos_token "</s>", PAD_TOKEN "[PAD]", EOS_TOKEN=50256
        if value[0] + value[-1] in ("<>", "[]") or (not quoted and value.isdigit()):
            return False
    return quoted or not _CODE.match(value.rstrip(")]}:"))


def _looks_secret(word) -> bool:
    """A word that follows a password and is likely more of it."""
    return len(word) >= 4 and (any(ch in "!@#$%^&*" for ch in word)
                               or (any(ch.isalpha() for ch in word) and any(ch.isdigit() for ch in word)))


def _prose(text):
    """Spans of the values after a name in running text: the value, then each next word on the line
    that looks secret. A mask that redact() left is not a value, but what follows it is looked at, so
    "password: [REDACTED] hunter22x" is still caught."""
    walked = 0  # no word is walked twice, which keeps this linear
    for m in _PROSE.finditer(text):
        if m["value"] != _MASK:
            yield m.span("value")
        pos = m.end("value")
        while (more := _NEXT.match(text, pos)) and more.start("word") >= walked:
            pos = walked = more.end()
            if more["word"] != _MASK:
                if not _looks_secret(more["word"]):
                    break
                yield more.span("word")


def _wording(text):
    """Spans of the values found by the wording rules."""
    yield from _prose(text)
    for rx in (_ENV_NAME, _YAML, _ASSIGNED, _QUOTED_KEY, _NESTED):
        for m in rx.finditer(text):
            if rx not in (_ENV_NAME, _YAML) and not _SECRET_NAME.search(m["name"]):
                continue
            group = "value" if m["value"] is not None else "plain"
            quoted = rx is _NESTED or bool(m.groupdict().get("quote"))
            if _is_secret(m["name"], m[group], quoted):
                yield m.span(group)


# Two credential formats as scans of whole runs: as single patterns they were quadratic, because every
# word boundary in a long run started a new attempt. The spans are the ones these patterns found:
#   \b[a-z][a-z0-9+.\-]*://[^\s/:@]+:[^\s/@]+@
#   \beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}
# (kind, runs, how a match starts in a run, least characters after that start, what follows the run)
_IN_RUNS = (
    ("credentials in a URL", re.compile(r"[a-z0-9+.\-]+"), re.compile(r"\b[a-z]"), 0,
     re.compile(r"://[^\s/:@]+:[^\s/@]+@")),
    ("JSON web token", re.compile(r"[A-Za-z0-9_\-]+"), re.compile(r"\beyJ"), 8,
     re.compile(r"\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}")),
)


def _in_runs(text):
    # What follows a run depends only on where the run ends, so its first possible start is the only one.
    for name, runs, first, least, rest in _IN_RUNS:
        end = 0
        for run in runs.finditer(text):
            if run.start() < end:  # inside the match before
                continue
            head = first.search(text, run.start(), run.end())
            if head and run.end() - head.end() >= least and (tail := rest.match(text, run.end())):
                end = tail.end()
                yield name, head.start(), end


def _matches(text):
    """(kind, start, end) of every secret: what to mask."""
    for name, rx in _COMPILED.items():
        for m in rx.finditer(text):
            yield name, *m.span()
    yield from _in_runs(text)
    for span in _wording(text):
        yield _WORDING, *span
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            yield "payment card number", *m.span()
    for m in _random_tokens(text):
        yield "random-looking token", *m.span()


# Findings matched from wording ("the token is ...") rather than a credential's
# format. Fine as a hard rule for short personal memories, but skills legitimately
# explain keys and tokens, so for skills these are warnings a human reviews.
WORDING_KINDS = frozenset({_WORDING})


def split_findings(kinds) -> tuple[list[str], list[str]]:
    """(concrete credential kinds, wording-based kinds) of ``find_secrets`` results."""
    return [k for k in kinds if k not in WORDING_KINDS], [k for k in kinds if k in WORDING_KINDS]


def find_secrets(text: str) -> list[str]:
    """Names of the kinds of secrets found in ``text`` (empty if none)."""
    return sorted({name for name, _, _ in _matches(text or "")})


def _mask(text):
    spans = sorted({(start, end) for _, start, end in _matches(text)})
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:  # overlapping matches: one mask
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    out: list[str] = []
    last = 0
    for start, end in merged:
        out += text[last:start], _MASK
        last = end
    out.append(text[last:])
    return "".join(out)


def redact(text: str) -> str:
    """``text`` with every detected secret replaced by ``[REDACTED]``."""
    text = text or ""
    for _ in range(5):  # a mask can leave a new finding ("[REDACTED]/rest"): go on until nothing changes
        masked = _mask(text)
        if masked == text:
            break
        text = masked
    return text
