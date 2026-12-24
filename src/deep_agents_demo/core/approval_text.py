"""How outside text is shown in an approval, so that it can't add lines that read as part of the
prompt or push it off the screen."""
import re

# What str.splitlines() (and so a terminal) may take for the end of a line.
LINE_BREAKS = re.compile("[\\n\\r\\x0b\\x0c\\x1c\\x1d\\x1e\\x85\\u2028\\u2029]")
# Characters that draw nothing without being Unicode spaces (the emoji joiners are not among them).
UNDRAWN = "\\u2800\\u3164\\u115f\\u1160\\uffa0\\u200b\\u2060-\\u2064\\ufeff\\u00ad\\u180e"
_BLANK_RUN = re.compile(f"[\\s{UNDRAWN}]{{9,}}")
MAX_FIELD = 500  # characters of a one-line field


def unbroken(text) -> str:
    """``text`` with its line breaks shown as ``\n`` and so on, so it stays one line."""
    return LINE_BREAKS.sub(lambda found: found.group().encode("unicode_escape").decode(), str(text))


def collapsed(text) -> str:
    """``unbroken``, with a long run of blank characters counted instead of shown."""
    def count(run):
        kind = "spaces" if run.group().isspace() else "blank characters"
        return f"[{len(run.group())} {kind}]"
    return _BLANK_RUN.sub(count, unbroken(text))


def one_line(text) -> str:
    """The rule for a one-line field of an approval: no line break, no screenful of blanks, no
    more than ``MAX_FIELD`` characters. What it hides must be in the request's full text."""
    text = collapsed(text)
    more = len(text) - MAX_FIELD
    return text if more <= 0 else f"{text[:MAX_FIELD]}… [{more} more characters; see the full text]"
