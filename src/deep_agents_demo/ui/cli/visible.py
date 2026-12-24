"""Text from outside the app (the model, tools, files, errors) as it may be put on screen.

A terminal obeys the control characters it is sent: they can move the cursor, erase a line or
write the clipboard, and bidi controls reorder what is read. Each one is shown as an escape
instead. This is for display only: what runs or is saved is never changed.

``strict`` is for what a person checks letter by letter, approvals and file names: there the
characters nobody can see are spelled out too. Prose keeps them (Hebrew and Arabic use the
direction marks). The joiners ZWJ and ZWNJ and the variation selectors are spelled out only where
they can only hide (see ``_marks``): Persian, Hindi, emoji, keycaps and CJK need them.
``approval`` is ``strict`` plus the spaces a shell doesn't split on.
"""
import re

# C0 except newline and tab, DEL, C1, and the bidi embeddings, overrides and isolates.
_CONTROLS = "\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069"
# Zero-width, blank and invisible characters (fillers, the braille blank, the unassigned
# ignorables), line and paragraph separators, direction marks, format controls, tags.
_UNSEEN = "\xad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e\u200b\u200e\u200f\u2028\u2029\u2060-\u2065" \
          "\u206a-\u206f\u2800\u3164\ufeff\uffa0\ufff0-\ufffb\U0001bca0-\U0001bca3\U0001d173-\U0001d17a" \
          "\U000e0000-\U000e00ff\U000e01f0-\U000e0fff"
_JOINERS = "\u200c\u200d"
_SELECTORS = "\u180b-\u180d\u180f\ufe00-\ufe0f\U000e0100-\U000e01ef"
# A subdivision flag: the only use of tags that is seen. Its code is 3 to 6 letters or digits
# ("gbsct"), so a sentence can't be smuggled in as one.
_FLAG = "\U0001f3f4[\U000e0030-\U000e0039\U000e0061-\U000e007a]{3,6}\U000e007f"
_HIDDEN = re.compile(f"[{_CONTROLS}]")
# Group 1: a flag, kept. Group 2: a run of joiners and selectors, judged by what surrounds it.
_STRICT = re.compile(f"({_FLAG})|([{_JOINERS}{_SELECTORS}]+)|[{_CONTROLS}{_UNSEEN}]")
_ALWAYS = re.compile(f"[{_CONTROLS}{_UNSEEN}]")
# The spaces other than U+0020 and U+3000 (CJK names): they look like one and don't separate.
_SPACES = re.compile("[\xa0\u1680\u2000-\u200a\u202f\u205f]")


def _escape(char: str) -> str:
    code = ord(char)
    return f"\\x{code:02x}" if code < 256 else f"\\u{code:04x}" if code < 0x10000 else f"\\U{code:08x}"


def _marks(run: str, before: str, after: str, hide) -> str:
    """A run of joiners and selectors between ``before`` and ``after`` ("" at an end), with those
    that can only hide replaced by ``hide``. Three or more in a row: all of them, whatever surrounds
    them (text needs two at most, an emoji's selector and joiner). Below that, a joiner: when the run has nothing but ASCII around
    it, or its own two neighbours are ASCII or joiners. A selector: after ASCII (except in a whole
    keycap), or right after another selector. A character that is spelled out counts as ASCII."""
    if run == "\ufe0f" and before and before in "0123456789#*" and after == "\u20e3":
        return run
    if len(run) > 2:
        return "".join(map(hide, run))
    before, after = ("" if _ALWAYS.match(c) else c for c in (before, after))

    def hides(c):
        return c.isascii() or c in _JOINERS  # "" is ASCII

    out = []
    for at, char in enumerate(run):
        previous = run[at - 1] if at else before
        following = run[at + 1] if at + 1 < len(run) else after
        if char in _JOINERS:
            hidden = (before.isascii() and after.isascii()) or (hides(previous) and hides(following))
        else:
            hidden = before.isascii() or (at > 0 and previous not in _JOINERS)
        out.append(hide(char) if hidden else char)
    return "".join(out)


def _hidden(text: str, strict: bool, hide) -> str:
    """``text`` with each character to be spelled out replaced by ``hide`` of it."""
    def replace(match):
        if match.lastindex == 1:
            return match.group()
        if match.lastindex == 2:
            whole, start, end = match.string, match.start(), match.end()
            return _marks(match.group(), whole[start - 1:start], whole[end:end + 1], hide)
        return hide(match.group())
    return (_STRICT if strict else _HIDDEN).sub(replace, text)


def visible(text, strict: bool = False) -> str:
    """``text`` with CRLF as LF and every other hidden character spelled out (``\\x1b``)."""
    return _hidden(str(text).replace("\r\n", "\n"), strict, _escape)


def approval(text) -> str:
    """``visible`` for what a person approves. The spaces first: spelled out, they are ASCII to
    the joiners beside them."""
    return visible(_SPACES.sub(lambda m: _escape(m.group()), str(text)), strict=True)


def one_row(text, strict: bool = False) -> str:
    """``visible`` for a place that must stay one row."""
    return visible(text, strict).replace("\n", " ").replace("\t", " ")


def shown_name(text) -> str:
    """A file name or path as it is listed: one row, strict."""
    return one_row(text, strict=True)


def masked(text: str, strict: bool = False) -> str:
    """Each hidden character as one "\ufffd", so that widths already laid out stay right."""
    return _hidden(text, strict, lambda _char: "\ufffd")
