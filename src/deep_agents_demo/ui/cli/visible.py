"""Text from outside the app (the model, tools, files, errors) as it may be put on screen.

A terminal obeys the control characters it is sent: they can move the cursor, erase a line or
write the clipboard, and bidi controls reorder what is read. Each one is shown as an escape
instead. This is for display only: what runs or is saved is never changed.

``strict`` is for what a person checks letter by letter, approvals and file names: there the
characters nobody can see are spelled out too. Prose keeps them (Hebrew and Arabic use the
direction marks). The joiners ZWJ and ZWNJ and the variation selectors always stay.
"""
import re

# C0 except newline and tab, DEL, C1, and the bidi embeddings, overrides and isolates.
_CONTROLS = "\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069"
# Zero-width and invisible characters, line and paragraph separators, direction marks, tags.
_UNSEEN = "\xad\u061c\u180e\u200b\u200e\u200f\u2028\u2029\u2060-\u2064\u206a-\u206f\ufeff\ufff9-\ufffb" \
          "\U000e0000-\U000e007f"
# A subdivision flag: the only use of tags that is seen. Its code is 3 to 6 letters or digits
# ("gbsct"), so a sentence can't be smuggled in as one.
_FLAG = "\U0001f3f4[\U000e0030-\U000e0039\U000e0061-\U000e007a]{3,6}\U000e007f"
_HIDDEN = re.compile(f"[{_CONTROLS}]")
_STRICT = re.compile(f"({_FLAG})|[{_CONTROLS}{_UNSEEN}]")  # group 1: a flag, kept


def _escape(match: re.Match) -> str:
    if match.lastindex:
        return match.group()
    code = ord(match.group())
    return f"\\x{code:02x}" if code < 256 else f"\\u{code:04x}" if code < 0x10000 else f"\\U{code:08x}"


def visible(text, strict: bool = False) -> str:
    """``text`` with CRLF as LF and every other hidden character spelled out (``\\x1b``)."""
    return (_STRICT if strict else _HIDDEN).sub(_escape, str(text).replace("\r\n", "\n"))


def one_row(text, strict: bool = False) -> str:
    """``visible`` for a place that must stay one row."""
    return visible(text, strict).replace("\n", " ").replace("\t", " ")


def shown_name(text) -> str:
    """A file name or path as it is listed: one row, strict."""
    return one_row(text, strict=True)


def masked(text: str, strict: bool = False) -> str:
    """Each hidden character as one "\ufffd", so that widths already laid out stay right."""
    return (_STRICT if strict else _HIDDEN).sub(lambda m: m.group() if m.lastindex else "\ufffd", text)
