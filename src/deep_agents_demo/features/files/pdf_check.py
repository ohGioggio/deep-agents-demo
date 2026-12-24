"""The PDF check of a delivered file: no scripts, launch actions or actions that reach another
machine. It reads the file's tokens, then its bytes, within the limits below."""
import bisect
import re
import zlib

MAX_PDF_INFLATED = 256 * 1024 * 1024  # all a PDF's object streams together, inflated to be checked
MAX_PDF_STREAM = 64 * 1024 * 1024  # one object stream inflated
MAX_PDF_TOKENS = 4_000_000  # tokens outside streams: past this a PDF is too complex to check
MAX_PDF_STREAMS = 500_000  # "stream" keywords anywhere in the bytes
# PDF names that run something or reach another machine (a //host path leaks the Windows
# login hash, as an Office link does): action types, a script, an XFA form (its scripts run
# on open). Matched as whole names, #xx escapes undone.
#
# The PDF check is best effort: a blocklist over a format this flexible can't be complete
# (a reader may also decode filters or encryption this check doesn't). It refuses what the
# PDFs an agent makes (reportlab, matplotlib, LibreOffice) never contain.
PDF_ACTIONS = {b"JavaScript", b"JS", b"Launch", b"GoToR", b"GoToE", b"SubmitForm", b"ImportData",
               b"Rendition", b"XFA"}
_PDF_ESCAPE = re.compile(rb"#([0-9A-Fa-f]{2})")
# The PDF tokens that matter, outside strings: a comment, << or >>, a hex string, a name,
# the start of a literal string (read by _skip_string), [ or ], and the keywords obj and
# stream. Everything else (numbers, other keywords, spaces) is skipped by the regex itself.
_PDF_TOKEN = re.compile(rb"%[^\r\n]*|<<|>>|<[^<>]*>|/[^\x00\t\n\f\r /<>\[\]()%{}]*|\(|[\[\]]|"
                        rb"(?<![A-Za-z])(?:obj|stream)(?![A-Za-z])")
_PDF_STRING_PART = re.compile(rb"[()\\]")
# Anywhere in the bytes (readers reach objects through the xref offsets, so one can sit
# where a front-to-back read sees stream data or nothing): an action type that runs
# something, or an indirect /S, which no generator writes; a /JS script; an /XFA form.
# Linear: possessive, no nesting.
_WS = rb"[\x00\t\n\f\r ]"
_NAME_END = rb"(?![^\x00\t\n\f\r /<>\[\]()%{}])"
_REFERENCE = rb"\d++" + _WS + rb"++\d++" + _WS + rb"++R"
_PDF_ACTION_RAW = re.compile(
    rb"/S" + _WS + rb"*+(?:/(?:" + b"|".join(sorted(PDF_ACTIONS)) + rb")" + _NAME_END + rb"|" + _REFERENCE + rb")"
    rb"|/JS" + _WS + rb"*+(?:[(<]|" + _REFERENCE + rb")|/XFA" + _NAME_END)
# PDFium (Chrome, Edge) also reads the bytes 0x80 and 0xFF as spaces. The two checks below
# know it, with sets of their own: they only add refusals. The patterns above, and the token
# reader, stay with the standard's spaces, as other parts depend on them.
_LOOSE_WS = rb"[\x00\t\n\f\r \x80\xff]"
_LOOSE_NAME_END = rb"(?![^\x00\t\n\f\r \x80\xff/<>\[\]()%{}])"
_LOOSE_REFERENCE = rb"\d++" + _LOOSE_WS + rb"++\d++" + _LOOSE_WS + rb"++R"
_PDF_ACTION_LOOSE = re.compile(
    rb"/S" + _LOOSE_WS + rb"*+(?:/(?:" + b"|".join(sorted(PDF_ACTIONS)) + rb")" + _LOOSE_NAME_END + rb"|"
    + _LOOSE_REFERENCE + rb")"
    rb"|/JS" + _LOOSE_WS + rb"*+(?:[(<]|" + _LOOSE_REFERENCE + rb")|/XFA" + _LOOSE_NAME_END)
# A comment after /S, also found anywhere. The random bytes of an image can look like its
# start ("/S%"), so it counts only when what a reader takes as the value, past every comment
# and space, is an action's name or an indirect reference (which may hold comments too).
_PDF_S_COMMENT = re.compile(rb"/(?:S|#53)" + _LOOSE_WS + rb"*+(?=%)")
_PDF_SKIP = re.compile(rb"(?:" + _LOOSE_WS + rb"++|%[^\r\n]*+)*+")
_PDF_NAME = re.compile(rb"/[^\x00\t\n\f\r \x80\xff/<>\[\]()%{}]*+")
_GAP = rb"(?:" + _LOOSE_WS + rb"++|%[^\r\n]*+)++"
_NUMBER = rb"[+\-.]*+\d[+\-.\d]*+"  # as loose as a lenient reader: "+3", "3."
_PDF_SPLIT_REFERENCE = re.compile(_NUMBER + _GAP + _NUMBER + rb"(?:" + _GAP + rb")?+R")  # "3 0R" too
_PDF_ANY_STREAM = re.compile(rb"(?<!end)stream\r?\n")  # "endstream" ends one, it starts none
_PDF_OBJECT_STREAM = re.compile(rb"/(?:ObjStm|First)" + _NAME_END)  # /N and /First make one
_PDF_PLAIN_FLATE = re.compile(rb"/Filter" + _WS + rb"*+(?:/FlateDecode" + _NAME_END + rb"|\[" + _WS
                              + rb"*+/FlateDecode" + _WS + rb"*+\])")


def _size(count: int) -> str:
    if count < 1024:
        return f"{count} B"
    if count < 1024 * 1024:
        return f"{count / 1024:.1f} KB"
    return f"{count / 1024 / 1024:.1f} MB"


def _unescape(raw: bytes) -> bytes:
    return _PDF_ESCAPE.sub(lambda m: bytes([int(m[1], 16)]), raw)


def _action_after_comment(data: bytes) -> bytes | None:
    """The first ``/S``, comment, action value in ``data``, or None."""
    skipped_to = 0
    for found in _PDF_S_COMMENT.finditer(data):
        if found.end() < skipped_to:
            continue  # inside comments already skipped: it leads to the same value (keeps this linear)
        at = skipped_to = _PDF_SKIP.match(data, found.end()).end()
        name = _PDF_NAME.match(data, at)
        if name:
            value = name if _unescape(name.group()[1:]) in PDF_ACTIONS else None
        else:
            value = _PDF_SPLIT_REFERENCE.match(data, at)
        if value:
            return data[found.start():value.end()]
    return None


class _PdfProblem(Exception):
    """What is wrong with the PDF, worded to follow its name."""


def _skip_string(data: bytes, at: int) -> int:
    """Just past the literal string whose "(" ends at ``at`` (nested parentheses, escapes)."""
    depth = 1
    while depth:
        found = _PDF_STRING_PART.search(data, at)
        if found is None:
            raise _PdfProblem("can't be read as a PDF (a string never ends)")
        at = found.end()
        if found.group() == b"\\":
            at += 1
        else:
            depth += 1 if found.group() == b"(" else -1
    return at


class _PdfScan:
    """Reads a PDF's tokens the way a reader does: comments, strings and stream data are
    skipped, names are matched whole with #xx escapes undone, and each object stream (where
    objects are packed) is inflated and read too. Raises _PdfProblem."""

    def __init__(self):
        self.tokens = 0
        self.inflated = 0

    def scan(self, data: bytes, streams: bool = True) -> None:
        # The object's own dictionary: its top-level tokens since the last "obj" (a nested
        # dictionary's /Filter or /Type is not the stream's).
        dictionary, depth, at = [], 0, 0
        while at is not None:
            start, at = at, None  # set again when a string or a stream is jumped over
            for token in _PDF_TOKEN.finditer(data, start):
                text = token.group()
                self.tokens += 1
                if self.tokens > MAX_PDF_TOKENS:
                    raise _PdfProblem("is too complex to check (too many objects)")
                first = text[0]
                if first == 0x25 or first == 0x3C and text != b"<<":  # % a comment, < a hex string
                    continue
                if first == 0x28:  # (
                    at = _skip_string(data, token.end())
                    break
                if first == 0x2F:  # /
                    if b"#" in text:
                        text = b"/" + _unescape(text[1:])
                    if text[1:] in PDF_ACTIONS:
                        raise _PdfProblem(f"contains scripts, launch or remote actions ({text.decode('latin-1')}); "
                                          "build the PDF without them")
                if text == b"obj":
                    dictionary, depth = [], 0
                elif text == b"stream":
                    if streams:
                        at = self._stream(data, token.end(), dictionary)
                        dictionary, depth = [], 0
                        break
                elif text == b"<<":
                    depth += 1
                elif text == b">>":
                    depth = max(depth - 1, 0)
                elif depth <= 1:
                    dictionary.append(text)

    def _stream(self, data: bytes, at: int, dictionary: list) -> int:
        """Past the stream that starts at ``at``; an object stream's content is read too."""
        end = data.find(b"endstream", at)
        if end < 0:
            raise _PdfProblem("can't be read as a PDF (a stream never ends)")
        start = at + (2 if data[at:at + 2] == b"\r\n" else 1 if data[at:at + 1] in (b"\n", b"\r") else 0)
        if b"/ObjStm" in dictionary or b"/First" in dictionary:
            self.scan(self._inflate(dictionary, memoryview(data)[start:end]), streams=False)
        return end + len(b"endstream")

    def _inflate(self, dictionary: list, body) -> bytes:
        unsupported = _PdfProblem("has an object stream it can't check (only plain /FlateDecode is read)")
        if b"/DecodeParms" in dictionary or b"/DP" in dictionary or dictionary.count(b"/Filter") > 1:
            raise unsupported
        if b"/Filter" not in dictionary:
            return bytes(body)
        after = dictionary[dictionary.index(b"/Filter") + 1:]
        if after[:1] != [b"/FlateDecode"] and after[:3] != [b"[", b"/FlateDecode", b"]"]:
            raise unsupported
        content = self._flate(body, strict=True)
        if content is None:
            raise _PdfProblem("has an object stream it can't check (it is damaged)")
        return content

    def _flate(self, body, strict: bool = False) -> bytes | None:
        """``body`` inflated, within the limits. A damaged stream gives what inflated before
        the damage (readers show that much too), or None when strict or when nothing did."""
        limit = min(MAX_PDF_STREAM, MAX_PDF_INFLATED - self.inflated)
        inflater, content = zlib.decompressobj(), bytearray()
        try:
            for start in range(0, len(body), 1 << 16):  # max_length stops it once past the limit
                content += inflater.decompress(body[start:start + (1 << 16)], limit + 1 - len(content))
                if len(content) > limit or inflater.eof:
                    break
        except zlib.error:
            if strict:
                return None
        self.inflated += len(content)
        if len(content) > limit:
            what = (f"one is over {_size(MAX_PDF_STREAM)}" if limit == MAX_PDF_STREAM
                    else f"together they are over {_size(MAX_PDF_INFLATED)}")
            raise _PdfProblem(f"is too large to check (its object streams inflate too far: {what})")
        return bytes(content) if content else None

    def raw(self, data: bytes) -> None:
        """The second read, for what a reader may reach through the xref where the first read
        saw stream data or no object at all: the actions in ``_PDF_ACTION_RAW`` anywhere in
        the bytes, and inside every object stream found by its dictionary's /ObjStm or /First
        (it must be plain Flate or unfiltered). Other streams (images, fonts) are not inflated."""
        self._match(data)
        starts = [found.end() for found in _PDF_ANY_STREAM.finditer(data)]
        if len(starts) > MAX_PDF_STREAMS:
            raise _PdfProblem("is too complex to check (too many streams)")
        ends = [found.start() for found in re.finditer(rb"endstream", data)]
        for start in starts:
            window = data[max(0, start - 1024):start]
            head = _unescape(window[window.rfind(b"obj") + 3:] if b"obj" in window else window)
            if not _PDF_OBJECT_STREAM.search(head):
                continue
            if b"/Filter" not in head:
                continue  # unfiltered: its bytes were matched with the whole file
            if (head.count(b"/Filter") > 1 or b"/DecodeParms" in head or b"/DP" in head
                    or not _PDF_PLAIN_FLATE.search(head)):
                raise _PdfProblem("has an object stream it can't check (only plain /FlateDecode is read)")
            after = bisect.bisect_left(ends, start)
            content = self._flate(memoryview(data)[start:ends[after] if after < len(ends) else len(data)],
                                  strict=True)
            if content is None:
                raise _PdfProblem("has an object stream it can't check (it is damaged)")
            self._match(content)

    @staticmethod
    def _match(data) -> None:
        data = bytes(data)
        plain = _unescape(data)
        found = _PDF_ACTION_RAW.search(plain) or _PDF_ACTION_LOOSE.search(plain)
        # A comment is looked for in the bytes as written too: there "#0A" doesn't end it.
        action = found.group() if found else _action_after_comment(data) or _action_after_comment(plain)
        if action:
            raise _PdfProblem(f"contains scripts, launch or remote actions "
                              f"({action[:40].decode('latin-1')!r}); build the PDF without them")


def _check_pdf(name: str, data: bytes) -> str | None:
    """Refuse scripts, launch actions and actions that reach another machine."""
    try:
        scan = _PdfScan()
        scan.scan(data)
        scan.raw(data)
    except _PdfProblem as problem:
        return f"{name} {problem}"
    return None
