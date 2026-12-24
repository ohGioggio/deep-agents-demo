"""Checks a delivered file must pass before it is kept.

Each check returns the problem in words the agent can act on ("... is not valid
JSON: ..."), or None. Images are checked by content, never by name; text must be
UTF-8 and free of credentials (the same scanner as memory and skills).
"""
import bisect
import csv
import html
import io
import json
import re
import unicodedata
import xml.etree.ElementTree as ElementTree
import zipfile
import zlib
from html.parser import HTMLParser
from pathlib import PurePosixPath
from xml.parsers import expat

from deep_agents_demo.core.media import sniff
from deep_agents_demo.core.secrets import find_secrets, split_findings
from deep_agents_demo.models.media import BINARY_KINDS, IMAGE_KINDS, IMAGE_TYPES

ALLOWED = (".md", ".txt", ".csv", ".html", ".tex", ".svg", ".json", ".png", ".jpg", ".jpeg",
           ".docx", ".xlsx", ".pptx", ".pdf")
TEXT_LIMIT = 5 * 1024 * 1024
IMAGE_LIMIT = 20 * 1024 * 1024
BINARY_LIMIT = 50 * 1024 * 1024
MAX_PARTS = 10_000  # entries in an Office ZIP
MAX_DIRECTORY = 4 * 1024 * 1024  # bytes of an Office ZIP's central directory
MAX_SHEETS_SHOWN = 20
OUTSIDE_LINK = "links to an outside file"  # in the refusal; send_file removes what it can
MAX_SHEET_NAME = 64
DESCRIBE_READ = 1024 * 1024  # the most of any ZIP entry that is ever inflated
PART_READ = 8 * 1024 * 1024  # the most of one checked Office part (content types, relationships)
MAX_CHECKED = 32 * 1024 * 1024  # all an Office file's checked parts together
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
# the file a ZIP must hold to be this kind of Office file, and what to call it
OFFICE = {"docx": ("word/document.xml", "a Word document"),
          "xlsx": ("xl/workbook.xml", "an Excel workbook"),
          "pptx": ("ppt/presentation.xml", "a PowerPoint presentation")}


def clean_name(path: str) -> str:
    """The file's name as kept: base name only, lowercase extension, spaces as "-", letters
    and digits of any language kept (composed, "città" not "citta" + accent), anything
    else unusual as "_". ValueError when there is no name or extension."""
    base = unicodedata.normalize("NFC", PurePosixPath(str(path).replace("\\", "/")).name)
    stem, dot, extension = base.rpartition(".")
    if base.startswith("."):
        raise ValueError(f"{path!r}: a file name can't start with a dot; use e.g. report.md")
    if not dot or not stem.strip(" ._") or not extension:
        raise ValueError(f"{path!r} needs a file name with an extension, e.g. report.md")
    stem = re.sub(r"[^\w.-]", "_", re.sub(r"\s+", "-", stem.strip()))
    return f"{stem}.{extension.lower()}"


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = 0

    def handle_starttag(self, tag, attrs):
        self.tags += 1


def _check_text(suffix: str, text: str) -> str | None:
    try:
        return _check_format(suffix, text)
    except (csv.Error, RecursionError, ValueError) as error:  # e.g. a huge CSV field, deep nesting
        return f"it can't be read as {suffix[1:].upper()}: {type(error).__name__}: {str(error)[:200]}"


def _check_format(suffix: str, text: str) -> str | None:
    if suffix == ".json":
        try:
            json.loads(text.removeprefix("\ufeff"))  # the BOM Windows editors write is allowed
        except ValueError as error:
            return f"it is not valid JSON: {error}"
    elif suffix == ".csv":
        rows = [row for row in csv.reader(io.StringIO(text)) if row]
        widths = {len(row) for row in rows}
        if len(widths) > 1:
            return (f"the CSV rows have different numbers of columns ({', '.join(map(str, sorted(widths)))}); "
                    "every row needs the same columns")
    elif suffix == ".svg":
        try:
            root = ElementTree.fromstring(text)
        except ElementTree.ParseError as error:
            return f"it is not valid SVG (XML): {error}"
        if root.tag.rsplit("}", 1)[-1] != "svg":
            return "an SVG file must have an <svg> root element"
    elif suffix == ".html":
        parser = _Tags()
        parser.feed(text)
        if not parser.tags:
            return "it has no HTML tags; write an HTML page, or send it as .txt or .md"
    return None


def _directory_size(data: bytes) -> int | None:
    """The size the end-of-central-directory record claims for the directory (None if no record)."""
    tail = data[-(65_535 + 22):]
    at = tail.rfind(b"PK\x05\x06")
    if at < 0 or len(tail) < at + 16:
        return None
    return int.from_bytes(tail[at + 12:at + 16], "little")


def _check_binary(name: str, kind: str, data: bytes) -> str | None:
    if len(data) > BINARY_LIMIT:
        return f"{name} is larger than {BINARY_LIMIT // (1024 * 1024)} MB"
    if kind == "pdf":
        if not data.startswith(b"%PDF-"):
            return f"{name} is not a PDF (checked by its content)"
        return _check_pdf(name, data)
    directory = _directory_size(data)
    if directory is not None and directory > MAX_DIRECTORY:
        return f"{name} has too many parts (its directory is {_size(directory)}; at most {_size(MAX_DIRECTORY)})"
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        names = archive.namelist()  # the names only: nothing is inflated
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError, ValueError, NotImplementedError):
        return f"{name} can't be read as a ZIP-based Office file (damaged or truncated)"
    if len(names) > MAX_PARTS:
        return f"{name} has too many parts ({len(names)}; at most {MAX_PARTS})"
    if len({entry.casefold() for entry in names}) != len(names):  # which copy a reader takes varies
        return f"{name} has a part stored twice; build the file again"
    if any(info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for info in infos):
        return f"{name} uses an unsupported compression (only stored and deflated entries are accepted)"
    required, what = OFFICE[kind]
    if "[Content_Types].xml" not in names or required not in names:
        return f"{name} is not {what} (checked by its content)"
    if any(entry.lower().endswith("vbaproject.bin") or entry.lower().startswith("xl/macrosheets/") for entry in names):
        return f"{name} is macro-enabled (it contains VBA macros); build the file without macros"
    return _check_parts(name, archive, names)


def _xml_elements(raw: bytes) -> list[tuple[str, dict]]:
    """(local name, attributes) of every element, as an XML parser reads them: any encoding,
    character references decoded, quoting and prefixes as written. ValueError for broken
    XML or a DOCTYPE (so no entities, and no entity bombs)."""
    found = []
    parser = expat.ParserCreate(namespace_separator=" ")

    def refuse(*_args):
        raise ValueError("a DOCTYPE is not allowed")
    parser.StartDoctypeDeclHandler = refuse
    parser.EntityDeclHandler = refuse
    parser.StartElementHandler = lambda tag, attributes: found.append((tag.rsplit(" ", 1)[-1], attributes))
    try:
        parser.Parse(raw, True)
    except expat.ExpatError as error:
        raise ValueError(str(error)) from error
    return found


def _check_parts(name: str, archive: zipfile.ZipFile, names: list) -> str | None:
    """The content types (no macros) and every relationships part (no outside links), each
    read whole and parsed: a part too large to read whole is refused, not half-checked."""
    budget = MAX_CHECKED
    for entry in ["[Content_Types].xml", *(n for n in names if n.lower().endswith(".rels"))]:
        try:
            with archive.open(entry) as stream:
                raw = stream.read(PART_READ + 1)
        except Exception:
            return f"{name} can't be read as a ZIP-based Office file (its part {entry} is damaged)"
        budget -= len(raw)
        if len(raw) > PART_READ or budget < 0:
            return f"{name} is too large to check (its part {entry} is over {_size(PART_READ)})"
        if not raw.strip():
            continue  # declares nothing
        try:
            elements = _xml_elements(raw)
        except ValueError as error:
            return f"{name} can't be read as a ZIP-based Office file (its part {entry}: {str(error)[:100]})"
        if entry == "[Content_Types].xml":
            values = " ".join(value for _tag, attributes in elements for value in attributes.values()).lower()
            if "macroenabled" in values or "vbaproject" in values:
                return f"{name} is macro-enabled (its content types declare macros); build the file without macros"
            continue
        for tag, attributes in elements:
            # By local name: a prefixed TargetMode or Type counts as much as a plain one.
            values = {}
            for key, value in attributes.items():
                values.setdefault(key.rsplit(" ", 1)[-1], []).append(value)
            external = any(mode != "Internal" for mode in values.get("TargetMode", []))
            kinds = {kind.rstrip("/").rsplit("/", 1)[-1] for kind in values.get("Type", [])}
            if tag == "Relationship" and external and kinds != {"hyperlink"}:
                # Word fetches a remote template (or a linked image, a frame...) as soon as
                # the file opens, which can leak the Windows login hash. Hyperlinks are
                # external too, but they are only followed when clicked.
                return (f"{name} {OUTSIDE_LINK} that opens with it (in {entry}); "
                        "remove the attached template or linked file")
    return None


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


def size_limit(name: str) -> int:
    """The most bytes a file of this name may have, so a larger one needn't be read at all."""
    kind = PurePosixPath(name).suffix.lower()[1:]
    return IMAGE_LIMIT if kind in IMAGE_KINDS else BINARY_LIMIT if kind in BINARY_KINDS else TEXT_LIMIT


def validate(name: str, data: bytes) -> str | None:
    """None if the file can be kept, else what is wrong with it."""
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in ALLOWED:
        return f"{name}: files of this type can't be sent; use one of {', '.join(ALLOWED)}"
    if suffix[1:] in IMAGE_KINDS:
        if len(data) > IMAGE_LIMIT:
            return f"{name} is larger than {IMAGE_LIMIT // (1024 * 1024)} MB"
        if sniff(data) != IMAGE_TYPES[suffix[1:]]:
            kind = "PNG" if suffix == ".png" else "JPEG"
            return f"{name} is not a {kind} image (checked by its content)"
        return None
    if suffix[1:] in BINARY_KINDS:
        return _check_binary(name, suffix[1:], data)
    if len(data) > TEXT_LIMIT:
        return f"{name} is larger than {TEXT_LIMIT // (1024 * 1024)} MB"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return f"{name} is not UTF-8 text"
    if not text.lstrip("\ufeff").strip():
        return f"{name} is empty"
    problem = _check_text(suffix, text)
    if problem:
        return f"{name}: {problem}"
    credentials, _wording = split_findings(find_secrets(text))
    if credentials:
        return f"{name} contains what looks like a credential ({', '.join(credentials)}); remove it"
    return None


def _size(count: int) -> str:
    if count < 1024:
        return f"{count} B"
    if count < 1024 * 1024:
        return f"{count / 1024:.1f} KB"
    return f"{count / 1024 / 1024:.1f} MB"


def describe(name: str, data: bytes) -> str:
    """A short description for the agent, e.g. "csv, 12 rows x 4 columns"."""
    kind = PurePosixPath(name).suffix.lstrip(".").lower()
    if kind in BINARY_KINDS:
        return _describe_binary(kind, data)
    if kind == "csv":
        try:
            rows = [row for row in csv.reader(io.StringIO(data.decode("utf-8"))) if row]
            return f"csv, {len(rows)} rows x {len(rows[0]) if rows else 0} columns"
        except (csv.Error, UnicodeDecodeError):
            pass
    return f"{kind}, {_size(len(data))}"


def _inflate(data: bytes, entry: str) -> bytes:
    """At most ``DESCRIBE_READ`` bytes of one ZIP entry."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive, archive.open(entry) as stream:
        return stream.read(DESCRIBE_READ)


def _cut(text: str) -> str:
    return text if len(text) <= MAX_SHEET_NAME else text[:MAX_SHEET_NAME - 1] + "…"


def _describe_binary(kind: str, data: bytes) -> str:
    try:
        if kind == "pdf":
            pages = len(re.findall(rb"/Type\s*/Page[^s]", data))
            return f"{pages} page{'' if pages == 1 else 's'}" if pages else "PDF"
        if kind == "xlsx":
            xml = _inflate(data, "xl/workbook.xml").decode("utf-8", errors="replace")
            sheets = [_cut(html.unescape(n)) for n in re.findall(r"<(?:\w+:)?sheet\s[^>]*?\bname=\"([^\"]*)\"", xml)]
            if not sheets:
                return "workbook"
            shown = sheets[:MAX_SHEETS_SHOWN] + ([f"+{len(sheets) - MAX_SHEETS_SHOWN} more"] if len(sheets) > MAX_SHEETS_SHOWN else [])
            return f"{len(sheets)} sheet{'' if len(sheets) == 1 else 's'}: {', '.join(shown)}"
        if kind == "pptx":
            names = zipfile.ZipFile(io.BytesIO(data)).namelist()
            slides = len([n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)])
            return f"{slides} slide{'' if slides == 1 else 's'}" if slides else "presentation"
    except Exception:  # describe is a courtesy: a damaged entry (zlib.error, RuntimeError...) never fails a send
        pass
    return {"docx": "document", "xlsx": "workbook", "pptx": "presentation", "pdf": "PDF"}[kind]
