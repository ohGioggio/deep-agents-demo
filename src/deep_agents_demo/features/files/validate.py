"""Checks a delivered file must pass before it is kept.

Each check returns the problem in words the agent can act on ("... is not valid
JSON: ..."), or None. Images are checked by content, never by name; text must be
UTF-8 and free of credentials (the same scanner as memory and skills).
"""
import csv
import html
import io
import json
import re
import unicodedata
import xml.etree.ElementTree as ElementTree
import zipfile
from html.parser import HTMLParser
from pathlib import PurePosixPath
from xml.parsers import expat

from deep_agents_demo.core.media import sniff
from deep_agents_demo.core.results import format_size
from deep_agents_demo.core.secrets import find_secrets, split_findings
from deep_agents_demo.features.files.pdf_check import BINARY_LIMIT, clean_pdf
from deep_agents_demo.models.media import BINARY_KINDS, IMAGE_KINDS, IMAGE_TYPES

ALLOWED = (".md", ".txt", ".csv", ".html", ".tex", ".svg", ".json", ".png", ".jpg", ".jpeg",
           ".docx", ".xlsx", ".pptx", ".pdf")
TEXT_LIMIT = 5 * 1024 * 1024
IMAGE_LIMIT = 20 * 1024 * 1024
MAX_PARTS = 10_000  # entries in an Office ZIP
MAX_DIRECTORY = 4 * 1024 * 1024  # bytes of an Office ZIP's central directory
MAX_SHEETS_SHOWN = 20
OUTSIDE_LINK = "links to an outside file"  # in the refusal; send_file removes what it can
MAX_SHEET_NAME = 64
DESCRIBE_READ = 1024 * 1024  # the most of any ZIP entry that is ever inflated
PART_READ = 8 * 1024 * 1024  # the most of one checked Office part (content types, relationships)
MAX_CHECKED = 32 * 1024 * 1024  # all an Office file's checked parts together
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


def _too_large(name: str, data: bytes) -> str | None:
    return f"{name} is larger than {BINARY_LIMIT // (1024 * 1024)} MB" if len(data) > BINARY_LIMIT else None


def check_pdf(name: str, data: bytes) -> tuple[bytes | None, str | None]:
    """(the copy to keep instead of ``data``, None), or (None, what is wrong with it). Only
    the copy was checked, so only the copy may be delivered."""
    if problem := _too_large(name, data):
        return None, problem
    if not data.startswith(b"%PDF-"):
        return None, f"{name} is not a PDF (checked by its content)"
    return clean_pdf(name, data)


def _check_binary(name: str, kind: str, data: bytes) -> str | None:
    if kind == "pdf":
        return check_pdf(name, data)[1]
    if problem := _too_large(name, data):
        return problem
    directory = _directory_size(data)
    if directory is not None and directory > MAX_DIRECTORY:
        return f"{name} has too many parts (its directory is {format_size(directory)}; at most {format_size(MAX_DIRECTORY)})"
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
            return f"{name} is too large to check (its part {entry} is over {format_size(PART_READ)})"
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
            declared: dict[str, list[str]] = {}
            for key, value in attributes.items():
                declared.setdefault(key.rsplit(" ", 1)[-1], []).append(value)
            external = any(mode != "Internal" for mode in declared.get("TargetMode", []))
            kinds = {kind.rstrip("/").rsplit("/", 1)[-1] for kind in declared.get("Type", [])}
            if tag == "Relationship" and external and kinds != {"hyperlink"}:
                # Word fetches a remote template (or a linked image, a frame...) as soon as
                # the file opens, which can leak the Windows login hash. Hyperlinks are
                # external too, but they are only followed when clicked.
                return (f"{name} {OUTSIDE_LINK} that opens with it (in {entry}); "
                        "remove the attached template or linked file")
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
    return f"{kind}, {format_size(len(data))}"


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
