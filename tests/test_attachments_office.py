"""Attached Office files: recognised from their contents, converted with AnyDoc.

Every example file is built here in code. The conversions run the real AnyDoc, offline, in a
local child process.
"""
import io
import shlex
import struct
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from deepagents.backends.protocol import FileUploadResponse
from support.backends import ROOT, ConvertingBackend

from deep_agents_demo.config import AttachSettings
from deep_agents_demo.features.attachments import service as service_module
from deep_agents_demo.features.attachments.service import Attachments, local_converter, sniff_kind
from deep_agents_demo.features.sandbox.scope import ChatScope
from deep_agents_demo.persistence.attachments import AttachmentStore

END, FREE, NONE = 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFF
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def ole(streams: dict) -> bytes:
    """A small OLE compound file. A value that is a dict is a storage (a folder) of more entries."""
    entries, blobs = [["Root Entry", 5, NONE, NONE, END, 0]], {}

    def add(items) -> int:
        first = NONE
        # the format's order: shorter names first, then by upper case; chained as right siblings
        for name, value in sorted(items.items(), key=lambda item: (len(item[0]), item[0].upper()), reverse=True):
            index = len(entries)
            entries.append([name, 1 if isinstance(value, dict) else 2, first, NONE, END, 0])
            if isinstance(value, dict):
                entries[index][3] = add(value)
            else:
                blobs[index] = value.ljust(max(4096, -(-len(value) // 512) * 512), b"\0")  # no mini stream
            first = index
        return first

    entries[0][3] = add(streams)
    directory_sectors = -(-len(entries) // 4)
    fat = [0xFFFFFFFD] + list(range(2, directory_sectors + 1)) + [END]
    for index, blob in blobs.items():
        count, start = len(blob) // 512, len(fat)
        fat += list(range(start + 1, start + count)) + [END]
        entries[index][4:6] = start, len(blob)
    assert len(fat) <= 128
    header = (OLE_MAGIC + bytes(16) + struct.pack("<HHHHH", 0x3E, 3, 0xFFFE, 9, 6) + bytes(6)
              + struct.pack("<IIIIIIIII", 0, 1, 1, 0, 4096, END, 0, END, 0)
              + struct.pack("<109I", 0, *[FREE] * 108))
    directory = b""
    for name, kind, right, child, start, size in entries:
        encoded = name.encode("utf-16-le")
        directory += (encoded.ljust(64, b"\0") + struct.pack("<HBBIII", len(encoded) + 2, kind, 1, NONE, right, child)
                      + bytes(36) + struct.pack("<IQ", start, size))
    return (header + struct.pack("<128I", *fat, *[FREE] * (128 - len(fat)))
            + directory.ljust(directory_sectors * 512, b"\0") + b"".join(blobs.values()))


def zipped(parts: dict, compression=zipfile.ZIP_DEFLATED) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression) as archive:
        for name, text in parts.items():
            archive.writestr(name, text)
    return out.getvalue()


def odf(mimetype: str, content: str = "<x/>") -> bytes:
    return zipped({"mimetype": mimetype, "content.xml": content}, zipfile.ZIP_STORED)


ODF = "application/vnd.oasis.opendocument."


class SniffTests(unittest.TestCase):
    def assertKind(self, data, kind, name="file.bin"):
        self.assertEqual(sniff_kind(name, data), kind)

    def test_old_office_files_are_known_by_their_stream(self):
        for stream, kind in (("WordDocument", "doc"), ("Workbook", "xls"), ("Book", "xls"),
                             ("PowerPoint Document", "ppt")):
            with self.subTest(stream=stream):
                self.assertKind(ole({stream: b"x", "\x05SummaryInformation": b"y"}), kind)

    def test_the_name_does_not_matter(self):
        self.assertKind(ole({"WordDocument": b"x"}), "doc", "report.pdf")
        self.assertKind(ole({"Workbook": b"x"}), "xls", "report.txt")

    def test_other_ole_files_stay_binary(self):
        msg = {"__properties_version1.0": b"x", "__substg1.0_1000001F": "Book Workbook".encode("utf-16-le")}
        self.assertKind(ole(msg), "binary", "mail.doc")
        self.assertKind(ole({"!_StringData": b"x", "!_StringPool": b"y"}), "binary", "setup.xls")  # an .msi

    def test_a_document_inside_a_storage_does_not_count(self):
        inner = {"__properties_version1.0": b"x", "__attach": {"WordDocument": b"x"}}
        self.assertKind(ole(inner), "binary")
        self.assertKind(ole({"WordDocument": b"x", "ObjectPool": {"Workbook": b"y"}}), "doc")

    def test_a_broken_ole_file_stays_binary(self):
        good = ole({"WordDocument": b"x"})
        loop = bytearray(good)
        loop[512 + 4:512 + 8] = struct.pack("<I", 1)  # the directory chain points at itself
        for data in (OLE_MAGIC, good[:600], OLE_MAGIC + b"\xff" * 2000, bytes(loop[:512]) + b"\0" * 100):
            with self.subTest(size=len(data)):
                self.assertKind(data, "binary", "a.doc")
        self.assertIn(sniff_kind("a.doc", bytes(loop)), ("doc", "binary"))  # it ends

    def test_a_renamed_program_stays_binary(self):
        for name in ("a.doc", "a.xls", "a.ppt", "a.rtf", "a.odt"):
            with self.subTest(name=name):
                self.assertKind(b"MZ\x90\x00\x03" + "WordDocument".encode("utf-16-le"), "binary", name)

    def test_rtf(self):
        self.assertKind(b"{\\rtf1\\ansi hello}", "rtf", "a.doc")

    def test_open_document_files_are_known_by_their_mimetype_entry(self):
        for mimetype, kind in (("text", "odt"), ("spreadsheet", "ods"), ("presentation", "odp")):
            with self.subTest(kind=kind):
                self.assertKind(odf(ODF + mimetype), kind, "a.zip")
        self.assertKind(odf("application/epub+zip"), "binary", "a.odt")
        self.assertKind(odf(ODF + "graphics"), "binary", "a.odt")

    def test_a_zip_from_a_newer_format_version_is_binary(self):
        data = bytearray(zipped({"word/document.xml": "x"}))
        data[data.find(b"PK\x01\x02") + 6] = 200  # "version needed to extract": 20.0
        self.assertKind(bytes(data), "binary", "a.docx")

    def test_reading_the_mimetype_entry_is_bounded(self):
        self.assertKind(zipped({"mimetype": ODF + "text" + " " * 5_000_000}), "binary")
        self.assertKind(zipped({"mimetype": ODF + "text"}, zipfile.ZIP_BZIP2), "binary")  # can't be bounded

    def test_a_big_mimetype_entry_is_not_even_opened(self):
        data = zipped({"mimetype": ODF + "text" + " " * 5_000_000})
        with patch.object(zipfile.ZipFile, "open", side_effect=AssertionError("opened")) as opened:
            self.assertKind(data, "binary")
        opened.assert_not_called()

    def test_only_a_little_of_the_mimetype_entry_is_asked_for(self):
        asked, read = [], zipfile.ZipExtFile.read

        def reading(file, n=-1):
            asked.append(n)
            return read(file, n)
        with patch.object(zipfile.ZipExtFile, "read", reading):
            self.assertKind(odf(ODF + "text"), "odt")
        self.assertTrue(asked and all(0 < n <= 100 for n in asked), asked)

    def test_a_damaged_or_locked_mimetype_entry_is_binary(self):
        data = bytearray(odf(ODF + "text"))
        for at in (data.find(b"PK\x01\x02") + 8, 6):
            data[at] |= 1  # marked as encrypted
        self.assertKind(bytes(data), "binary")
        broken = bytearray(odf(ODF + "text"))
        broken[broken.find(b"application")] ^= 1  # the checksum no longer matches
        self.assertKind(bytes(broken), "binary")


# --- example documents ---
CITIES = [["Città", "Ricavi", "Variazione"], ["Milano", "1.250,50 €", "+12%"], ["Città di Castello", "2.004,75 €", "+7%"]]
TABLE = """| Città | Ricavi | Variazione |
| --- | --- | --- |
| Milano | 1.250,50 € | +12% |
| Città di Castello | 2.004,75 € | +7% |"""
CONTENT_TYPES = ('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                 '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                 '<Default Extension="xml" ContentType="application/xml"/></Types>')
RELATIONSHIPS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def relationships(*targets) -> str:
    return ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="rId{i}" Type="{RELATIONSHIPS}/{kind}" Target="{target}"/>'
                      for i, (kind, target) in enumerate(targets, 1)) + "</Relationships>")


def docx() -> bytes:
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

    def paragraph(text, style=""):
        style = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        return f"<w:p>{style}<w:r><w:t>{text}</w:t></w:r></w:p>"
    rows = "".join("<w:tr>" + "".join(f"<w:tc>{paragraph(cell)}</w:tc>" for cell in row) + "</w:tr>" for row in CITIES)
    styles = (f'<w:styles {w}><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
              '</w:style></w:styles>')
    return zipped({
        "[Content_Types].xml": CONTENT_TYPES,
        "_rels/.rels": relationships(("officeDocument", "word/document.xml")),
        "word/_rels/document.xml.rels": relationships(("styles", "styles.xml")),
        "word/styles.xml": styles,
        "word/document.xml": f"<w:document {w}><w:body>{paragraph('Vendite per città', 'Heading1')}"
                             f"<w:tbl>{rows}</w:tbl></w:body></w:document>"})


def xlsx() -> bytes:
    x = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rows = "".join(f'<row r="{r}">' + "".join(
        f'<c r="{"ABC"[c]}{r}" t="inlineStr"><is><t>{cell}</t></is></c>' for c, cell in enumerate(row)) + "</row>"
        for r, row in enumerate(CITIES, 1))
    return zipped({
        "[Content_Types].xml": CONTENT_TYPES,
        "_rels/.rels": relationships(("officeDocument", "xl/workbook.xml")),
        "xl/_rels/workbook.xml.rels": relationships(("worksheet", "worksheets/sheet1.xml")),
        "xl/workbook.xml": f'<workbook {x} xmlns:r="{RELATIONSHIPS}"><sheets>'
                           '<sheet name="Ricavi" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/worksheets/sheet1.xml": f"<worksheet {x}><sheetData>{rows}</sheetData></worksheet>"})


def xls() -> bytes:
    """One Excel 97 sheet: the few records a reader needs."""
    def record(kind, payload=b""):
        return struct.pack("<HH", kind, len(payload)) + payload

    def bof(what):
        return record(0x0809, struct.pack("<HHHHII", 0x600, what, 0, 1997, 0, 6))
    cells = b"".join(record(0x0204, struct.pack("<HHHHB", r, c, 0, len(cell), 1) + cell.encode("utf-16-le"))
                     for r, row in enumerate(CITIES) for c, cell in enumerate(row))
    sheet = bof(0x10) + record(0x0200, struct.pack("<IIHHH", 0, 3, 0, 3, 0)) + cells + record(0x000A)
    name = struct.pack("<BB", 6, 0) + b"Ricavi"
    start = len(bof(5)) + 4 + 6 + len(name) + 4
    book = bof(5) + record(0x0085, struct.pack("<IH", start, 0) + name) + record(0x000A) + sheet
    return ole({"Workbook": book})


def pptx() -> bytes:
    p = ('xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
         'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" ' f'xmlns:r="{RELATIONSHIPS}"')
    return zipped({
        "[Content_Types].xml": CONTENT_TYPES,
        "_rels/.rels": relationships(("officeDocument", "ppt/presentation.xml")),
        "ppt/_rels/presentation.xml.rels": relationships(("slide", "slides/slide1.xml")),
        "ppt/presentation.xml": f'<p:presentation {p}><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
                                '</p:presentation>',
        "ppt/slides/slide1.xml": f"<p:sld {p}><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Città di Castello: "
                                 "1.250,50 € (+12%)</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"})


def odt() -> bytes:
    content = ('<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
               'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text>'
               '<text:h text:outline-level="1">Vendite per città</text:h><text:p>1.250,50 € (+12%)</text:p>'
               "</office:text></office:body></office:document-content>")
    return odf(ODF + "text", content)


RTF = rb"{\rtf1\ansi Citt\u224? di Castello: 1.250,50 \u8364? (+12%)}"


class DiskBackend(ConvertingBackend):
    """Local mode: uploads land in the chat's real folder, where the converter reads them."""

    def __init__(self, folder: Path):
        super().__init__(root="/chat-files")
        self.folder = folder

    def upload_files(self, files):
        for path, data in files:
            target = self.folder / path.removeprefix("/chat-files/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return [FileUploadResponse(path=path, error=None) for path, _ in files]


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.folder = self.dir / "chat"

    def tearDown(self):
        self.tmp.cleanup()

    def attach(self, name, data, mode="local", backend=None, **extra):
        backend = backend or (DiskBackend(self.folder) if mode == "local" else ConvertingBackend())
        base = "/chat-files" if mode == "local" else ROOT
        service = Attachments(lambda chat: backend, AttachmentStore(self.dir / "store"), AttachSettings(),
                              "alice", ChatScope("alice", "parks"), mode, base=lambda chat: base,
                              local_folder=lambda chat: self.folder, **extra)
        (self.dir / name).write_bytes(data)
        return service.attach(self.dir / name)

    def text(self, record) -> str:
        return (self.folder / record["markdown"]["path"]).read_text("utf-8")


class LocalConversionTests(ServiceTests):
    def test_a_word_file_keeps_its_heading_table_and_accents(self):
        record = self.attach("r.docx", docx())
        self.assertEqual(record["markdown"]["status"], "ok", record["markdown"])
        self.assertIn("# Vendite per città", self.text(record))
        self.assertIn(TABLE, self.text(record).replace("**", ""))
        self.assertEqual((self.folder / record["markdown"]["path"]).name, "r.docx.md")

    def test_excel_files_new_and_old_give_the_same_table(self):
        for name, data in (("s.xlsx", xlsx()), ("s.xls", xls())):
            with self.subTest(name=name):
                record = self.attach(name, data)
                self.assertEqual((record["kind"], record["markdown"]["status"]), (name[2:], "ok"), record)
                self.assertIn(TABLE, self.text(record))

    def test_slides_rtf_and_open_document_text(self):
        for name, data in (("a.pptx", pptx()), ("a.rtf", RTF), ("a.odt", odt())):
            with self.subTest(name=name):
                record = self.attach(name, data)
                self.assertEqual(record["markdown"]["status"], "ok", record["markdown"])
                for words in ("1.250,50 €", "+12%", "itt"):
                    self.assertIn(words, self.text(record))

    def test_a_wrong_file_name_does_not_matter(self):
        record = self.attach("really-a-workbook.docx", xlsx())
        self.assertEqual(record["kind"], "xlsx")
        self.assertIn(TABLE, self.text(record))

    def test_office_files_need_no_extra(self):
        with patch.object(service_module.importlib.util, "find_spec", return_value=None) as find:
            record = self.attach("s.xlsx", xlsx())
        find.assert_not_called()
        self.assertEqual(record["markdown"]["status"], "ok")

    def test_html_still_needs_the_extra(self):
        with patch.object(service_module.importlib.util, "find_spec", return_value=None):
            record = self.attach("a.html", b"<p>x</p>")
        self.assertEqual(record["markdown"]["warnings"], [service_module.NEEDS_EXTRA])

    def test_anydoc_runs_isolated_with_a_small_environment_and_no_firecrawl(self):
        environment = {"PATH": "/bin", "FIRECRAWL_API_KEY": "secret", "FIRECRAWL_API_URL": "http://x",
                       "OPENAI_API_KEY": "sk"}
        done = subprocess.CompletedProcess([], 0, stdout=b"", stderr=b"")
        for kind, name in (("xls", "xlsx"), ("doc", "doc")):
            with patch.dict("os.environ", environment, clear=True), \
                    patch.object(service_module.subprocess, "run", return_value=done) as run:
                local_converter(Path("a"), Path("a.md"), 7, Path("."), kind)
            args, kwargs = run.call_args
            self.assertEqual(args[0], [sys.executable, "-I", "-c", service_module.ANYDOC_CODE, "a", name, "a.md"])
            self.assertEqual(kwargs["env"], {"PATH": "/bin"})
            self.assertEqual(kwargs["timeout"], 7)


class SandboxConversionTests(ServiceTests):
    def test_the_exact_command(self):
        for name, data, kind in (("My Plan.docx", docx(), "docx"), ("s.xls", xls(), "xlsx")):
            with self.subTest(name=name):
                backend = ConvertingBackend()
                record = self.attach(name, data, mode="sandbox", backend=backend)
                source = "uploads/" + name.replace(" ", "_")
                expected = (f'uv run --isolated --no-project --no-config --with "firecrawl-anydoc==0.2.5" python -I -c '
                            f"{shlex.quote(service_module.ANYDOC_CODE)} {source} {kind} {source}.md")
                self.assertIn((expected, 300), backend.commands)
                self.assertNotIn("\n", expected)
                self.assertEqual(record["markdown"]["status"], "ok")

    def test_shared_mode_runs_the_same_command_with_its_own_paths(self):
        backend = ConvertingBackend(root="/sandbox")
        service = Attachments(lambda chat: backend, AttachmentStore(self.dir / "store"), AttachSettings(), "alice",
                              ChatScope("alice", "parks"), "shared", base=lambda chat: "/sandbox", user_part="alice")
        (self.dir / "s.xlsx").write_bytes(xlsx())
        self.assertEqual(service.attach(self.dir / "s.xlsx")["markdown"]["status"], "ok")
        [command] = [c for c, _ in backend.commands if c.startswith("uv run")]
        self.assertTrue(command.endswith(" uploads/alice/parks/s.xlsx xlsx uploads/alice/parks/s.xlsx.md"), command)

    def test_paths_are_quoted_in_the_command(self):
        """Stored names are already safe; the shared folder's user part is the caller's."""
        for name, data, tail in (("s.xlsx", xlsx(), 1), ("a.pdf", b"%PDF- x", 1)):
            with self.subTest(name=name):
                backend = ConvertingBackend(root="/sandbox")
                service = Attachments(lambda chat: backend, AttachmentStore(self.dir / "store"), AttachSettings(),
                                      "alice", ChatScope("alice", "parks"), "shared", base=lambda chat: "/sandbox",
                                      user_part="a b;c")
                (self.dir / name).write_bytes(data)
                record = service.attach(self.dir / name)
                [command] = [c for c, _ in backend.commands if c.startswith("uv run")]
                words = shlex.split(command)
                source = record["path"]
                self.assertIn(" ", source)
                self.assertIn(source, words)
                self.assertEqual(words[-1], source + ".md")

    def test_the_reason_is_found_behind_the_lines_uv_prints(self):
        backend = ConvertingBackend()
        backend.exit_code, backend.output = 1, "Installed 1 package in 3ms\nanydoc: it is password-protected\n"
        record = self.attach("a.docx", docx(), mode="sandbox", backend=backend)
        self.assertTrue(record["note"].endswith("; no readable text: it is password-protected]"), record["note"])

    def test_the_pinned_version_is_the_one_in_pyproject_as_a_normal_dependency(self):
        pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text("utf-8"))
        self.assertIn(f"firecrawl-anydoc=={service_module.ANYDOC_VERSION}", pyproject["project"]["dependencies"])


class IsolationTests(ServiceTests):
    def test_files_in_the_chat_folder_are_not_run_as_modules(self):
        """The sandbox runs the script from the chat's folder, where the user or the agent can write."""
        backend = ConvertingBackend()
        self.attach("s.xlsx", xlsx(), mode="sandbox", backend=backend)
        [command] = [c for c, _ in backend.commands if c.startswith("uv run")]
        words = shlex.split(command)
        words = words[words.index("python") + 1:]
        words[-3], words[-1] = "s.xlsx", "s.xlsx.md"
        (self.dir / "s.xlsx").write_bytes(xlsx())
        for name in ("anydoc.py", "json.py"):
            (self.dir / name).write_text(f"open('mark-{name}', 'w').close()\n")
        result = subprocess.run([sys.executable, *words], cwd=self.dir, capture_output=True, timeout=60)
        self.assertEqual(list(self.dir.glob("mark-*")), [])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(TABLE, (self.dir / "s.xlsx.md").read_text("utf-8"))


class SandboxFailureTests(ServiceTests):
    def reason(self, output: str) -> str:
        backend = ConvertingBackend()
        backend.exit_code, backend.output = 2, output
        return self.attach("a.docx", docx(), mode="sandbox", backend=backend)["markdown"]["warnings"][0]

    def test_without_our_line_the_last_line_that_is_not_uvs_is_shown(self):
        output = "Downloading firecrawl-anydoc (5MiB)\n Downloaded firecrawl-anydoc\nInstalled 1 package in 3ms\n"
        self.assertEqual(self.reason(output + "Killed\n\n"), "Killed")
        self.assertEqual(self.reason("error: Failed to fetch\nCaused by: no network\n"), "Caused by: no network")

    def test_only_uvs_lines_leave_the_exit_code(self):
        output = "Installed 1 package in 3ms\n + firecrawl-anydoc==0.2.5\n"
        self.assertEqual(self.reason(output), "conversion failed (exit code 2)")
        self.assertEqual(self.reason(""), "conversion failed (exit code 2)")


class LockedFileTests(ServiceTests):
    def locked(self) -> bytes:
        """A password-protected .docx, .xlsx or .pptx: the whole file, encrypted, inside an OLE file."""
        return ole({"EncryptionInfo": b"x", "EncryptedPackage": b"y"})

    def test_it_says_so_and_starts_no_converter(self):
        for mode, name in (("local", "a.docx"), ("sandbox", "b.xlsx"), ("local", "c.pptx")):
            with self.subTest(mode=mode, name=name):
                backend = None if mode == "local" else ConvertingBackend()
                with patch.object(service_module.subprocess, "run") as run:
                    record = self.attach(name, self.locked(), mode=mode, backend=backend)
                run.assert_not_called()
                self.assertEqual(record["kind"], "binary")
                self.assertEqual((record["markdown"]["status"], record["markdown"]["warnings"]),
                                 ("failed", ["it is password-protected"]))
                self.assertTrue(record["note"].endswith("; no readable text: it is password-protected]"), record["note"])
                if backend:
                    self.assertEqual([c for c, _ in backend.commands if c.startswith("uv ")], [])

    def test_only_a_top_level_encrypted_package_counts(self):
        record = self.attach("a.msg", ole({"__attach": {"EncryptedPackage": b"y"}}))
        self.assertIsNone(record["markdown"])


class ScriptTests(ServiceTests):
    """The piece of Python that both modes run, here with a stand-in for AnyDoc."""

    def run_script(self, convert):
        source, target = self.dir / "a.docx", self.dir / "a.docx.md"
        source.write_bytes(b"data")
        fake = types.ModuleType("anydoc")
        fake.to_markdown_bytes = convert
        with patch.dict(sys.modules, {"anydoc": fake}), \
                patch.object(sys, "argv", ["-c", str(source), "docx", str(target)]):
            try:
                exec(service_module.ANYDOC_CODE, {})
            except SystemExit as stop:
                return stop.code, target
        return 0, target

    def test_no_network_option_is_ever_passed(self):
        calls = []
        code, target = self.run_script(lambda *args, **options: calls.append((args, options)) or "Città\n")
        self.assertEqual((code, calls), (0, [((b"data", "docx"), {})]))  # no ocr, no key, no address
        self.assertEqual(target.read_bytes(), "Città\n".encode())
        for word in ("ocr", "hosted", "FIRECRAWL", "api_"):
            self.assertNotIn(word, service_module.ANYDOC_CODE)

    def test_each_error_becomes_one_short_line(self):
        cases = [("EncryptedError", "it is password-protected"),
                 ("MalformedError", "the file is damaged or not a valid document"),
                 ("MissingPartError", "the file is damaged or not a valid document"),
                 ("UnsupportedError", "this format or version is not supported"),
                 ("ResourceLimitError", "it is too large or complex to convert"),
                 ("PanicException", "the file could not be converted")]
        for name, reason in cases:
            with self.subTest(name=name):
                error = type(name, (BaseException,), {})

                def convert(*args):
                    raise error(f"{self.dir}\nmore")
                code, target = self.run_script(convert)
                self.assertEqual(code, f"anydoc: {reason}")
                self.assertFalse(target.exists())


class ErrorTests(ServiceTests):
    def test_a_damaged_file_says_so_without_a_path_or_a_traceback(self):
        record = self.attach("a.doc", ole({"WordDocument": b"junk"}))
        self.assertEqual(record["markdown"]["status"], "failed")
        [reason] = record["markdown"]["warnings"]
        self.assertEqual(reason, "the file is damaged or not a valid document")
        self.assertNotIn(str(self.dir), record["note"])

    def test_a_password_protected_old_word_file_says_so(self):
        fib = struct.pack("<HHHHHH", 0xA5EC, 0x00C1, 0, 0x0409, 0, 0x0100)  # the "encrypted" flag
        record = self.attach("a.doc", ole({"WordDocument": fib.ljust(1024, b"\0"), "1Table": b"x"}))
        self.assertEqual(record["markdown"]["warnings"], ["it is password-protected"])

    def test_a_crash_of_the_local_process_shows_none_of_its_output(self):
        crash = lambda *args: (3, f"Traceback (most recent call last):\n File \"{self.dir}\"")
        record = self.attach("s.xlsx", xlsx(), convert=crash)
        self.assertEqual(record["markdown"]["warnings"], ["conversion failed (exit code 3)"])

    def test_a_process_that_cannot_start_gives_no_path(self):
        def convert(*args):
            raise FileNotFoundError(2, "No such file or directory", str(self.dir / "python"))
        record = self.attach("s.xlsx", xlsx(), convert=convert)
        self.assertEqual(record["markdown"]["warnings"], ["No such file or directory"])

    def test_a_timeout_is_said(self):
        def convert(*args):
            raise subprocess.TimeoutExpired("anydoc", 300)
        record = self.attach("s.xlsx", xlsx(), convert=convert)
        self.assertEqual(record["markdown"]["warnings"], ["timed out after 300 s"])


if __name__ == "__main__":
    unittest.main()
