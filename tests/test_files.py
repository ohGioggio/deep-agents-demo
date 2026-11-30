"""Files the agent delivers: validation, the send_file tool, events and chat commands."""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import FileDownloadResponse
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
from test_agents import SEEN, Model, call, delegate

from deep_agents_demo.core.assembly import build_agent, worker_factory
from deep_agents_demo.features.files.feature import files_feature
from deep_agents_demo.features.files.validate import clean_name, describe, validate
from deep_agents_demo.persistence.chats import thread_id
from deep_agents_demo.persistence.outputs import OutputStore

def thread_chat(user):
    """A chat_of reading the chat from the run's thread id (the second item of the JSON pair)."""
    def chat_of():
        try:
            return json.loads(get_config()["configurable"]["thread_id"])[1]
        except (RuntimeError, KeyError, TypeError, ValueError, IndexError):
            return None
    return chat_of


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPG = b"\xff\xd8\xff" + b"\x00" * 16


class ValidationTests(unittest.TestCase):
    def assertRefused(self, name, data, *words):
        error = validate(name, data)
        self.assertIsNotNone(error, f"{name} should be refused")
        for word in words:
            self.assertIn(word, error)

    def test_valid_files(self):
        for name, data in [("a.md", b"# Title\n"), ("a.txt", b"note"), ("a.tex", b"\\section{x}"),
                           ("a.json", b'{"a": 1}'), ("a.csv", b"a,b\n1,2\n"), ("a.html", b"<p>hi</p>"),
                           ("a.svg", b'<svg xmlns="http://www.w3.org/2000/svg"></svg>'),
                           ("a.png", PNG), ("a.jpg", JPG), ("a.jpeg", JPG)]:
            with self.subTest(name=name):
                self.assertIsNone(validate(name, data))

    def test_refusals(self):
        self.assertRefused("report.exe", b"x", ".md", ".csv")
        self.assertRefused("a.md", b"", "empty")
        self.assertRefused("a.md", b"\xff\xfe\xfa", "UTF-8")
        self.assertRefused("a.md", b"x" * (5 * 1024 * 1024 + 1), "5 MB")
        self.assertRefused("a.png", PNG + b"x" * (20 * 1024 * 1024), "20 MB")
        self.assertRefused("a.csv", b"a,b\n1\n", "column")
        self.assertRefused("a.json", b"{", "JSON")
        self.assertRefused("a.svg", b"<html/>", "<svg>")
        self.assertRefused("a.svg", b"<svg", "SVG")
        self.assertRefused("a.html", b"just text", "HTML")
        self.assertRefused("a.png", JPG, "PNG")
        self.assertRefused("a.jpg", b"not an image", "JPEG")
        self.assertRefused("keys.md", b"key: AKIAABCDEFGHIJKLMNOP", "credential")

    def test_names_are_sanitised(self):
        self.assertEqual(clean_name("/sandbox/Report Final.MD"), "Report-Final.md")
        self.assertEqual(clean_name("..\\..\\x.md"), "x.md")
        self.assertEqual(clean_name("C:/a/b.Csv"), "b.csv")
        for bad in (".md", "noext", "..", "dir/"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                clean_name(bad)

    def test_letters_of_any_language_are_kept(self):
        self.assertEqual(clean_name("/w/relazione città.md"), "relazione-città.md")
        self.assertEqual(clean_name("/w/Übersicht_Größen.csv"), "Übersicht_Größen.csv")
        self.assertEqual(clean_name("/w/計画.md"), "計画.md")
        self.assertEqual(clean_name("/w/città.md"), "città.md")  # decomposed è → one letter
        self.assertEqual(clean_name("/w/a:b*c?.md"), "a_b_c_.md")  # still no unsafe characters

    def test_leading_dots_are_refused(self):
        for bad in (".index.json", ".versions.md", "..hidden.md"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                clean_name(bad)

    def test_describe(self):
        self.assertEqual(describe("t.csv", b"a,b\n1,2\n3,4\n"), "csv, 3 rows x 2 columns")
        self.assertEqual(describe("a.md", b"x" * 1300), "md, 1.3 KB")


def zipped(*names):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in names:
            body = entry[1] if isinstance(entry, tuple) else ""
            archive.writestr(entry[0] if isinstance(entry, tuple) else entry, body)
    return buffer.getvalue()


DOCX = zipped("[Content_Types].xml", "word/document.xml")
XLSX = zipped("[Content_Types].xml", ("xl/workbook.xml", '<workbook><sheets><sheet name="A" sheetId="1"/>'
                                                          '<sheet name="B &amp; C" sheetId="2"/></sheets></workbook>'))
PPTX = zipped("[Content_Types].xml", "ppt/presentation.xml", "ppt/slides/slide1.xml", "ppt/slides/slide2.xml",
              "ppt/slides/slide3.xml", "ppt/slides/_rels/slide1.xml.rels")
PDF = (b"%PDF-1.4\n1 0 obj<</Type /Catalog>>endobj\n2 0 obj<</Type /Pages /Count 1>>endobj\n"
       b"3 0 obj<</Type /Page>>endobj\n%%EOF")


class BinaryFileTests(unittest.TestCase):
    assertRefused = ValidationTests.assertRefused

    def test_valid_office_and_pdf_files_pass(self):
        for name, data in [("a.docx", DOCX), ("a.xlsx", XLSX), ("a.pptx", PPTX), ("a.pdf", PDF)]:
            with self.subTest(name=name):
                self.assertIsNone(validate(name, data))

    def test_describe_office_and_pdf(self):
        self.assertEqual(describe("a.xlsx", XLSX), "2 sheets: A, B & C")
        self.assertEqual(describe("a.pptx", PPTX), "3 slides")
        self.assertEqual(describe("a.pdf", PDF), "1 page")
        self.assertEqual(describe("a.pdf", b"%PDF-1.4"), "PDF")

    def test_office_and_pdf_refusals(self):
        self.assertRefused("a.docx", zipped("readme.txt"), "not a Word document")
        self.assertRefused("a.xlsx", DOCX, "not an Excel workbook")
        self.assertRefused("a.pptx", DOCX, "not a PowerPoint")
        self.assertRefused("a.docx", DOCX[:40], "can't be read")
        self.assertRefused("a.pdf", b"hello", "not a PDF")
        self.assertRefused("a.docx", zipped("[Content_Types].xml", "word/document.xml", "word/vbaProject.bin"),
                           "macro-enabled")

    def test_macros_are_refused_in_any_spelling(self):
        types = "[Content_Types].xml"
        self.assertRefused("a.docx", zipped(types, "word/document.xml", "word/VBAPROJECT.BIN"), "macro-enabled")
        self.assertRefused("a.xlsx", zipped(types, "xl/workbook.xml", "xl/macrosheets/sheet1.xml"), "macro-enabled")
        self.assertRefused("a.xlsx", zipped((types, '<Override ContentType="application/vnd.ms-excel.sheet.macroEnabled.main+xml"/>'),
                                            "xl/workbook.xml"), "macro-enabled")
        self.assertRefused("a.pptx", zipped((types, '<Default Extension="bin" ContentType="x/vbaProject"/>'),
                                            "ppt/presentation.xml"), "macro-enabled")

    def test_too_many_parts_are_refused(self):
        many = zipped("[Content_Types].xml", "word/document.xml", *[f"p{i}" for i in range(10_000)])
        self.assertRefused("a.docx", many, "too many parts")

    def test_only_stored_and_deflated_entries_are_accepted(self):
        for method in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("[Content_Types].xml", "")
                archive.writestr("word/document.xml", "x", compress_type=method)
            with self.subTest(method=method):
                self.assertRefused("a.docx", buffer.getvalue(), "unsupported compression")

    def test_unreadable_content_types_are_refused(self):
        good = zipped(("[Content_Types].xml", "<Types/>" * 2000), "word/document.xml")
        marker = good.index(b"[Content_Types].xml") + len(b"[Content_Types].xml")
        bad = good[:marker + 4] + bytes(b ^ 0xFF for b in good[marker + 4:marker + 24]) + good[marker + 24:]
        self.assertRefused("a.docx", bad, "can't be read")

    def test_a_central_directory_claiming_too_many_bytes_is_refused_before_parsing(self):
        data = bytearray(DOCX)
        eocd = data.rindex(b"PK\x05\x06")
        data[eocd + 12:eocd + 16] = (5 * 1024 * 1024).to_bytes(4, "little")
        self.assertRefused("a.docx", bytes(data), "too many parts")

    def test_a_zip_comment_holding_pk_does_not_fool_the_directory_check(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", "")
            archive.writestr("word/document.xml", "")
            archive.comment = b"PK" + bytes(10) + (5 * 1024 * 1024).to_bytes(4, "little") + bytes(2)
        self.assertIsNone(validate("a.docx", buffer.getvalue()))

    def test_a_link_to_an_outside_file_is_refused(self):
        template = ('<Relationships><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
                    '2006/relationships/attachedTemplate" Target="file://attacker/share/t.dotm" '
                    'TargetMode="External"/></Relationships>')
        docx = zipped("[Content_Types].xml", "word/document.xml", ("word/_rels/settings.xml.rels", template))
        self.assertRefused("a.docx", docx, "links to an outside file")
        image = template.replace("attachedTemplate", "image").replace('"External"', '"external"')
        self.assertRefused("a.pptx", zipped("[Content_Types].xml", "ppt/presentation.xml",
                                            ("ppt/slides/_rels/slide1.xml.rels", image)), "links to an outside file")

    def test_an_external_hyperlink_is_fine(self):
        link = ('<Relationships><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
                '2006/relationships/hyperlink" Target="https://example.com" TargetMode="External"/></Relationships>')
        self.assertIsNone(validate("a.docx", zipped("[Content_Types].xml", "word/document.xml",
                                                    ("word/_rels/document.xml.rels", link))))

    def test_parts_too_large_to_check_are_refused(self):
        from unittest.mock import patch
        from deep_agents_demo.features.files import validate as module
        filler = "<!--" + " " * 2000 + "-->"
        with patch.object(module, "PART_READ", 1000):
            self.assertRefused("a.docx", zipped(("[Content_Types].xml", filler + '<Override ContentType="x.macroEnabled"/>'),
                                                "word/document.xml"), "too large to check")
            self.assertRefused("a.docx", zipped("[Content_Types].xml", "word/document.xml",
                                                ("word/_rels/document.xml.rels", filler + "<r/>")), "too large to check")

    def test_pdf_scripts_and_launch_actions_are_refused(self):
        def pdf(body):
            return b"%PDF-1.4\n1 0 obj<</Type /Catalog " + body + b">>endobj\n%%EOF"
        for body in (b"/OpenAction <</S /JavaScript /JS (app.alert(1))>>",
                     b"/OpenAction <</S /Launch /F (cmd.exe)>>",
                     b"/OpenAction <</S /J#61vaScript /J#53 (x)>>"):
            with self.subTest(body=body):
                self.assertRefused("a.pdf", pdf(body), "scripts, launch or remote actions")
        import zlib
        hidden = zlib.compress(b"5 0 <</S /JavaScript /JS (app.alert(1))>>")
        objstm = (b"4 0 obj<</Type /ObjStm /N 1 /First 4 /Filter /FlateDecode /Length " + str(len(hidden)).encode()
                  + b">>stream\n" + hidden + b"\nendstream endobj\n")
        self.assertRefused("a.pdf", PDF.replace(b"%%EOF", objstm + b"%%EOF"), "scripts, launch or remote actions")

    def test_pdf_stream_bytes_are_not_read_as_actions(self):
        """Binary stream data (fonts, images) can hold "/JS" by chance; only dictionaries count."""
        stream = b"5 0 obj<</Length 9>>stream\n" + bytes([0]) + b"/JS " + bytes([1, 2]) + b"\nendstream endobj\n"
        self.assertIsNone(validate("a.pdf", PDF.replace(b"%%EOF", stream + b"%%EOF")))

    def test_outside_links_are_found_however_the_xml_is_written(self):
        kind = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/attachedTemplate"
        variants = {
            "a > inside a value": f'<Relationships><Relationship Id="r1" Target="file://h/s/a>b.dotm" Type="{kind}" TargetMode="External"/></Relationships>',
            "a character reference": f'<Relationships><Relationship Id="r1" Type="{kind}" Target="file://h/s/t.dotm" TargetMode="&#69;xternal"/></Relationships>',
            "hyperlink text inside the target": f'<Relationships><Relationship Id="r1" Type="{kind}" Target="file://h/s/x Type=\'y/hyperlink\'" TargetMode="External"/></Relationships>',
            "a prefix with a dash": f'<a-b:Relationships xmlns:a-b="urn:x"><a-b:Relationship Id="r1" Type="{kind}" Target="file://h/s/t.dotm" TargetMode="External"/></a-b:Relationships>',
            "any mode but Internal": f'<Relationships><Relationship Id="r1" Type="{kind}" Target="file://h/s/t.dotm" TargetMode="external"/></Relationships>',
        }
        for label, rels in variants.items():
            with self.subTest(label):
                self.assertRefused("a.docx", zipped("[Content_Types].xml", "word/document.xml",
                                                    ("word/_rels/settings.xml.rels", rels)), "links to an outside file")
        utf16 = variants["any mode but Internal"].replace("external", "External")
        utf16 = '<?xml version="1.0" encoding="UTF-16"?>' + utf16
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("[Content_Types].xml", "")
            z.writestr("word/document.xml", "")
            z.writestr("word/_rels/settings.xml.rels", utf16.encode("utf-16"))
        self.assertRefused("a.docx", archive.getvalue(), "links to an outside file")

    def test_xml_with_a_doctype_or_broken_xml_is_refused(self):
        bomb = '<!DOCTYPE r [<!ENTITY a "aaaa">]><Relationships/>'
        self.assertRefused("a.docx", zipped("[Content_Types].xml", "word/document.xml",
                                            ("word/_rels/document.xml.rels", bomb)), "can't be read")
        self.assertRefused("a.docx", zipped("[Content_Types].xml", "word/document.xml",
                                            ("word/_rels/document.xml.rels", "<Relationship " * 40000)), "can't be read")

    def test_hostile_parts_are_checked_quickly(self):
        import time
        many = zipped("[Content_Types].xml", "word/document.xml", *[f"p{i}.rels" for i in range(3000)])
        started = time.monotonic()
        self.assertIsNone(validate("a.docx", many))
        self.assertLess(time.monotonic() - started, 3)

    def test_duplicate_part_names_are_refused(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # zipfile warns about the duplicate
            data = zipped("[Content_Types].xml", "word/document.xml", ("word/_rels/a.rels", "<x/>"),
                          ("Word/_rels/A.rels", "<x/>"))
        self.assertRefused("a.docx", data, "twice")

    def test_a_large_hyperlink_part_is_fine(self):
        link = ('<Relationship Id="r{}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
                'hyperlink" Target="https://example.com/{}" TargetMode="External"/>')
        rels = "<Relationships>" + "".join(link.format(i, i) for i in range(20000)) + "</Relationships>"
        self.assertGreater(len(rels), 2 * 1024 * 1024)
        self.assertIsNone(validate("a.xlsx", zipped("[Content_Types].xml", "xl/workbook.xml",
                                                    ("xl/worksheets/_rels/sheet1.xml.rels", rels))))

    def test_pdf_actions_hidden_from_a_text_search_are_found(self):
        def pdf(body):
            return b"%PDF-1.4\n1 0 obj<</Type /Catalog " + body + b">>endobj\n%%EOF"
        hidden = {
            "behind a comment": b"%stream\n/OpenAction <</S /JavaScript /JS (x)>> %endstream\n",
            "between strings": b"/T(stream\n) /OpenAction<</S/JavaScript/JS(x)>> /U(endstream)",
            "remote go-to": b"/OpenAction <</S /GoToR /F (//host/share/a.pdf)>>",
        }
        for label, body in hidden.items():
            with self.subTest(label):
                self.assertRefused("a.pdf", pdf(body), "scripts, launch or remote actions")
        self.assertRefused("a.pdf", b"%PDF-1.4\n1 0 obj<</Length 5>>stream\nabc /JS (x)", "can't be read")

    def test_pdf_object_streams_are_found_and_must_be_plain_flate(self):
        import zlib
        action = b"5 0 <</S /JavaScript /JS (x)>>"

        def objstm(dictionary, body):
            return PDF.replace(b"%%EOF", b"4 0 obj<<" + dictionary + b">>stream\n" + body + b"\nendstream endobj\n%%EOF")
        self.assertRefused("a.pdf", objstm(b"/X(obj) /Type /ObjStm /Filter /FlateDecode", zlib.compress(action)),
                           "scripts, launch or remote actions")
        self.assertRefused("a.pdf", objstm(b"/Type /ObjStm", action), "scripts, launch or remote actions")
        for dictionary in (b"/Type /ObjStm /Filter [/ASCIIHexDecode /FlateDecode]",
                           b"/Type /ObjStm /Filter /FlateDecode /DecodeParms <</Predictor 12>>",
                           b"/Type /ObjStm /Filter 7 0 R"):
            with self.subTest(dictionary=dictionary):
                self.assertRefused("a.pdf", objstm(dictionary, zlib.compress(b"1 0 <<>>")), "object stream")
        self.assertRefused("a.pdf", objstm(b"/Type /ObjStm /Filter /FlateDecode", b"not zlib"), "object stream")
        self.assertIsNone(validate("a.pdf", objstm(b"/Type /ObjStm /Filter /FlateDecode", zlib.compress(b"1 0 <<>>"))))

    def test_pdf_actions_hidden_where_only_the_xref_finds_them_are_refused(self):
        """Readers reach objects through the xref offsets, so an action object can sit inside
        another stream's data, after a stray "stream" keyword, or in an untyped object stream."""
        import zlib
        action = b"2 0 obj<</S/JavaScript/JS(app.alert(1))>>endobj\n"
        inside = b"4 0 obj<</Length 60>>stream\n" + action + b"endstream endobj\n"
        stray = b"stream\n" + action + b"endstream\n"
        packed = zlib.compress(b"2 0 <</S /Launch /F (cmd.exe)>>")
        untyped = b"4 0 obj<</N 1/First 4/Filter/FlateDecode>>stream\n" + packed + b"\nendstream endobj\n"
        twice = zlib.compress(zlib.compress(b"2 0 <</S %c\n/J#61vaScript /JS(x)>>"))
        double = b"4 0 obj<</N 1/First 4/Filter[/FlateDecode/FlateDecode]>>stream\n" + twice + b"\nendstream endobj\n"
        for label, body in {"inside a stream": inside, "after a stray stream": stray,
                            "untyped object stream": untyped}.items():
            with self.subTest(label):
                self.assertRefused("a.pdf", PDF.replace(b"%%EOF", body + b"%%EOF"), "scripts, launch or remote actions")
        self.assertRefused("a.pdf", PDF.replace(b"%%EOF", double + b"%%EOF"), "object stream it can't check")

    def test_more_hidden_pdf_scripts_are_refused(self):
        hidden = {
            "a rendition with a script": b"stream\n2 0 obj<</S/Rendition/JS(app.alert(1))>>endobj\nendstream\n",
            "an indirect action type": b"stream\n2 0 obj<</S 9 0 R>>endobj 9 0 obj/JavaScript endobj\nendstream\n",
            "an xfa form": b"1 0 obj<</AcroForm<</XFA 7 0 R>>>>endobj\n",
            "a comment after /S": b"stream\n2 0 obj<</S%c\n/JavaScript/JS 3 0 R>>endobj\nendstream\n",
        }
        for label, body in hidden.items():
            with self.subTest(label):
                self.assertRefused("a.pdf", PDF.replace(b"%%EOF", body + b"%%EOF"), "scripts, launch or remote actions")
        packed = b"2 0 <</S/Launch/F(cmd.exe)>>".hex().encode() + b">"
        untyped = b"4 0 obj<</N 1/First 4/Filter/ASCIIHexDecode>>stream\n" + packed + b"\nendstream endobj\n"
        for body in (untyped, b"stream\n" + untyped + b"endstream\n"):
            with self.subTest(body=body[:20]):
                self.assertRefused("a.pdf", PDF.replace(b"%%EOF", body + b"%%EOF"), "object stream")

    def test_hostile_pdfs_are_checked_quickly(self):
        import time
        for data in (b"%PDF-1.4\n%" + b"/S%" * 300_000,
                     b"%PDF-1.4\n1 0 obj<</Length 9>>stream\n" + (b"stream\n\x78\x9c" + b"A" * 50) * 100_000 + b"\nendstream",
                     b"%PDF-1.4\n" + b"/First stream\n\x78\x9c" * 200_000):
            started = time.monotonic()
            validate("a.pdf", data)
            self.assertLess(time.monotonic() - started, 5)

    def test_an_object_stream_ending_with_crlf_passes(self):
        """As Word writes them: "endstream\\r\\n" ends the object stream; it starts nothing."""
        import zlib
        packed = zlib.compress(b"5 0 <</Type/Font>>")
        objstm = (b"4 0 obj\r\n<</Type/ObjStm/N 1/First 4/Filter/FlateDecode/Length %d>>\r\nstream\r\n" % len(packed)
                  + packed + b"\r\nendstream\r\nendobj\r\n")
        self.assertIsNone(validate("a.pdf", PDF.replace(b"%%EOF", objstm + b"%%EOF")))

    def test_pdfs_with_large_images_pass(self):
        import zlib
        image = zlib.compress(bytes(4000 * 3000 * 3))
        objects = b"".join(b"%d 0 obj<</Type/XObject/Subtype/Image/Width 4000/Height 3000/ColorSpace/DeviceRGB"
                           b"/BitsPerComponent 8/Filter/FlateDecode/Length %d>>stream\n" % (i, len(image))
                           + image + b"\nendstream endobj\n" for i in range(10, 18))
        self.assertIsNone(validate("a.pdf", PDF.replace(b"%%EOF", objects + b"%%EOF")))

    def test_only_the_objects_own_filter_counts(self):
        import zlib
        twice = zlib.compress(zlib.compress(b"1 0 <<>>"))
        dictionary = b"<</X<</Filter/FlateDecode>>/Type/ObjStm/N 1/First 4/Filter[/FlateDecode/FlateDecode]>>"
        body = b"4 0 obj" + dictionary + b"stream\n" + twice + b"\nendstream endobj\n"
        self.assertRefused("a.pdf", PDF.replace(b"%%EOF", body + b"%%EOF"), "object stream")
        repeated = b"4 0 obj<</Type/ObjStm/Filter/FlateDecode/Filter/FlateDecode>>stream\n" + zlib.compress(b"1 0 <<>>")
        self.assertRefused("a.pdf", PDF.replace(b"%%EOF", repeated + b"\nendstream endobj\n%%EOF"), "object stream")

    def test_a_pdf_with_many_links_passes(self):
        link = b"%d 0 obj<</Type/Annot/Subtype/Link/A<</S/URI/URI(https://example.com/%d)>>>>endobj\n"
        body = b"".join(link % (i, i) for i in range(10, 150_010))
        self.assertIsNone(validate("a.pdf", PDF.replace(b"%%EOF", body + b"%%EOF")))

    def test_a_prefixed_relationship_attribute_is_refused(self):
        rels = ('<Relationships xmlns:p="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="r1" Type="x/attachedTemplate" Target="file://h/s/t.dotm" '
                'p:TargetMode="External"/></Relationships>')
        self.assertRefused("a.docx", zipped("[Content_Types].xml", "word/document.xml",
                                            ("word/_rels/settings.xml.rels", rels)), "links to an outside file")

    def test_ordinary_pdfs_that_mention_javascript_pass(self):
        def pdf(body):
            return b"%PDF-1.4\n1 0 obj<</Type /Catalog " + body + b">>endobj\n%%EOF"
        for body in (b"/URI(https://developer.mozilla.org/en-US/docs/Web/JavaScript)",
                     b"/Title (HTML/JavaScript/CSS)", b"/BaseFont/JS-Bold", b"/Title <2F4A53>",
                     b"/Note (a \\) still /JS inside) /Done true"):
            with self.subTest(body=body):
                self.assertIsNone(validate("a.pdf", pdf(body)))

    def test_long_sheet_names_are_cut_in_describe(self):
        book = zipped("[Content_Types].xml", ("xl/workbook.xml", f'<sheet name="{"n" * 200}"/><sheet name="B"/>'))
        text = describe("a.xlsx", book)
        self.assertEqual(text, f"2 sheets: {'n' * 63}…, B")

    def test_describe_never_raises_on_a_corrupt_entry(self):
        good = zipped("[Content_Types].xml", ("xl/workbook.xml", '<sheet name="A"/>' * 2000))
        marker = good.index(b"xl/workbook.xml") + len(b"xl/workbook.xml")
        bad = good[:marker + 4] + bytes(b ^ 0xFF for b in good[marker + 4:marker + 24]) + good[marker + 24:]
        self.assertIsNone(validate("a.xlsx", bad))  # the names are fine; only inflating fails
        self.assertEqual(describe("a.xlsx", bad), "workbook")

    def test_many_sheets_are_summarised(self):
        book = zipped("[Content_Types].xml", ("xl/workbook.xml", "".join(f'<sheet name="S{i}"/>' for i in range(25))))
        text = describe("a.xlsx", book)
        self.assertTrue(text.startswith("25 sheets: S0, S1"), text)
        self.assertTrue(text.endswith("S19, +5 more"), text)

    def test_binary_limit(self):
        from unittest.mock import patch
        from deep_agents_demo.features.files import validate as module
        with patch.object(module, "BINARY_LIMIT", 10):
            self.assertRefused("a.pdf", PDF, "larger than")

    def test_xlsx_describe_caps_read(self):
        junk = b" " * (5 * 1024 * 1024)
        big = zipped(("[Content_Types].xml", ""),
                     ("xl/workbook.xml", junk.decode() + '<sheet name="Late"/>'))
        self.assertEqual(describe("a.xlsx", big), "workbook")


class FakeBackend:
    """A sandbox: files exist only behind download_files, not on the local disk."""

    def __init__(self, files):
        self.files, self.asked = files, []

    def download_files(self, paths):
        self.asked += list(paths)
        return [FileDownloadResponse(path=p, content=self.files.get(p),
                                     error=None if p in self.files else "file_not_found") for p in paths]


class FilesBase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.workspace = self.root / "ws"
        self.workspace.mkdir()
        self.store = OutputStore(self.root / "outputs")
        self.backend = FilesystemBackend(root_dir=str(self.workspace), virtual_mode=True)
        SEEN.clear()

    def run_turn(self, *responses, backend=None, user="alice", thread=None, chat_of=None):
        features = [files_feature(backend or self.backend, self.store, user, chat_of=chat_of or thread_chat(user))]
        model = Model(responses=[*responses, AIMessage(content="done")])
        agent = build_agent(model, InMemorySaver(), self.backend, features)
        config = {"configurable": {"thread_id": thread or thread_id("alice", "parks")}}
        result = agent.invoke({"messages": [{"role": "user", "content": "go"}]}, config)
        return [m for m in result["messages"] if m.type == "tool" and m.name == "send_file"]


class SendFileTests(FilesBase):

    def test_valid_markdown_is_saved_as_v1(self):
        (self.workspace / "plan.md").write_bytes(b"# Plan\n\nSecret sauce.")
        [message] = self.run_turn(call("send_file", {"path": "/plan.md", "caption": "the plan"}, "s1"))
        result = json.loads(message.content)
        self.assertEqual(set(result), {"name", "version", "bytes", "kind", "details"})
        self.assertEqual(result["details"], "md, 21 B")
        self.assertEqual((result["name"], result["version"], result["kind"]), ("plan.md", 1, "md"))
        self.assertNotIn("Secret sauce", message.content)
        self.assertIs(message.artifact["saved"], True)
        self.assertEqual(self.store.read("alice", "parks", "plan.md"), b"# Plan\n\nSecret sauce.")
        self.assertEqual(self.store.list("alice", "parks")[0].caption, "the plan")

    def test_a_name_is_cleaned_once(self):
        (self.workspace / "!!.md").write_bytes(b"# Plan")
        [message] = self.run_turn(call("send_file", {"path": "/!!.md"}, "s1"))
        self.assertEqual(json.loads(message.content)["name"], "__.md")

    def test_a_new_version_says_what_changed(self):
        (self.workspace / "plan.md").write_bytes(b"one\ntwo\nthree\n")
        self.run_turn(call("send_file", {"path": "/plan.md"}, "s1"))
        (self.workspace / "plan.md").write_bytes(b"one\n2\nthree\nfour\n")
        [message] = self.run_turn(call("send_file", {"path": "/plan.md"}, "s2"))
        result = json.loads(message.content)
        self.assertEqual(result["version"], 2)
        self.assertEqual(result["changes"], "changed from v1: +2 −1 lines")

    def test_a_first_version_has_no_change_line(self):
        (self.workspace / "plan.md").write_bytes(b"# Plan")
        [message] = self.run_turn(call("send_file", {"path": "/plan.md"}, "s1"))
        self.assertNotIn("changes", json.loads(message.content))

    def test_failures_save_nothing(self):
        (self.workspace / "notes.exe").write_text("x", encoding="utf-8")
        (self.workspace / "keys.md").write_text("key: AKIAABCDEFGHIJKLMNOP", encoding="utf-8")
        messages = self.run_turn(call("send_file", {"path": "/missing.md"}, "s1"),
                                 call("send_file", {"path": "/notes.exe"}, "s2"),
                                 call("send_file", {"path": "/keys.md"}, "s3"))
        self.assertEqual(len(messages), 3)
        for message, words in zip(messages, ("write_file", ".md", "credential")):
            self.assertIn(words, message.content)
            self.assertIsNone(message.artifact)
        self.assertEqual(self.store.list("alice", "parks"), [])

    def test_reads_through_the_backend_not_the_disk(self):
        sandbox = FakeBackend({"/home/daytona/report.md": b"# Report"})
        self.run_turn(call("send_file", {"path": "/home/daytona/report.md"}, "s1"), backend=sandbox)
        self.assertEqual(self.store.read("alice", "parks", "report.md"), b"# Report")

    def test_relative_path_is_read_as_given(self):
        sandbox = FakeBackend({"report.md": b"# Report"})
        self.run_turn(call("send_file", {"path": "report.md"}, "s1"), backend=sandbox)
        self.assertEqual(sandbox.asked, ["report.md"])

    def test_an_unreadable_relative_path_asks_for_the_absolute_one(self):
        sandbox = FakeBackend({"/home/daytona/report.md": b"# Report"})
        [message] = self.run_turn(call("send_file", {"path": "report.md"}, "s1"), backend=sandbox)
        self.assertIn("absolute path", message.content)
        self.assertNotIn("Write the file first", message.content)
        [message] = self.run_turn(call("send_file", {"path": "/home/daytona/gone.md"}, "s1"), backend=sandbox)
        self.assertIn("Write the file first", message.content)

    def test_a_caption_is_kept_on_one_line(self):
        (self.workspace / "plan.md").write_bytes(b"# Plan")
        self.run_turn(call("send_file", {"path": "/plan.md", "caption": "the plan\nfor the park"}, "s1"))
        self.assertEqual(self.store.list("alice", "parks")[0].caption, "the plan for the park")

    def test_a_disabled_send_file_takes_its_instructions_with_it(self):
        (self.workspace / "plan.md").write_bytes(b"# Plan")
        self.store.save("alice", "parks", "plan.md", b"# Plan")
        model = Model(responses=[AIMessage(content="done")])
        agent = build_agent(model, InMemorySaver(), self.backend,
                            [files_feature(self.backend, self.store, "alice", chat_of=thread_chat("alice"))], disabled_tools=("send_file",))
        agent.invoke({"messages": [{"role": "user", "content": "go"}]},
                     {"configurable": {"thread_id": thread_id("alice", "parks")}})
        [prompt, *_] = [str(m[0].content) for kind, m in SEEN if kind == "messages"]
        self.assertNotIn("deliver it with send_file", prompt)
        self.assertIn("Turned off in this setup: send_file", prompt)

    def test_identity_comes_from_code(self):
        """The user is fixed by code and the chat comes from chat_of: whatever the thread id says."""
        (self.workspace / "plan.md").write_text("# Plan", encoding="utf-8")
        thread = thread_id("bob", "elsewhere")
        [message] = self.run_turn(call("send_file", {"path": "/plan.md"}, "s1"), thread=thread,
                                  chat_of=lambda: "parks")
        self.assertEqual(json.loads(message.content)["name"], "plan.md")
        self.assertEqual(self.store.read("alice", "parks", "plan.md"), b"# Plan")
        self.assertFalse((self.root / "outputs" / "bob").exists())
        tool = files_feature(self.backend, self.store, "alice", chat_of=lambda: "parks").tools[0]
        self.assertEqual(set(tool.tool_call_schema.model_json_schema()["properties"]), {"path", "caption"})

    def test_a_run_without_a_chat_is_refused(self):
        (self.workspace / "plan.md").write_text("# Plan", encoding="utf-8")
        [message] = self.run_turn(call("send_file", {"path": "/plan.md"}, "s1"), thread="t", chat_of=lambda: None)
        self.assertIn("chat", message.content)
        self.assertIsNone(message.artifact)

    def test_a_describe_failure_leaves_nothing_saved(self):
        from unittest.mock import patch
        (self.workspace / "r.pdf").write_bytes(PDF)
        with patch("deep_agents_demo.features.files.feature.describe", side_effect=RuntimeError("boom")):
            [message] = self.run_turn(call("send_file", {"path": "/r.pdf"}, "s1"))
        self.assertIn("boom", message.content)
        self.assertIsNone(message.artifact)
        self.assertEqual(self.store.list("alice", "parks"), [])

    def test_a_binary_new_version_says_the_sizes(self):
        from unittest.mock import patch
        self.store.save("alice", "parks", "r.docx", b"0123456789")
        (self.workspace / "r.docx").write_bytes(b"0123456789AB")
        with patch("deep_agents_demo.features.files.feature.validate", return_value=None), \
                patch("deep_agents_demo.features.files.feature.strip_outside_fields", side_effect=lambda d: (d, [])):
            [message] = self.run_turn(call("send_file", {"path": "/r.docx"}, "s1"))
        self.assertEqual(json.loads(message.content)["changes"], "changed from v1: binary: 10 → 12 bytes")

    def test_runtime_features_wire_chat_of_to_the_scope(self):
        from types import SimpleNamespace

        from deep_agents_demo.features.sandbox.scope import ChatScope
        from deep_agents_demo.startup.runtime import features
        (self.workspace / "plan.md").write_text("# Plan", encoding="utf-8")
        resources = SimpleNamespace(
            settings=SimpleNamespace(file_output="auto", sandbox=SimpleNamespace(provider="none", isolation="chat"),
                                     memory=SimpleNamespace(recall_mode="auto")),
            sandbox=SimpleNamespace(backend=self.backend, skills_prefix="", feature=None, workdir=None, for_user=None),
            outputs=self.store, memory=None, documents=None)
        scope = ChatScope("alice", "parks")
        files = next(f for f in features(resources, "alice", scope=scope) if f.name == "files")
        scope.chat = "other"
        agent = build_agent(Model(responses=[call("send_file", {"path": "/plan.md"}, "s1"), AIMessage(content="ok")]),
                            InMemorySaver(), self.backend, [files])
        agent.invoke({"messages": [{"role": "user", "content": "go"}]}, {"configurable": {"thread_id": "t"}})
        self.assertEqual(self.store.read("alice", "other", "plan.md"), b"# Plan")
        self.assertEqual(self.store.list("alice", "parks"), [])

    def test_subagents_cannot_send_files(self):
        self.run_turn(delegate("general-purpose"), AIMessage(content="sub done"))
        tool_lists = [names for kind, names in SEEN if kind == "tools"]
        self.assertIn("send_file", tool_lists[0], "the main agent has it")
        self.assertTrue(all("send_file" not in names for names in tool_lists[1:-1]), tool_lists)
        SEEN.clear()
        model = Model(responses=[AIMessage(content="ok")])
        worker = worker_factory(model, InMemorySaver(), self.backend, [files_feature(self.backend, self.store, "alice", chat_of=thread_chat("alice"))])
        worker("general-purpose").invoke({"messages": [{"role": "user", "content": "go"}]},
                                         {"configurable": {"thread_id": "w"}})
        tool_lists = [names for kind, names in SEEN if kind == "tools"]
        self.assertTrue(tool_lists and all("send_file" not in names for names in tool_lists), tool_lists)

    def test_delivered_files_are_listed_for_the_model(self):
        (self.workspace / "plan.md").write_text("# Plan", encoding="utf-8")
        self.run_turn(call("send_file", {"path": "/plan.md"}, "s1"))
        prompts = [str(m[0].content) for kind, m in SEEN if kind == "messages"]
        self.assertNotIn("plan.md (v1)", prompts[0])
        self.assertIn("Files delivered in this chat: plan.md (v1).", prompts[-1])

    def test_modes(self):
        self.assertIsNone(files_feature(self.backend, self.store, "alice", mode="never"))
        self.assertIn("for every answer longer than a few lines",
                      files_feature(self.backend, self.store, "alice", mode="always").prompt)
        self.assertNotIn("for every answer longer than a few lines",
                         files_feature(self.backend, self.store, "alice").prompt)

    def test_errors_come_back_to_the_agent(self):
        """Nothing send_file meets may end the chat session: each failure is a message."""
        from unittest.mock import patch

        class Exploding(FakeBackend):
            def download_files(self, paths):
                raise ConnectionError("sandbox unreachable")
        (self.workspace / "big.csv").write_bytes(b"a,b\n" + b"x" * 200_000 + b",1\n")
        (self.workspace / "deep.json").write_bytes(b"[" * 100_000 + b"]" * 100_000)
        (self.workspace / "ok.md").write_bytes(b"# ok")
        cases = [({"path": "/big.csv"}, None, "Not sent"),
                 ({"path": "/deep.json"}, None, "Not sent"),
                 ({"path": "/x.md"}, Exploding({}), "sandbox unreachable")]
        for args, backend, words in cases:
            with self.subTest(args=args):
                [message] = self.run_turn(call("send_file", args, "s1"), backend=backend)
                self.assertIn(words, message.content)
                self.assertIsNone(message.artifact)
        with patch.object(self.store, "save", side_effect=PermissionError("[WinError 5] Access is denied")):
            [message] = self.run_turn(call("send_file", {"path": "/ok.md"}, "s1"))
        self.assertIn("Access is denied", message.content)
        self.assertEqual(self.store.list("alice", "parks"), [])



class FileEventTests(FilesBase):
    def turn_lines(self, *responses):
        from recording_ui import RecordingUI

        from deep_agents_demo.core.turns import run_turn
        ui = RecordingUI()
        features = [files_feature(self.backend, self.store, "alice", chat_of=thread_chat("alice"))]
        model = Model(responses=[*responses, AIMessage(content="done")])
        agent = build_agent(model, InMemorySaver(), self.backend, features)
        run_turn(agent, "go", {"configurable": {"thread_id": thread_id("alice", "parks")}}, ui)
        return [line for line in ui.lines if line.startswith("[file]")]

    def test_one_file_event_for_a_successful_send(self):
        (self.workspace / "plan.md").write_bytes(b"# Plan")
        [line] = self.turn_lines(call("send_file", {"path": "/plan.md"}, "s1"))
        self.assertTrue(line.startswith("[file] plan.md  v1  6 B  ->  "), line)

    def test_no_file_event_for_a_failed_send(self):
        self.assertEqual(self.turn_lines(call("send_file", {"path": "/missing.md"}, "s1")), [])

    def test_a_quiet_run_still_shows_the_file(self):
        """--prompt prints only the answer, but a delivered file is part of the answer."""
        from recording_ui import RecordingUI

        from deep_agents_demo.core.turns import run_turn
        (self.workspace / "plan.md").write_bytes(b"# Plan")
        ui = RecordingUI()
        model = Model(responses=[call("send_file", {"path": "/plan.md"}, "s1"), AIMessage(content="Here it is.")])
        agent = build_agent(model, InMemorySaver(), self.backend, [files_feature(self.backend, self.store, "alice", chat_of=thread_chat("alice"))])
        run_turn(agent, "go", {"configurable": {"thread_id": thread_id("alice", "parks")}}, ui, quiet=True)
        self.assertEqual(len(ui.lines), 2, ui.lines)
        self.assertTrue(ui.lines[0].startswith("[file] plan.md  v1"), ui.lines)
        self.assertEqual(ui.lines[1], "Here it is.")


class ImageListTests(unittest.TestCase):
    def test_the_store_and_the_checks_share_one_image_list(self):
        from deep_agents_demo.features.files import validate
        from deep_agents_demo.models import media
        from deep_agents_demo.persistence import outputs
        self.assertIs(validate.IMAGE_TYPES, media.IMAGE_TYPES)
        self.assertIs(outputs.IMAGE_KINDS, media.IMAGE_KINDS)
        self.assertEqual(media.IMAGE_KINDS, frozenset({"png", "jpg", "jpeg"}))
        self.assertEqual(media.IMAGE_TYPES["png"], "image/png")
        self.assertEqual(media.IMAGE_TYPES["jpeg"], media.IMAGE_TYPES["jpg"])


if __name__ == "__main__":
    unittest.main()
