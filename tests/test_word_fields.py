"""Word fields that fetch content from outside the file are removed before a delivery."""
import io
import json
import unittest
import zipfile

from deep_agents_demo.features.files.fields import strip_outside_fields
from deep_agents_demo.features.files.validate import validate

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
HEAD = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<w:document xmlns:w="{W}" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        f'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" mc:Ignorable="w14"><w:body>')
TAIL = "</w:body></w:document>"


def run(text):
    return f"<w:r><w:t>{text}</w:t></w:r>"


def complex_field(*instructions, result="RESULT"):
    """A field as Word writes it: begin, the instruction (maybe split over runs), separate,
    the result, end."""
    parts = ['<w:r><w:fldChar w:fldCharType="begin"/></w:r>']
    parts += [f'<w:r><w:instrText xml:space="preserve">{i}</w:instrText></w:r>' for i in instructions]
    parts += ['<w:r><w:fldChar w:fldCharType="separate"/></w:r>', result, '<w:r><w:fldChar w:fldCharType="end"/></w:r>']
    return "".join(parts)


def docx(body, **parts):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr("word/document.xml", HEAD + body + TAIL)
        archive.writestr("word/media/image1.png", b"\x89PNG not really")
        for name, text in parts.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def document(data, part="word/document.xml"):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return archive.read(part).decode("utf-8")


class StripOutsideFieldsTests(unittest.TestCase):
    def test_a_file_without_such_fields_is_returned_unchanged(self):
        data = docx("<w:p>" + run("hello") + complex_field(" PAGE ", result=run("3")) + "</w:p>")
        cleaned, removed = strip_outside_fields(data)
        self.assertIs(cleaned, data)
        self.assertEqual(removed, [])

    def test_a_split_includepicture_field_is_removed_and_its_picture_kept(self):
        field = complex_field(" INCLUDE", 'PICTURE "\\\\\\\\attacker\\\\share\\\\a.png" \\d ', result=run("PICTURE-KEPT"))
        data = docx("<w:p>" + run("before") + field + run("after") + "</w:p>")
        cleaned, removed = strip_outside_fields(data)
        self.assertEqual(removed, ["INCLUDEPICTURE"])
        xml = document(cleaned)
        for gone in ("INCLUDE", "attacker", "fldChar", "instrText"):
            self.assertNotIn(gone, xml)
        self.assertLess(xml.index("before"), xml.index("PICTURE-KEPT"))
        self.assertLess(xml.index("PICTURE-KEPT"), xml.index("after"))
        self.assertIsNone(validate("a.docx", cleaned))

    def test_every_outside_field_kind_is_removed(self):
        for kind in ("INCLUDEPICTURE", "includetext", "LINK", "DDE", "DDEAUTO", "IMPORT"):
            with self.subTest(kind=kind):
                _cleaned, removed = strip_outside_fields(docx("<w:p>" + complex_field(f" {kind} x ") + "</w:p>"))
                self.assertEqual(removed, [kind.upper()])

    def test_other_fields_stay(self):
        body = ("<w:p>" + complex_field(" PAGE ", result=run("3")) + complex_field(" INCLUDEPICTURE x ")
                + complex_field(" TOC \\o ", result=run("toc")) + "</w:p>")
        xml = document(strip_outside_fields(docx(body))[0])
        self.assertIn(" PAGE ", xml)
        self.assertIn(" TOC ", xml)
        self.assertEqual(xml.count('w:fldCharType="begin"'), 2)

    def test_a_field_nested_in_the_result_stays(self):
        inner = complex_field(" PAGE ", result=run("3"))
        xml = document(strip_outside_fields(docx("<w:p>" + complex_field(" INCLUDETEXT x ", result=inner) + "</w:p>"))[0])
        self.assertIn(" PAGE ", xml)
        self.assertEqual(xml.count('w:fldCharType="begin"'), 1)
        self.assertEqual(xml.count('w:fldCharType="end"'), 1)

    def test_a_field_nested_in_the_instruction_goes_with_it(self):
        inner = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText> MERGEFIELD path </w:instrText></w:r>'
                 '<w:r><w:fldChar w:fldCharType="end"/></w:r>')
        body = ('<w:p><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText> INCLUDEPICTURE "</w:instrText></w:r>'
                + inner + '<w:r><w:fldChar w:fldCharType="separate"/></w:r>' + run("PIC")
                + '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')
        cleaned, removed = strip_outside_fields(docx(body))
        xml = document(cleaned)
        self.assertEqual(removed, ["INCLUDEPICTURE"])
        self.assertNotIn("fldChar", xml)
        self.assertNotIn("MERGEFIELD", xml)
        self.assertIn("PIC", xml)

    def test_a_simple_field_is_unwrapped(self):
        body = f'<w:p><w:fldSimple w:instr=" LINK Excel.Sheet.12 &quot;\\\\\\\\h\\\\s\\\\b.xlsx&quot; ">{run("TABLE")}</w:fldSimple></w:p>'
        cleaned, removed = strip_outside_fields(docx(body))
        xml = document(cleaned)
        self.assertEqual(removed, ["LINK"])
        self.assertNotIn("fldSimple", xml)
        self.assertIn("TABLE", xml)

    def test_headers_footers_and_notes_are_cleaned_too(self):
        header = HEAD.replace("w:document", "w:hdr").replace("<w:body>", "") + "<w:p>" + complex_field(" INCLUDEPICTURE x ") + "</w:p></w:hdr>"
        cleaned, removed = strip_outside_fields(docx("<w:p/>", **{"word/header1.xml": header}))
        self.assertEqual(removed, ["INCLUDEPICTURE"])
        self.assertNotIn("INCLUDEPICTURE", document(cleaned, "word/header1.xml"))

    def test_prefixes_and_other_parts_are_kept(self):
        data = docx("<w:p>" + complex_field(" INCLUDEPICTURE x ") + "</w:p>")
        cleaned, _removed = strip_outside_fields(data)
        xml = document(cleaned)
        self.assertIn("<w:document", xml)
        self.assertIn('mc:Ignorable="w14"', xml)
        with zipfile.ZipFile(io.BytesIO(cleaned)) as after, zipfile.ZipFile(io.BytesIO(data)) as before:
            self.assertEqual(after.namelist(), before.namelist())
            self.assertEqual(after.read("word/media/image1.png"), before.read("word/media/image1.png"))

    def test_a_utf16_part_is_cleaned(self):
        xml = (HEAD + "<w:p>" + complex_field(" INCLUDEPICTURE x ") + "</w:p>" + TAIL).replace('encoding="UTF-8"', 'encoding="UTF-16"')
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("word/document.xml", xml.encode("utf-16"))
        cleaned, removed = strip_outside_fields(buffer.getvalue())
        self.assertEqual(removed, ["INCLUDEPICTURE"])
        self.assertNotIn("INCLUDEPICTURE", document_any(cleaned))

    def test_an_unfinished_or_unreadable_part_is_refused(self):
        unfinished = '<w:p><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText> INCLUDEPICTURE x</w:instrText></w:r></w:p>'
        for body in (unfinished,):
            with self.subTest(body=body[:30]), self.assertRaisesRegex(ValueError, "field"):
                strip_outside_fields(docx(body))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("word/document.xml", '<!DOCTYPE d [<!ENTITY e "INCLUDEPICTURE">]><d>&e;</d>')
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            strip_outside_fields(buffer.getvalue())


R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
IMAGE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"


def rels(*entries):
    return ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(entries) + "</Relationships>")


class LinkedPictureTests(unittest.TestCase):
    """Word stores an INCLUDEPICTURE picture embedded (r:id) and linked to its source (r:href)."""

    def picture(self, attributes):
        body = (f'<w:p xmlns:v="urn:schemas-microsoft-com:vml" xmlns:r="{R}"><w:r><w:pict>'
                f'<v:shape><v:imagedata {attributes}/></v:shape></w:pict></w:r></w:p>')
        return docx(body, **{"word/_rels/document.xml.rels": rels(
            f'<Relationship Id="rId4" Type="{IMAGE}" Target="media/image1.png"/>',
            f'<Relationship Id="rId5" Type="{IMAGE}" Target="file:///\\\\h\\s\\chart.png" TargetMode="External"/>',
            '<Relationship Id="rId9" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
            'Target="https://example.com" TargetMode="External"/>')})

    def test_the_link_of_an_embedded_picture_is_removed(self):
        data = self.picture('r:id="rId4" r:href="rId5"')
        self.assertIn("links to an outside file", validate("a.docx", data))
        cleaned, removed = strip_outside_fields(data)
        self.assertEqual(removed, ["linked picture"])
        self.assertIsNone(validate("a.docx", cleaned))
        xml = document(cleaned)
        self.assertIn('r:id="rId4"', xml)
        self.assertNotIn("rId5", xml)
        links = document(cleaned, "word/_rels/document.xml.rels")
        self.assertNotIn("rId5", links)
        self.assertIn("rId9", links)  # hyperlinks stay

    def test_a_picture_that_is_only_linked_is_left_to_be_refused(self):
        data = self.picture('r:href="rId5"')
        cleaned, removed = strip_outside_fields(data)
        self.assertEqual(removed, [])
        self.assertIn("links to an outside file", validate("a.docx", cleaned))


def document_any(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return archive.read("word/document.xml").decode("utf-16")


class SendFileRemovesFieldsTests(unittest.TestCase):
    def test_send_file_delivers_the_cleaned_file_and_says_so(self):
        from test_files import FilesBase, call  # the send_file fixtures
        base = FilesBase("run_turn")
        base.setUp()
        data = docx("<w:p>" + complex_field(" INCLUDEPICTURE \"\\\\\\\\h\\\\s\\\\a.png\" ", result=run("PIC")) + "</w:p>")
        (base.workspace / "r.docx").write_bytes(data)
        [message] = base.run_turn(call("send_file", {"path": "/r.docx"}, "s1"))
        result = json.loads(message.content)
        self.assertIn("removed", result)
        self.assertIn("INCLUDEPICTURE", result["removed"])
        saved = base.store.read("alice", "parks", "r.docx")
        self.assertNotIn("INCLUDEPICTURE", document(saved))
        self.assertIn("PIC", document(saved))


if __name__ == "__main__":
    unittest.main()
