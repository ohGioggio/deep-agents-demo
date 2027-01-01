"""The PDF check: a file is rewritten, the copy is checked, and only the copy is delivered.

Every PDF here is a complete one built in memory; none is written to disk outside a test's own
delivery store. What the check decides about a file is asked of the worker's own code, in this
process; the worker as a process is run once for each kind of outcome and for the limits.
"""
import ctypes
import io
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import pikepdf
from support.documents import PDF, document, stream

from deep_agents_demo.core.delivery import DeliveryRefused
from deep_agents_demo.features.files import pdf_check, pdf_worker
from deep_agents_demo.features.files.feature import deliver_file
from deep_agents_demo.features.files.pdf_check import clean_pdf
from deep_agents_demo.features.files.validate import validate
from deep_agents_demo.persistence.outputs import OutputStore

ACTIONS = ("JavaScript", "JS", "Launch", "GoToR", "GoToE", "SubmitForm", "ImportData", "Rendition", "XFA",
           "RichMediaExecute")
ACTION_NAME = re.compile(rb"/(?:" + "|".join(ACTIONS).encode() + rb")(?![^\s/<>\[\]()])")
TEXT = re.compile(rb"\((?:\\.|[^\\)])*\)")  # a literal string: words, not names
REFUSED = "contains scripts, launch or remote actions"


def link(action: bytes, packed: bool = False) -> bytes:
    """A page with one link (object 4) whose action is object 5."""
    return document(page=b"/Annots[4 0 R]", packed=packed, objects={
        4: b"<</Type/Annot/Subtype/Link/Rect[10 10 100 100]/A 5 0 R>>", 5: action})


def actions_in(copy: bytes) -> list[bytes]:
    """The action names left in any object or the trailer, read apart from the check's own walk."""
    with pikepdf.open(io.BytesIO(copy), attempt_recovery=False) as pdf:
        written = [pdf.trailer.unparse()]
        for item in pdf.objects:
            if isinstance(item, pikepdf.Stream):
                item = item.stream_dict
            if isinstance(item, pikepdf.Object):
                written.append(item.unparse(resolved=True))
    return [name for text in written for name in ACTION_NAME.findall(TEXT.sub(b"()", text))]


def checked(data: bytes) -> tuple[bytes | None, str | None]:
    """What ``clean_pdf("a.pdf", data)`` answers, without starting a process. An error the worker
    has no words for is not caught: here it fails the test."""
    try:
        return pdf_worker.clean(data, pdf_check.BINARY_LIMIT, pdf_check.MAX_PDF_OBJECTS), None
    except pdf_worker.Problem as problem:
        return None, f"a.pdf {problem}"
    except pikepdf.PasswordError:
        return None, f"a.pdf {pdf_worker.ENCRYPTED}"
    except pikepdf.PdfError:
        return None, f"a.pdf {pdf_worker.DAMAGED}"


class Base(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(pdf_check, "TIMEOUT", 120)  # a busy computer must not change an answer
        patcher.start()
        self.addCleanup(patcher.stop)

    def passed(self, data: bytes, check=checked) -> bytes:
        copy, problem = check(data)
        self.assertIsNone(problem)
        self.assertEqual(actions_in(copy), [])
        self.assertNotIn(b"/ObjStm", copy)
        return copy

    def refused(self, data: bytes, why: str = "", check=checked) -> str:
        copy, problem = check(data)
        self.assertIsNone(copy, problem)
        self.assertTrue(problem.startswith("a.pdf "), problem)
        self.assertIn(why, problem)
        return problem


def worker_check(data: bytes) -> tuple[bytes | None, str | None]:
    return clean_pdf("a.pdf", data)


class WorkerProcessTests(Base):
    """One run of the real process for each kind of answer (time and memory have their own)."""

    def test_a_clean_file(self):
        data = ordinary(packed=True)
        self.assertEqual(self.passed(data, worker_check), checked(data)[0])

    def test_refused_damaged_and_encrypted_files(self):
        for data, why in ((link(b"<</S/Launch>>"), f"{REFUSED} (/Launch)"), (PDF[:PDF.index(b"xref")], "can't be read"),
                          (protected("secret"), "encrypted")):
            with self.subTest(why):
                self.assertEqual(self.refused(data, why, worker_check), checked(data)[1])


class ActionTests(Base):
    def test_every_action_plain_escaped_and_packed(self):
        for name in ACTIONS:
            escaped = f"#{ord(name[0]):02x}{name[1:]}"
            for written in (name, escaped):
                for action in (f"<</S/{written}>>", f"<</S/Named/{written}(x)>>"):
                    for packed in (False, True):
                        with self.subTest(action=action, packed=packed):
                            self.refused(link(action.encode(), packed), f"{REFUSED} (/{name})")

    def test_the_worker_lists_these_actions(self):
        source = pdf_check.WORKER.read_text(encoding="utf-8")
        listed = source[source.index("PDF_ACTIONS = {"):]
        self.assertEqual(set(re.findall(r'"/(\w+)"', listed[:listed.index("}")])), set(ACTIONS))

    def test_actions_are_found_wherever_the_value_sits(self):
        cases = {
            "nested": document(catalog=b"/A[<</B[<</S/Launch>>]>>]"),
            "on the trailer": document(trailer=b"/Extra<</S/Launch>>"),
            "on a stream's dictionary": document(catalog=b"/X 4 0 R", objects={4: stream(b"x", b"/S/Launch")}),
            "a type kept elsewhere": document(catalog=b"/X<</S 4 0 R>>", objects={4: b"/Launch"}),
        }
        for label, data in cases.items():
            with self.subTest(label):
                self.refused(data, REFUSED)

    def test_disguises_are_refused_or_gone_from_the_copy(self):
        comments = (b"%c\n", b"%\n", b" %c\r", b"%a\n%b\n \t", b"%" + b"z" * 5000 + b"\n", b"%/S%\n%/URI\n")
        spaces = (b"\x80", b"\xff", b"\x00", b"\x0c")
        forms = [b"<</S" + c + b"/Launch>>" for c in comments]
        forms += [b"<</S " + s + b"/Launch>>" for s in spaces] + [b"<</S/Launch" + s + b">>" for s in spaces]
        forms += [b"<</S/L#61unch\x80>>", b"<</#53/Launch>>", b"<</S/La#75nch/F(x)>>", b"<</S%c#0Ax\n/Java#53cript>>"]
        for action in forms:
            for packed in (False, True):
                with self.subTest(action=action[:40], packed=packed):
                    copy, problem = checked(link(action, packed))
                    if copy is not None:  # a different name to every reader: no action may be left
                        self.assertEqual(actions_in(copy), [])
                        self.assertNotIn(b"\x80", copy)  # escaped, so no reader takes it for a space
                    else:
                        self.assertTrue(problem.startswith("a.pdf "), problem)

    def test_hidden_object_streams_are_refused_or_gone_from_the_copy(self):
        for label, data in hidden_object_streams():
            with self.subTest(label):
                copy, problem = checked(data)
                if copy is not None:
                    self.assertEqual(actions_in(copy), [])
                    self.assertNotIn(b"/ObjStm", copy)
                    self.assertNotIn(b"inert-test-name", copy)
                else:
                    self.assertTrue(problem.startswith("a.pdf "), problem)

    def test_objects_nothing_points_to_are_left_out(self):
        loose = b"9 0 obj<</S/Launch/F(inert-test-name)>>endobj\n"
        data = document()
        at = data.rindex(b"xref\n0 ")
        data = data[:at] + loose + data[at:].replace(b"startxref\n%d" % at, b"startxref\n%d" % (at + len(loose)))
        self.assertNotIn(b"inert-test-name", self.passed(data))


def crafted(obj4: bytes, inside: bool = False, extra: dict | None = None) -> bytes:
    """A complete PDF whose link action is object 6, said to be in object stream 4; ``obj4`` is that
    stream as written, maybe ``inside`` another stream's data."""
    out, offsets = bytearray(b"%PDF-1.5\n"), {}

    def add(number, body):
        offsets[number] = len(out)
        out.extend(b"%d 0 obj" % number + body + b"endobj\n")

    add(1, b"<</Type/Catalog/Pages 2 0 R>>")
    add(2, b"<</Type/Pages/Count 1/Kids[3 0 R]>>")
    add(3, b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Annots[5 0 R]>>")
    add(5, b"<</Type/Annot/Subtype/Link/Rect[10 10 100 100]/A 6 0 R>>")
    for number, body in (extra or {}).items():
        add(number, body)
    if inside:
        offsets[9] = len(out)
        out.extend(b"9 0 obj<</Length %d>>stream\n" % len(obj4))
    offsets[4] = len(out) + obj4.index(b"4 0 obj")
    out.extend(obj4)
    if inside:
        out.extend(b"\nendstream endobj\n")
    at = offsets[10] = len(out)
    rows = b"".join(struct.pack(">BIH", 2, 4, 0) if n == 6 else struct.pack(">BIH", 1, offsets[n], 0)
                    if n in offsets else struct.pack(">BIH", 0, 0, 65535) for n in range(11))
    out.extend(b"10 0 obj<</Type/XRef/Size 11/Root 1 0 R/W[1 4 2]/Length %d>>stream\n" % len(rows) + rows
               + b"\nendstream endobj\nstartxref\n%d\n%%%%EOF" % at)
    return bytes(out)


def hidden_object_streams():
    """(label, file): object streams whose dictionary reads differently from reader to reader."""
    action = b"6 0 <</S/Launch/F(inert-test-name)>>"
    kind, flate = b"/Type/ObjStm/N 1/First 4", b"/Filter/FlateDecode"
    pad = b"/Pad(" + b"x" * 1100 + b")"
    once, twice = zlib.compress(action), zlib.compress(zlib.compress(action))

    def length(body):
        return b"/Length %d" % len(body)

    def obj4(head, body):
        return b"4 0 obj<<" + head + b">>stream\n" + body + b"\nendstream endobj\n"

    yield "plain", crafted(obj4(kind + flate + length(once), once))
    for stray in (b" obj", b" endobj 1 0 obj", b"%x\nobj", b" stream ", b" endstream "):
        yield f"stray {stray}", crafted(obj4(kind + flate + stray + length(once), once))
    for broken in (b"/X[>>]", b"/X[", b"/X]", b"/X<41<<>"):
        yield f"bracket {broken}", crafted(obj4(kind + flate + broken + length(once), once))
    for filtered in (b"/Filter 7 0 R/FlateDecode 1", b"/Filter[7 0 R/FlateDecode]"):
        yield f"indirect {filtered}", crafted(obj4(kind + filtered + pad + length(twice), twice),
                                              extra={7: b"[/FlateDecode/FlateDecode]"})
    for space in (b"\x80", b"\xff"):
        yield f"second filter {space}", crafted(obj4(
            kind + flate + b"/Filter" + space + b"[/FlateDecode/FlateDecode]" + pad + length(twice), twice))
    differences = zlib.compress(b"6 0 <<".ljust(40) + bytes(
        (b - a) % 256 for a, b in zip(b"6 0 <<".ljust(40), b"/S/Launch/F(inert-test-name)>>".ljust(40))))
    parms = b"<</DecodeParms<</Predictor 2/Colors 40/BitsPerComponent 8/Columns 2>>"
    for between in (b"\n", b"%endobj\n", b"\nendobj\n", b"\n/A(x\nendobj\nstartxref\n0\n%%EOF\n%)\n", b"\n/A<41\nendobj\n"):
        body = (b"4 0 obj" + parms + between + b"9 0 obj<<" + kind + flate + length(differences) + b">>stream\n"
                + differences + b"\nendstream endobj\n")
        for inside in (False, True):
            yield f"predictor behind {between} inside={inside}", crafted(body, inside)
    offset = zlib.compress(b"6 5 (    <</S/Launch/F(inert-test-name)>>)")
    yield "offset into a string", crafted(b"\n" + obj4(kind + flate + length(offset), offset))
    decoy = zlib.compress(b"6 0 <</Type/Page>>")
    yield "decoy before the data", crafted(obj4(
        kind + flate + length(once) + b"/X<41<<%>/Y(\n>> >>stream\n" + decoy + b"\nendstream" + b"x" * 1100 + b")", once))


def ordinary(packed: bool = False) -> bytes:
    """Two links, outlines, a title with slashes, page text and an image."""
    text = b"BT /F1 12 Tf 20 150 Td (Last/First name: JavaScript /JS) Tj ET"
    uri = b"<</Type/Annot/Subtype/Link/Rect[10 %d 90 %d]/A<</S/URI/URI(%s)>>>>"
    return document(
        catalog=b"/Outlines 8 0 R",
        page=b"/Annots[4 0 R 5 0 R]/Contents 6 0 R/Resources<</Font<</F1 7 0 R>>/XObject<</I 10 0 R>>>>",
        trailer=b"/Info 11 0 R", packed=packed, objects={
            4: uri % (10, 40, b"https://developer.mozilla.org/en-US/docs/Web/JavaScript"),
            5: uri % (50, 80, b"mailto:someone@example.com"),
            6: stream(text),
            7: b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
            8: b"<</Type/Outlines/First 9 0 R/Last 9 0 R/Count 1>>",
            9: b"<</Title(Last/First name)/Parent 8 0 R/Dest[3 0 R/Fit]>>",
            10: stream(zlib.compress(bytes(3 * 300 * 300)), b"/Type/XObject/Subtype/Image/Width 300/Height 300"
                                                            b"/ColorSpace/DeviceRGB/BitsPerComponent 8"
                                                            b"/Filter/FlateDecode"),
            11: b"<</Title(HTML/JavaScript/CSS)>>",
        })


def shown(data: bytes) -> tuple:
    """What a reader sees of ``ordinary``."""
    with pikepdf.open(io.BytesIO(data)) as pdf:
        page = pdf.pages[0]
        return (len(pdf.pages), page.Contents.read_bytes(), [str(a.A.URI) for a in page.Annots],
                str(pdf.Root.Outlines.First.Title), str(pdf.trailer.Info.Title),
                page.Resources.XObject.I.read_bytes())


def note(entries: bytes, objects: dict | None = None, packed: bool = False) -> bytes:
    """A page with one annotation (object 4) of these entries."""
    return document(page=b"/Annots[4 0 R]", packed=packed, objects={
        4: b"<</Type/Annot/Rect[10 10 100 100]" + entries + b">>", **(objects or {})})


def web_link(uri: bytes) -> bytes:
    """A link to ``uri``, written as a hex string so any bytes can be given."""
    return link(b"<</S/URI/URI<" + uri.hex().encode() + b">>>")


ATTACHED = "has a file attached inside it"
OUTSIDE = "keeps content in a file outside the PDF"
LINKED = "has a link to a local or network file, a script or another program"


class AttachedAndOutsideTests(Base):
    def test_rich_media_and_threads_in_another_file(self):
        self.refused(link(b"<</S/Thread/F(other.pdf)/D 0>>"), "opens a thread in another file")
        self.refused(document(catalog=b"/X<</S 4 0 R/F(a.pdf)>>", objects={4: b"/Thread"}), "thread in another file")

    def test_attached_files(self):
        embedded = stream(b"inert", b"/Type/EmbeddedFile")
        spec = b"<</Type/Filespec/F(a.txt)/EF<</F 5 0 R>>>>"
        for label, data in {
            "a file annotation": note(b"/Subtype/FileAttachment/FS 6 0 R", {5: stream(b"inert"), 6: spec}),
            "the names tree": document(catalog=b"/Names<</EmbeddedFiles<</Names[(a) 4 0 R]>>>>",
                                       objects={4: spec, 5: stream(b"inert")}),
            "packed": document(catalog=b"/AF[4 0 R]", packed=True, objects={4: spec, 5: stream(b"inert")}),
            "only the stream's type": document(catalog=b"/X 4 0 R", objects={4: embedded}),
        }.items():
            with self.subTest(label):
                self.assertIn("as its own file", self.refused(data, ATTACHED))

    def test_content_outside_the_file(self):
        form = b"/Type/XObject/Subtype/Form/BBox[0 0 1 1]"
        movie = b"/Subtype/Movie/Movie<</F(//host/share/a.avi)>>"
        for label, data in {
            "a stream in another file": document(catalog=b"/X 4 0 R", objects={4: stream(b"", b"/F(a.bin)")}),
            "its filter": document(catalog=b"/X 4 0 R", objects={4: stream(b"", b"/FFilter/FlateDecode")}),
            "a file spec": document(catalog=b"/X 4 0 R",
                                    objects={4: stream(b"", b"/F<</Type/Filespec/F(//host/a)>>")}),
            "a reference XObject": document(catalog=b"/X 4 0 R",
                                            objects={4: stream(b"q Q", form + b"/Ref<</F(b.pdf)/Page 0>>")}),
            "a movie": note(movie),
            "a movie, indirect": note(b"/Subtype/Movie/Movie 5 0 R", {5: b"<</F 6 0 R>>", 6: b"(a.avi)"}),
            "a movie's own /F": note(b"/Subtype/Movie/F(a.avi)"),
        }.items():
            with self.subTest(label):
                self.refused(data, OUTSIDE)

    def test_ordinary_f_entries_pass(self):
        for label, data in {
            "annotation flags": note(b"/Subtype/Link/F 4/A<</S/URI/URI(https://example.com)>>"),
            "flags, packed": note(b"/Subtype/Square/F 4", packed=True),
            "a movie's flags": note(b"/Subtype/Movie/F 4"),
            "a form field": document(catalog=b"/AcroForm<</Fields[4 0 R]>>",
                                     objects={4: b"<</FT/Tx/T(name)/F 4/Ff 2/V(x)>>"}),
            "a font named F": document(page=b"/Resources<</Font<</F 4 0 R>>>>",
                                       objects={4: b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"}),
            "a form XObject": document(catalog=b"/X 4 0 R", objects={4: stream(b"q Q", b"/Type/XObject/Subtype/Form")}),
            "a thread in this file": link(b"<</S/Thread/D 0>>"),
        }.items():
            with self.subTest(label):
                self.passed(data)


class LinkTests(Base):
    def test_links_to_files_and_scripts_are_refused(self):
        written = [b"file:///C:/a.txt", b"FiLe://host/share", b"file:a", b"javascript:alert(1)", b"JavaScript:x",
                   rb"\\host\share", b"//host/share", rb"\/host", rb"/\host", b"  file:x", b"\tfi\r\nle:x",
                   b"java\x00script:x", b"\x0b//host", b"\xa0file:x", b"\xef\xbb\xbffile:x",
                   b"\xfe\xff" + "file:x".encode("utf-16-be"), b"\xff\xfe" + "file:x".encode("utf-16-le"),
                   b"\xfe\xff" + "\u200b\u00a0//host".encode("utf-16-be"), rb"C:\a.txt", b"c:/a.txt", b"C|/a", b"c:a.exe",
                   b"smb://host/share", b"AFP://host", b"nfs://host/a", b"vbscript:x", b"data:text/html,x", b"ms-word:ofe|u|x",
                   b"ftp://host/a", b"unknown:x", b"|x:y",
                   rb"\??\C:\x", rb"\a", rb"docs\a.txt", rb"http:\\host", b"/??/C:/x", b"\x1ben\x1b//host",
                   b"\xfe\xff" + "\x1ben\x1b//host".encode("utf-16-be"), b"\xfe\xff" + "docs\\a".encode("utf-16-be")]
        for uri in written:
            with self.subTest(uri=uri):
                self.refused(web_link(uri), LINKED)

    def test_links_are_found_wherever_they_are_kept(self):
        for label, data in {
            "packed": link(b"<</S/URI/URI(file:x)>>", packed=True),
            "an indirect string": document(catalog=b"/X<</S/URI/URI 4 0 R>>", objects={4: b"(file:x)"}),
        }.items():
            with self.subTest(label):
                self.refused(data, LINKED)

    def test_a_base_that_is_not_a_web_address_is_refused(self):
        # A reader joins the base and each link: two halves that pass alone make //host or file:///
        for base in (b"(/)", rb"(\\)", b"(file)", b"(file:///C:/)", b"(javascript)", b"()", b"(docs/)", b"(http:)",
                     b"(ftp://host/)", b"/Name", b"7"):
            with self.subTest(base=base):
                self.refused(document(catalog=b"/URI<</Base " + base + b">>"), "base address")
        for label, objects in {
            "indirect": {4: b"<</Base 5 0 R>>", 5: b"(/)"},
            "in a stream's dictionary": {4: stream(b"x", b"/Base(file)")},
            "in an array": {4: b"[<</Base(file)>>]"},
        }.items():
            with self.subTest(label):
                self.refused(document(catalog=b"/URI 4 0 R", objects=objects), "base address")

    def test_a_utf_16_link_that_cannot_be_read_as_text_is_still_checked(self):
        for uri in (b"\xfe\xff\xd8\x00file:x", b"\xfe\xff\xd8\x00\x00/\x00/\x00h", b"\xfe\xfffile:", b"\xfe\xff//h"):
            with self.subTest(uri=uri), patch.object(pdf_worker.pikepdf, "String", side_effect=UnicodeDecodeError("x", b"", 0, 1, "x")):
                with self.assertRaises(pdf_worker.Problem):
                    pdf_worker._refuse_link(uri)

    def test_a_link_written_as_a_name_is_read_too(self):
        self.refused(link(b"<</S/URI/URI/file:x>>"), LINKED)
        self.refused(link(b"<</S/URI/URI/#2F#2Fhost>>"), LINKED)

    def test_web_mail_and_relative_links_pass(self):
        for uri in (b"http://example.com/a//b", b"HTTPS://example.com/?q=file:x", b"mailto:someone@example.com",
                    b"tel:+39000", b"page.html", b"/docs/file.pdf", b"../a/b", b"#file:anchor", b"?q=a:b", b"a/b:c", b"MAILTO:a@example.com", b"files/a", b"",
                    b"\xfe\xff" + "https://example.com/città".encode("utf-16-be"),
                    b"\xfe\xff" + "https://example.com/\u011b\u5c71".encode("utf-16-be")):
            with self.subTest(uri=uri):
                self.passed(web_link(uri))
        for base in (b"(https://example.com/)", b"(HTTP://example.com/docs/)"):
            self.passed(document(catalog=b"/URI<</Base" + base + b">>"))


class OrdinaryTests(Base):
    def test_ordinary_files_pass_with_the_same_text_links_and_outlines(self):
        for packed in (False, True):
            with self.subTest(packed=packed):
                data = ordinary(packed)
                self.assertEqual(shown(self.passed(data)), shown(data))

    def test_random_image_bytes_pass(self):
        objects = {n: stream(random.Random(n).randbytes(1024 * 1024) + b"/S% /JS (x) /Launch",
                             b"/Type/XObject/Subtype/Image/Filter/DCTDecode") for n in range(4, 10)}
        refs = b" ".join(b"%d 0 R" % n for n in objects)
        copy, problem = checked(document(catalog=b"/X[" + refs + b"]", objects=objects))
        self.assertIsNone(problem)
        self.assertGreater(len(copy), 6 * 1024 * 1024)

    def test_other_shapes_pass(self):
        for label, data in {
            "broken XMP": document(catalog=b"/Metadata 4 0 R",
                                   objects={4: stream(b"<x:xmpmeta <<", b"/Type/Metadata/Subtype/XML")}),
            "an empty signature field": document(catalog=b"/AcroForm<</Fields[4 0 R]/SigFlags 1>>",
                                                 objects={4: b"<</FT/Sig/T(sign here)>>"}),
            "names in UTF-8": document(catalog=b"/Caf#c3#a9 1"),
            "names that are not UTF-8": document(catalog=b"/Caf#ff 1/X/Caf#ff/Y[/#c4#80/JavaScript#81]"),
        }.items():
            with self.subTest(label):
                self.passed(data)

    def test_many_links_pass(self):
        objects = {n: b"<</Type/Annot/Subtype/Link/A<</S/URI/URI(https://example.com/%d)>>>>" % n
                   for n in range(4, 20_004)}
        self.passed(document(page=b"/Annots[" + b" ".join(b"%d 0 R" % n for n in objects) + b"]", objects=objects))

    def test_the_same_input_gives_the_same_bytes(self):
        self.assertEqual(self.passed(ordinary(True)), self.passed(ordinary(True)))

    def test_validate_still_answers_for_other_callers(self):
        self.assertIsNone(validate("a.pdf", PDF))
        self.assertIn(REFUSED, validate("a.pdf", link(b"<</S/Launch>>")))


def protected(user: str) -> bytes:
    out = io.BytesIO()
    with pikepdf.open(io.BytesIO(PDF)) as pdf:
        pdf.save(out, encryption=pikepdf.Encryption(user=user, owner="owner"))
    return out.getvalue()


class RefusalTests(Base):
    def test_encrypted_files(self):
        for user in ("", "secret"):
            with self.subTest(user=user):
                self.refused(protected(user), "encrypted")

    def test_signed_files(self):
        for value in (b"<</Type/Sig/Filter/Adobe.PPKLite/ByteRange[0 1 2 3]/Contents<00>>>",
                      b"<</ByteRange[0 1 2 3]/Contents<00>>>", b"<</Type/DocTimeStamp>>"):
            for packed in (False, True):
                with self.subTest(value=value, packed=packed):
                    self.refused(document(catalog=b"/AcroForm<</Fields[4 0 R]/SigFlags 3>>", packed=packed,
                                          objects={4: b"<</FT/Sig/T(s)/V 5 0 R>>", 5: value}), "digitally signed")

    def test_damaged_truncated_and_empty_files(self):
        whole = ordinary()
        for label, data in {"truncated": whole[:len(whole) // 2], "no xref": PDF[:PDF.index(b"xref")],
                            "header only": b"%PDF-1.7\n", "garbage": b"%PDF-" + bytes(range(256)) * 20,
                            "no end": whole[:-40]}.items():
            with self.subTest(label):
                self.refused(data, "can't be read")
        self.assertIn("not a PDF", validate("a.pdf", b""))

    def test_an_object_stream_with_crlf_line_ends_passes(self):
        """As Word writes them: "endstream\\r\\n" ends the object stream; it starts nothing."""
        packed = zlib.compress(b"6 0 <</Type/Font>>")
        objects = (b"4 0 obj\r\n<</Type/ObjStm/N 1/First 4/Filter/FlateDecode/Length %d>>\r\nstream\r\n" % len(packed)
                   + packed + b"\r\nendstream\r\nendobj\r\n")
        self.passed(crafted(objects))

    def test_too_deeply_nested_is_refused(self):
        self.refused(document(catalog=b"/X " + b"[" * 200_000 + b"]" * 200_000), "can't be read")


class LimitTests(Base):
    @unittest.skipUnless(sys.platform == "win32" or sys.platform.startswith("linux"), "only the time limit here")
    def test_the_memory_limit_holds(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import pdf_worker\n"
                "if int(sys.argv[2]): pdf_worker.limit_memory(int(sys.argv[2]))\n"
                "try: bytearray(400 << 20); print('allocated')\n"
                "except MemoryError: print('refused')\n")
        for limit, said in ((0, "allocated"), (300 << 20, "refused")):
            with self.subTest(limit=limit):
                run = subprocess.run([sys.executable, "-c", code, str(pdf_check.WORKER.parent), str(limit)],
                                     capture_output=True, text=True, timeout=60)
                self.assertEqual(run.stdout.strip(), said, run.stderr)

    @unittest.skipUnless(sys.platform == "win32" or sys.platform.startswith("linux"), "only the time limit here")
    def test_short_of_memory_refuses_and_never_delivers_a_part(self):
        """The PDF library goes on after an object it had no memory for; that must not pass. The
        limits go from far too little, through about what this file needs, to plenty."""
        objects = {n: b"<</A [" + b"<</A 1>>" * 1000 + b"]>>" for n in range(4, 40)}  # 36,000 small objects
        data = document(catalog=b"/X[" + b" ".join(b"%d 0 R" % n for n in objects) + b"]", objects=objects)
        whole = self.passed(data)
        for megabytes in (20, 30, 34, 37, 40, 512):
            with self.subTest(megabytes=megabytes), patch.object(pdf_check, "MEMORY_LIMIT", megabytes << 20):
                copy, problem = clean_pdf("a.pdf", data)
                answer = f"the worker answered: {problem!r}, a copy of {copy and len(copy)} of {len(whole)} bytes"
                if megabytes <= 30:
                    self.assertIsNone(copy, answer)
                if megabytes == 512:
                    self.assertIsNone(problem, answer)
                if copy is None:  # which refusal depends on where the memory ran out
                    self.assertTrue(problem.startswith("a.pdf "), answer)
                else:
                    self.assertTrue(copy == whole, f"a part was delivered; {answer}")

    def test_an_unexpected_error_for_lack_of_memory_says_so(self):
        self.assertEqual(pdf_worker._unexpected(RuntimeError("bad allocation")), pdf_worker.TOO_MUCH_MEMORY)
        self.assertIn("can't be checked (RuntimeError)", pdf_worker._unexpected(RuntimeError("other")))

    @unittest.skipUnless(sys.platform == "win32" or sys.platform.startswith("linux"), "only the time limit here")
    def test_an_object_stream_that_inflates_too_far(self):
        packed = document(catalog=b"/X(" + b" " * 40_000_000 + b")", packed=True)
        self.assertLess(len(packed), 1024 * 1024)
        with patch.object(pdf_check, "MEMORY_LIMIT", 48 << 20):
            self.refused(packed, check=worker_check)

    def test_big_files_end_in_an_answer(self):
        listed = {n: b"<</A 1>>" for n in range(4, 20_000)}
        self.passed(document(catalog=b"/X[" + b" ".join(b"%d 0 R" % n for n in listed) + b"]", objects=listed),
                    worker_check)
        crowded = document(catalog=b"/X[" + b"<</A 1>>" * 200_000 + b"]", packed=True)
        limit = 64 << 20 if sys.platform == "win32" or sys.platform.startswith("linux") else pdf_check.MEMORY_LIMIT
        with patch.object(pdf_check, "MEMORY_LIMIT", limit):
            copy, problem = clean_pdf("a.pdf", crowded)
        self.assertTrue(copy or problem.startswith("a.pdf "), problem)
        if limit == 64 << 20:
            self.assertIsNone(copy, "200,000 objects fitted in 64 MB")

    def test_the_copy_has_the_size_limit_too(self):
        with patch.object(pdf_check, "BINARY_LIMIT", 100):
            self.refused(PDF, "once rewritten", worker_check)

    def test_too_many_objects(self):
        with patch.object(pdf_check, "MAX_PDF_OBJECTS", 5):
            self.refused(PDF, "too complex", worker_check)


def alive(pid: int) -> bool:
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    running = kernel.WaitForSingleObject(ctypes.c_void_p(handle), 2000) == 0x102  # WAIT_TIMEOUT
    kernel.CloseHandle(ctypes.c_void_p(handle))
    return running


class ProcessTests(Base):
    def worker(self, code: str):
        """Stand ``code`` in for the worker."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        script = Path(folder.name) / "worker.py"
        script.write_text(code, encoding="utf-8")
        patcher = patch.object(pdf_check, "WORKER", script)
        patcher.start()
        self.addCleanup(patcher.stop)
        return script

    def test_a_check_out_of_time_leaves_no_process(self):
        script = self.worker("import os, time\nopen(__file__ + '.pid', 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
        written = Path(f"{script}.pid")
        for seconds in (2, 10, 60):  # longer only if the computer was too busy for the process to start
            with patch.object(pdf_check, "TIMEOUT", seconds):
                self.refused(PDF, "took too long", worker_check)
            if written.is_file() and written.read_text():
                break
        self.assertFalse(alive(int(written.read_text())))

    def test_a_crash_or_noise_is_a_refusal(self):
        for code in ("import os; os._exit(139)", "raise SystemExit(0)", "print('%PDF-'); raise SystemExit(3)",
                     "import sys; print('noise', file=sys.stderr); sys.exit(1)",
                     "import sys; print('[' * 100000, file=sys.stderr); sys.exit(1)",
                     "import sys; sys.stderr.buffer.write(b'\\xff\\xfe'); sys.exit(1)"):
            with self.subTest(code=code):
                self.worker(code)
                self.refused(PDF, "couldn't be checked", worker_check)

    def test_a_check_that_cannot_start_is_a_refusal(self):
        with patch.object(pdf_check.subprocess, "run", side_effect=OSError("no more processes")):
            self.refused(PDF, "couldn't be checked", worker_check)

    def test_the_check_gets_no_keys(self):
        self.worker("import os, sys, json\n"
                    "print(json.dumps({'problem': ' '.join(k for k in os.environ if 'KEY' in k) or 'none'}),"
                    " file=sys.stderr); sys.exit(1)\n")
        with patch.dict(os.environ, {"SOME_API_KEY": "x"}):
            self.assertEqual(clean_pdf("a.pdf", PDF)[1], "a.pdf none")

    def test_a_missing_pdf_library_is_said_so(self):
        self.worker("import sys; sys.modules['pikepdf'] = None\n" + pdf_check.WORKER.read_text(encoding="utf-8"))
        problem = self.refused(PDF, "pikepdf", worker_check)
        self.assertIn("uv sync", problem)
        self.assertNotIn("memory", problem)

    def test_a_start_failure_does_not_show_where_python_is(self):
        with patch.object(pdf_check.sys, "executable", str(Path(tempfile.gettempdir()) / "gone" / "python.exe")):
            problem = self.refused(PDF, "couldn't be checked", worker_check)
        self.assertNotIn("gone", problem)
        with patch.object(pdf_check.subprocess, "run", side_effect=OSError("no C:/secret/place/python.exe")):
            self.assertNotIn("secret", self.refused(PDF, "couldn't be checked", worker_check))

    def test_the_app_does_not_import_the_pdf_library(self):
        code = ("import sys; import deep_agents_demo.features.files.feature\n"
                "print([m for m in sys.modules if m.split('.')[0] == 'pikepdf'])")
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.stdout.strip(), "[]", run.stderr)


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = OutputStore(Path(folder.name))

    def deliver(self, data: bytes, **options):
        return deliver_file(self.store, "alice", "parks", "r.pdf", data, **options)

    def test_the_checked_copy_is_what_is_delivered_after_one_check(self):
        data = ordinary(packed=True)
        with patch.object(pdf_check.subprocess, "run", wraps=subprocess.run) as run:
            delivered = self.deliver(data, key="step-1")
        self.assertEqual(run.call_count, 1)
        kept = self.store.read("alice", "parks", "r.pdf", 1)
        self.assertEqual(kept, clean_pdf("r.pdf", data)[0])
        self.assertNotEqual(kept, data)
        self.assertEqual(delivered.saved.bytes, len(kept))
        self.assertEqual(delivered.details, "1 page")
        self.assertEqual(self.deliver(data, key="step-1").saved.version, 1)  # delivered again, as one

    def test_a_new_version_compares_the_copies(self):
        self.deliver(PDF)
        delivered = self.deliver(ordinary())
        old, new = (self.store.read("alice", "parks", "r.pdf", n) for n in (1, 2))
        self.assertEqual(delivered.saved.version, 2)
        self.assertIn(f"{len(old)} → {len(new)} bytes", delivered.changes)
        self.assertEqual(delivered.saved.bytes, len(new))

    def test_a_refused_file_saves_nothing(self):
        with self.assertRaisesRegex(DeliveryRefused, "^Not sent: r.pdf " + REFUSED):
            self.deliver(link(b"<</S/Launch>>"))
        self.assertEqual(self.store.list("alice", "parks"), [])


if __name__ == "__main__":
    unittest.main()
