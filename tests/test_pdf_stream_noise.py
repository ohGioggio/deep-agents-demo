"""Random bytes in a PDF's image streams are not actions; disguised actions still are."""
import random
import re
import time
import unittest
import zlib
from unittest.mock import patch

from support.documents import PDF

from deep_agents_demo.features.files import pdf_check
from deep_agents_demo.features.files.validate import validate

REFUSED = "scripts, launch or remote actions"


def image(data: bytes) -> bytes:
    return (b"5 0 obj<</Subtype/Image/Filter/DCTDecode/Length %d>>stream\n" % len(data) + data
            + b"\nendstream endobj\n")


def pdf(body: bytes) -> bytes:
    return PDF.replace(b"%%EOF", body + b"%%EOF")


def hidden(value: bytes) -> bytes:
    """An object inside a stream: a front-to-back read sees data, the xref can reach it."""
    return pdf(b"5 0 obj<</Length 9>>stream\n6 0 obj<<" + value + b">>endobj\nendstream endobj\n")


class NoiseTests(unittest.TestCase):
    def test_bytes_that_only_look_like_the_start_of_an_action_pass(self):
        for data in (b"\x9c\x01/S%\x88\xfe\x02" * 3, b"/S%", b"/S %\x00\x01\nbinary /JavaScript",
                     b"/S%x\n\x91\x92", b"/S%a\n/Span", b"/S%a\n12 0 Q", b"/S%a\n/JavaScripts",
                     b"/S%a\r%b\r\n/URI"):
            with self.subTest(data=data):
                self.assertIsNone(validate("a.pdf", pdf(image(data))))

    def test_random_image_streams_pass(self):
        for seed in range(20, 40):  # 20 MB in all; before the fix, seeds 20, 21 and 24 were refused
            data = random.Random(seed).randbytes(1024 * 1024)
            with self.subTest(seed=seed):
                self.assertIsNone(validate("a.pdf", pdf(image(data))))


# The patterns as they were at 27e199a. Whatever that check refused is still refused, with one
# exception: its "%" branch ("/S", spaces, "%") matching by itself.
OLD_WS = rb"[\x00\t\n\f\r ]"
OLD_NAME_END = rb"(?![^\x00\t\n\f\r /<>\[\]()%{}])"
OLD_REFERENCE = rb"\d++" + OLD_WS + rb"++\d++" + OLD_WS + rb"++R"
OLD_TOKEN = (rb"%[^\r\n]*|<<|>>|<[^<>]*>|/[^\x00\t\n\f\r /<>\[\]()%{}]*|\(|[\[\]]|"
             rb"(?<![A-Za-z])(?:obj|stream)(?![A-Za-z])")
OLD_OBJECT_STREAM = rb"/(?:ObjStm|First)" + OLD_NAME_END
OLD_PLAIN_FLATE = (rb"/Filter" + OLD_WS + rb"*+(?:/FlateDecode" + OLD_NAME_END + rb"|\[" + OLD_WS
                   + rb"*+/FlateDecode" + OLD_WS + rb"*+\])")


def old_action(percent: bytes) -> bytes:
    return (rb"/S" + OLD_WS + rb"*+(?:/(?:" + b"|".join(sorted(pdf_check.PDF_ACTIONS)) + rb")" + OLD_NAME_END
            + percent + rb"|" + OLD_REFERENCE + rb")"
            rb"|/JS" + OLD_WS + rb"*+(?:[(<]|" + OLD_REFERENCE + rb")|/XFA" + OLD_NAME_END)


def object_stream(content: bytes, head: bytes = b"/Type/ObjStm/Filter/FlateDecode") -> bytes:
    return pdf(b"4 0 obj<<" + head + b">>stream\n" + zlib.compress(content) + b"\nendstream endobj\n")


class NothingRefusedBeforeIsAcceptedTests(unittest.TestCase):
    BITS = (b"\x80", b"\xff", b"%", b" ", b"\n", b"\r", b"\x00", b"obj", b"endobj ", b"stream", b"endstream",
            b"stream\n", b"/Filter", b"/FlateDecode", b"/ObjStm", b"/First", b"/Type", b"/DecodeParms", b"/S",
            b"/#53", b"/JS", b"/XFA", b"/JavaScript", b"/Launch", b"/Java#53cript", b"/URI", b"/A", b"#80", b"#20",
            b"3", b"0", b"R", b"<<", b">>", b"[", b"]", b"(", b")", b"x")

    def old_check(self):
        """The check as it was, without its "%" branch: the old patterns, and nothing added."""
        never = re.compile(rb"(?!)")
        return patch.multiple(
            pdf_check, _PDF_TOKEN=re.compile(OLD_TOKEN), _PDF_OBJECT_STREAM=re.compile(OLD_OBJECT_STREAM),
            _PDF_PLAIN_FLATE=re.compile(OLD_PLAIN_FLATE), _PDF_ACTION_RAW=re.compile(old_action(b"")),
            _PDF_ACTION_LOOSE=never, _action_after_comment=lambda data: None)

    def test_the_old_patterns_are_unchanged(self):
        for name, expected in [("_WS", OLD_WS), ("_NAME_END", OLD_NAME_END), ("_REFERENCE", OLD_REFERENCE)]:
            self.assertEqual(getattr(pdf_check, name), expected, name)
        for name, expected in [("_PDF_TOKEN", OLD_TOKEN), ("_PDF_OBJECT_STREAM", OLD_OBJECT_STREAM),
                               ("_PDF_PLAIN_FLATE", OLD_PLAIN_FLATE), ("_PDF_ACTION_RAW", old_action(b""))]:
            self.assertEqual(getattr(pdf_check, name).pattern, expected, name)

    def test_random_token_soups(self):
        r = random.Random(1)
        soups = [b"".join(r.choice(self.BITS) for _ in range(r.randint(1, 14))) for _ in range(6000)]
        files = [make(soup) for soup in soups for make in (
            lambda s: pdf(b"1 0 obj<<" + s + b">>endobj\n"),
            lambda s: object_stream(b"6 0 <<" + s + b">>"),
            lambda s: object_stream(b"6 0 <</S/Launch>>", b"/Type/ObjStm" + s + b"/Filter/FlateDecode"),
            lambda s: object_stream(b"6 0 <</S/Launch>>", b"/Type/ObjStm/Filter/FlateDecode" + s))]
        with self.old_check():
            refused = [data for data in files if validate("a.pdf", data)]
        self.assertTrue(1000 < len(refused) < len(files) - 1000, len(refused))  # both kinds are tried
        for data in refused:
            self.assertIsNotNone(validate("a.pdf", data), data)


class DisguiseTests(unittest.TestCase):
    def test_keywords_after_those_bytes_in_an_object_stream(self):
        padding = b"/Pad(" + b"x" * 1100 + b")"
        for space in (b"\x80", b"\xff"):
            for head in (b"/Type/ObjStm/N 1/First 4/Filter/FlateDecode" + space + b"obj",
                         b"/A/B" + space + b"stream /Type/ObjStm/N 1/First 4/Filter/FlateDecode" + padding):
                with self.subTest(head=head[:40]):
                    self.assertIsNotNone(validate("a.pdf", object_stream(b"6 0 <</S/Launch>>", head)))

    def test_raw_non_ascii_names_pass(self):
        for name in (b"/\xc4\x80", b"/Caf\xff", b"/JavaScript\x81"):
            with self.subTest(name=name):
                self.assertIsNone(validate("a.pdf", pdf(b"1 0 obj<</S " + name + b">>endobj\n")))
    ACTIONS = (b"/JavaScript", b"/JS", b"/Launch", b"/GoToR", b"/GoToE", b"/SubmitForm", b"/ImportData",
               b"/Rendition", b"/XFA", b"/Java#53cript", b"/#4c#61unch")
    REFERENCES = (b"3 0 R", b"12\n0\nR", b"3%x\n0 R", b"3 0%x\r%y\n R", b"+3 0 R", b"3%%x\n%y\n0%z\nR", b"3. 0 R", b"03 00 R")
    COMMENTS = (b"/S%c\n", b"/S%\n", b"/S %c\r", b"/S\x00%c\r\n", b"/S\n%a\n%b\n \t", b"/S%%%%\n",
                b"/S%/S%\n%/URI\n", b"/S%" + b"z" * 5000 + b"\n", b"/S%c#0Ax\n", b"/S%c#0D\n", b"/#53%c\n",
                b"/#53#20%c\n", b"/S#20%c\n", b"/S%#0A\n")

    def test_a_comment_between_s_and_its_value_hides_nothing(self):
        for comment in self.COMMENTS:
            for value in (*self.ACTIONS, *self.REFERENCES):
                for make in (lambda v: pdf(b"1 0 obj<<" + v + b">>endobj\n"), hidden):
                    with self.subTest(comment=comment[:20], value=value):
                        self.assertIn(REFUSED, validate("a.pdf", make(comment + value)) or "")

    def assert_refused_plain_and_hidden(self, value):
        for make in (lambda v: pdf(b"1 0 obj<<" + v + b"/F(calc.exe)>>endobj\n"), hidden):
            with self.subTest(value=value):
                self.assertIn(REFUSED, validate("a.pdf", make(value)) or "")

    def test_bytes_that_pdfium_reads_as_spaces_hide_nothing(self):
        for space in (b"\x80", b"\xff"):
            for value in (b"/Launch", b"/GoToR"):
                for form in (b"/S%c\n" + value + space, b"/S%c\n" + space + value, b"/S%c" + b"\n" + space + value,
                             b"/S" + space + b"%c\n" + value, b"/S" + value + space, b"/S " + value + space,
                             b"/S " + space + value, b"/S" + space + value):
                    self.assert_refused_plain_and_hidden(form)
            for form in (b"/S/JavaScript" + space, b"/JS" + space + b"(x)", b"/XFA" + space,
                         b"/S" + space + b"3 0 R", b"/S%c\n3" + space + b"0" + space + b"R"):
                self.assert_refused_plain_and_hidden(form)

    def test_an_escaped_name_before_those_bytes_hides_nothing(self):
        self.assert_refused_plain_and_hidden(b"/S/L#61unch\x80")

    def test_no_gap_is_needed_before_r_after_a_comment(self):
        for value in (b"3 0R", b"3%x\n0R"):
            self.assert_refused_plain_and_hidden(b"/S%c\n" + value)

    def test_a_second_s_inside_the_value_is_still_looked_at(self):
        self.assert_refused_plain_and_hidden(b"/S%x\n1 /S%y\n/Launch")

    def test_in_an_object_stream(self):
        for value in (b"/S%c\n/Launch", b"/S%c#0Ax\n/Java#53cript"):
            body = zlib.compress(b"6 0 <<" + value + b">>")
            stream = b"4 0 obj<</Type/ObjStm/Filter/FlateDecode>>stream\n" + body + b"\nendstream endobj\n"
            self.assertIn(REFUSED, validate("a.pdf", pdf(stream)))

    def test_hostile_comments_are_checked_quickly(self):
        for data in (b"/S%" * 300_000, b"/S%\n" * 200_000, b"/S%\n%" * 200_000, b"%/S%\n" * 200_000,
                     b"/S%\n1%\n" * 100_000, b"/S%\n1 %/S%\n2%\n" * 100_000, b"/#53%\r" * 200_000,
                     b"/S%\n1" + b"%\n" * 400_000 + b"/S%\n" * 1000,
                     b"/S%\n" + b"9" * 500_000 + b"%\n" + b"/S%\n" + b"1 " * 200_000,
                     b"/S " + b"% \n" * 300_000):
            with self.subTest(data=data[:12]):
                started = time.thread_time()  # CPU time: a busy machine doesn't count
                validate("a.pdf", b"%PDF-1.4\n%" + data)
                validate("a.pdf", b"%PDF-1.4\n1 0 obj<</Length 9>>stream\n" + data + b"\nendstream")
                self.assertLess(time.thread_time() - started, 10)  # a quadratic search takes minutes


if __name__ == "__main__":
    unittest.main()
