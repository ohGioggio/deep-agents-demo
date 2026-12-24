"""A long unbroken paste must not freeze the chat: the path search is linear."""
import errno
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from deep_agents_demo.features.attachments.service import AttachError, Attachments
from deep_agents_demo.features.images.uploads import ImageError, file_paths, image_paths, load_image


class LongPasteTests(unittest.TestCase):
    def test_long_unbroken_text_is_searched_quickly(self):
        for text in ("a" * 200_000, "a." * 100_000, 'a"' * 100_000, "a'" * 100_000, '"' + "a" * 200_000,
                     "a/" * 100_000, "a.png" * 40_000):
            with self.subTest(text=text[:8]):
                started = time.monotonic()
                image_paths(text)
                file_paths(text)
                self.assertLess(time.monotonic() - started, 1)

    def test_a_name_too_long_for_the_disk_is_no_file(self):
        name = "a" * 5_000 + ".png"  # Linux refuses to look it up; that must read as "no such file"
        with mock.patch.object(Path, "is_file", side_effect=OSError(errno.ENAMETOOLONG, "File name too long")):
            self.assertEqual((image_paths(name), file_paths(f'"{name}"')), ([], []))
            with self.assertRaisesRegex(ImageError, "no file at"):
                load_image(Path(name))
            service = mock.Mock(settings=mock.Mock(max_mb=1))
            with self.assertRaisesRegex(AttachError, "no file at"):
                Attachments.attach(service, name)

    def test_the_same_paths_are_found(self):
        with tempfile.TemporaryDirectory() as root:
            plain, spaced = Path(root) / "plot.png", Path(root) / "my plot.png"
            doc = Path(root) / "notes.md"
            for path in (plain, spaced, doc):
                path.write_bytes(b"x")
            p, s, d = str(plain), str(spaced), str(doc)
            posix = plain.as_posix()
            for text, found in [
                    (p, [p]), (f"look at {p} please", [p]), (f'see "{s}" now', [s]), (f"see '{s}' now", [s]),
                    (f"(see {p}).", [p]), (f"it's in {p}", [p]), (f'x"{p}', [p]), (f'"{s}"{p}', [s, p]),
                    (f"first\n{posix}\tand {d}", [posix, d]), (f"{p}, {p}.", [p]),
                    (f"https://example.com/plot.png then {p}", [p])]:
                with self.subTest(text=text):
                    self.assertEqual(file_paths(text), found)


if __name__ == "__main__":
    unittest.main()
