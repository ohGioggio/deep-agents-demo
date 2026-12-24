"""A long unbroken paste must not freeze the chat: the path search is linear."""
import tempfile
import time
import unittest
from pathlib import Path

from deep_agents_demo.features.images.uploads import file_paths, image_paths


class LongPasteTests(unittest.TestCase):
    def test_long_unbroken_text_is_searched_quickly(self):
        for text in ("a" * 200_000, "a." * 100_000, 'a"' * 100_000, "a'" * 100_000, '"' + "a" * 200_000,
                     "a/" * 100_000, "a.png" * 40_000):
            with self.subTest(text=text[:8]):
                started = time.monotonic()
                image_paths(text)
                file_paths(text)
                self.assertLess(time.monotonic() - started, 1)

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
