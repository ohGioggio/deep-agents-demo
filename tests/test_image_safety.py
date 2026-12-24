"""Images: a decompression bomb, two files with one name, and a rotated photo."""
import io
import struct
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from deep_agents_demo.features.images.uploads import MAX_SIDE, ImageError, Uploads, load_image
from deep_agents_demo.ui.cli.session import ChatSession


class ImageSafetyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def image(self, name, size, color="red", kind="PNG", orientation=None, mode="RGB"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        options = {}
        if orientation:
            exif = Image.Exif()
            exif[0x0112] = orientation
            options["exif"] = exif
        Image.new(mode, size, color).save(path, kind, **options)
        return path

    def test_a_decompression_bomb_is_an_image_error(self):
        bomb = self.image("bomb.png", (20000, 10000), 0, mode="1")   # over Pillow's error limit
        large = self.image("large.png", (10000, 9500), 0, mode="1")  # over its warning limit
        for path in (bomb, large):
            with self.subTest(path=path.name), self.assertRaisesRegex(ImageError, "too many pixels"):
                load_image(path)
        said = []
        session = ChatSession(chats=None, current="c", say=said.append, uploads=Uploads(self.root / "ws", "alice"))
        session.handle(f"/image {bomb}")
        self.assertTrue(said[-1].startswith("Not attached"), said)

    def test_same_named_images_in_one_second_both_survive(self):
        red, blue, green = (self.image(f"{c}/plot.png", (20, 20), c) for c in ("red", "blue", "green"))
        uploads = Uploads(self.root / "ws", "alice")
        with patch.object(time, "strftime", return_value="20261224-120000"):
            attached = [uploads.attach(path) for path in (red, blue, green)]
        self.assertEqual(len({a.path for a in attached}), 3)
        self.assertEqual(attached[0].path, "/uploads/alice/20261224-120000-plot.png")
        for a in attached:
            self.assertEqual((self.root / "ws" / a.path.lstrip("/")).read_bytes(), a.data)

    def test_a_scaled_photo_stands_upright(self):
        for kind in ("JPEG", "PNG"):
            with self.subTest(kind=kind):
                photo = self.image(f"photo.{kind.lower()}", (3000, 2000), kind=kind, orientation=6)
                data, _, size = load_image(photo)
                self.assertEqual(size, (1045, MAX_SIDE))
                with Image.open(io.BytesIO(data)) as saved:
                    self.assertEqual(saved.size, size)
                    self.assertEqual(saved.getexif().get(0x0112, 1), 1)

    def test_normal_images_are_as_before(self):
        small = self.image("small.jpg", (300, 200), kind="JPEG", orientation=6)
        data, mime, size = load_image(small)
        self.assertEqual((data, mime, size), (small.read_bytes(), "image/jpeg", (300, 200)))
        _, _, size = load_image(self.image("wide.png", (3000, 2000)))
        self.assertEqual(size, (MAX_SIDE, 1045))



class UnreadableImageTests(unittest.TestCase):
    """Whatever Pillow raises for a file it can't read, the chat gets an ImageError."""

    def test_a_huge_text_or_colour_profile_chunk_is_an_image_error(self):
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        huge = zlib.compress(b"x" * (80 * 1024 * 1024))
        with tempfile.TemporaryDirectory() as root:
            plain = io.BytesIO()
            Image.new("RGB", (4, 4)).save(plain, "PNG")
            png = plain.getvalue()
            for kind in (b"zTXt", b"iCCP"):
                path = Path(root) / f"{kind.decode()}.png"
                path.write_bytes(png[:33] + chunk(kind, b"k\x00\x00" + huge) + png[33:])
                with self.subTest(kind=kind), self.assertRaisesRegex(ImageError, "could not be read"):
                    load_image(path)

if __name__ == "__main__":
    unittest.main()
