"""Images in the chat: PNG and JPG files you attach, and images the agent renders.

- **Attaching.** A PNG or JPG path in your message (quoted if it has spaces), or
  ``/image PATH`` before the message, attaches the file. It is checked by its
  contents (not its name), limited in size, scaled down if large, saved under
  ``uploads/<user>/`` in the workspace and sent with the message.
- **Checking its own work.** Deep Agents' ``read_file`` returns images to the
  model, so the agent is told to open every image it creates and fix it if it
  looks wrong (unreadable labels, empty plots, cut-off parts).
- **Keeping context small.** ``ImageWindow`` sends only the most recent images to
  the model; older ones become a short note with their path, to read again.
"""
import base64
import io
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from deep_agents_demo.core.media import SIGNATURES, sniff  # noqa: F401  (part of this module's API)
from deep_agents_demo.persistence.files import user_folder

MAX_BYTES = 20 * 1024 * 1024   # larger files are refused
MAX_SIDE = 1568                # longer sides are scaled down to this (pixels)
KEEP_IMAGES = 3                # messages whose images still reach the model
EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg"}
IMAGE_EXTENSIONS = ("png", "jpg", "jpeg")
# Paths written in a message that are attached as files (images among them).
FILE_EXTENSIONS = ("pdf", "docx", "xlsx", "pptx", "doc", "xls", "ppt", "rtf", "odt", "ods", "odp",
                   "csv", "tsv", "txt", "md", "json", "html", *IMAGE_EXTENSIONS)


def _path_pattern(extensions) -> "re.Pattern":
    ext = "|".join(extensions).replace("jpeg", "jpe?g").replace("|jpg", "")
    # An unquoted path is only tried where a run of characters starts: trying it again at every
    # character of a long paste takes quadratic time.
    return re.compile(rf"\"([^\"]+\.(?:{ext}))\"|'([^']+\.(?:{ext}))'|(?<![^\s\"'])([^\s\"']+\.(?:{ext}))\b",
                      re.IGNORECASE)


_PATH = _path_pattern(IMAGE_EXTENSIONS)
_FILE_PATH = _path_pattern(FILE_EXTENSIONS)


class ImageError(ValueError):
    """A file that can't be attached, with a reason the user can act on."""




def load_image(path: Path) -> tuple[bytes, str, tuple[int, int]]:
    """(bytes, mime type, (width, height)) of a PNG or JPG, scaled down if large."""
    path = Path(path)
    if not os.path.isfile(path):  # Path.is_file() raises for a name too long for the disk
        raise ImageError(f"no file at {path}")
    if path.stat().st_size > MAX_BYTES:
        raise ImageError(f"{path.name} is larger than {MAX_BYTES // (1024 * 1024)} MB")
    data = path.read_bytes()
    mime = sniff(data)
    if mime is None:
        raise ImageError(f"{path.name} is not a PNG or JPG image")
    from PIL import Image
    too_big = f"{path.name} has too many pixels to open safely"
    try:
        with Image.open(io.BytesIO(data)) as image:
            # The header gives the size: refuse before decoding, which is what takes the memory.
            if Image.MAX_IMAGE_PIXELS and image.width * image.height > Image.MAX_IMAGE_PIXELS:
                raise ImageError(f"{too_big} ({image.width}x{image.height})")
            image.load()
            size = image.size
            if max(size) <= MAX_SIDE:
                return data, mime, size
            image = _upright(image)  # the scaled copy loses the EXIF note that rotates it
            image.thumbnail((MAX_SIDE, MAX_SIDE))
            out = io.BytesIO()
            if mime == "image/png":
                image.save(out, "PNG", optimize=True)
            else:
                image.convert("RGB").save(out, "JPEG", quality=85)
            return out.getvalue(), mime, image.size
    except Image.DecompressionBombError:  # neither an OSError nor a ValueError
        raise ImageError(too_big) from None
    except ImageError:
        raise
    except Exception as error:  # OSError, ValueError (a huge text chunk), SyntaxError... all mean unreadable
        raise ImageError(f"{path.name} could not be read as an image ({error})") from None


def _upright(image):
    """``image`` rotated as its EXIF orientation says; as it is when the EXIF can't be read."""
    from PIL import ImageOps
    try:
        return ImageOps.exif_transpose(image)
    except Exception:  # damaged EXIF: several error types, none worth refusing the image for
        return image


@dataclass(frozen=True)
class Attachment:
    path: str            # where the agent finds it, e.g. /uploads/alice/20261111-120000-plot.png
    mime: str
    data: bytes
    size: tuple          # (width, height) after any scaling
    name: str            # the original file name

    def block(self) -> dict:
        return {"type": "image", "base64": base64.b64encode(self.data).decode(), "mime_type": self.mime}

    def describe(self) -> str:
        return f"{self.name} ({self.size[0]}x{self.size[1]}, {len(self.data) // 1024} KB)"


class Uploads:
    """Saves attached images to ``<workspace>/uploads/<user>/``, readable by the agent."""

    def __init__(self, workspace: Path, user: str, prefix: str = ""):
        folder = user_folder(user)
        self.folder = Path(workspace) / "uploads" / folder
        self.virtual = f"{prefix}/uploads/{folder}/"

    def attach(self, path) -> Attachment:
        data, mime, size = load_image(Path(path))
        stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(path).stem)[:60] or "image"
        stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}"
        self.folder.mkdir(parents=True, exist_ok=True)
        name, number = f"{stem}{EXTENSIONS[mime]}", 1
        while True:  # "x": never over another image with this name from the same second
            try:
                with open(self.folder / name, "xb") as out:
                    out.write(data)
                return Attachment(self.virtual + name, mime, data, size, Path(path).name)
            except FileExistsError:
                number += 1
                name = f"{stem}-{number}{EXTENSIONS[mime]}"


def _is_bare_name(candidate: str) -> bool:
    """A name with no folder part: no separator and no drive letter ("C:")."""
    return not re.search(r"[/\\]|^[A-Za-z]:", candidate)


def image_paths(text: str) -> list[str]:
    """PNG/JPG paths written in a message that exist on this machine, in order."""
    return _existing(_PATH, text, bare_extensions=IMAGE_EXTENSIONS)


def file_paths(text: str) -> list[str]:
    """Paths of attachable files (``FILE_EXTENSIONS``) written in a message that exist here, in order.
    A bare name (``README.md``) counts only for an image, so ordinary words in a message don't attach
    files; any other file must be written as a path (``./README.md``) or quoted. A URL never counts."""
    return _existing(_FILE_PATH, text, bare_extensions=IMAGE_EXTENSIONS)


def _existing(pattern, text: str, bare_extensions) -> list[str]:
    found = []
    for match in pattern.finditer(text or ""):
        quoted = match.group(1) or match.group(2)
        candidate = quoted or match.group(3).lstrip("([{<")
        if "://" in candidate:
            continue
        if not quoted and _is_bare_name(candidate) and candidate.rsplit(".", 1)[-1].lower() not in bare_extensions:
            continue
        if os.path.isfile(candidate) and candidate not in found:
            found.append(candidate)
    return found


def message_content(text: str, attachments=(), notes=()) -> str | list:
    """A user message: plain text, or text naming the attachments (``notes``: one line per attached
    file) plus the images."""
    if not attachments and not notes:
        return text
    lines = [f"[Attached image: {a.path}]" for a in attachments] + list(notes)
    body = f"{text}\n\n" + "\n".join(lines)
    if not attachments:
        return body.strip()
    return [{"type": "text", "text": body.strip()}, *(a.block() for a in attachments)]


