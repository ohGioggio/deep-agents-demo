"""The voice files: where they come from, getting them once, and reading them back checked."""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from deep_agents_demo.features.voice import VoiceError

SETUP = "uv run deep-agents-demo --setup-voice"


class VoiceFile(NamedTuple):
    name: str
    url: str       # of one exact version: the checksum below is of that one
    size: int
    sha256: str
    unpacked: int  # the size once unpacked (its own size when it isn't packed)


_MODELS = ("https://huggingface.co/TelegramMessenger/TinyASR/resolve/"
           "688bb321efd4609a4ff1378647faba0a6ce4e48e/models/")
FILES = (  # the program, the voice detector, the English-Spanish-Italian-Portuguese pack
    VoiceFile("tinyasr.wasm", "https://raw.githubusercontent.com/dkaraush/tinyasr/"
              "39021c5372df3d311c9968583c60331e03ab097b/web/tinyasr.wasm", 885_977,
              "feaf674f85b66ff80243397f3c10f103d5eef92ffae277490601ea45af2eb0e7", 885_977),
    VoiceFile("silero_vad.onnx.gz", _MODELS + "silero_vad.onnx.gz", 1_936_861,
              "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13", 2_204_103),
    VoiceFile("en-es-it-pt.tzf.gz", _MODELS + "en-es-it-pt.tzf.gz", 32_201_841,
              "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20", 36_923_569),
)


def missing(folder: Path, files=FILES, check: bool = False) -> list[VoiceFile]:
    """The files that aren't there, or not whole: by their size, or with ``check`` by their content."""
    def there(file: VoiceFile) -> bool:
        try:
            path = folder / file.name
            return path.stat().st_size == file.size and (
                not check or hashlib.sha256(path.read_bytes()).hexdigest() == file.sha256)
        except OSError:
            return False
    return [file for file in files if not there(file)]


def read(folder: Path, files=FILES) -> list[bytes]:
    """Each file's content, checked and unpacked."""
    found = []
    for file in files:
        try:
            content = (folder / file.name).read_bytes()
        except OSError:
            content = b""
        if hashlib.sha256(content).hexdigest() != file.sha256:
            raise VoiceError(f"a voice file is missing or damaged: run {SETUP}")
        found.append(_unpacked(file, content))
    return found


def _unpacked(file: VoiceFile, content: bytes) -> bytes:
    if not file.name.endswith(".gz"):
        return content
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as packed:
            data = packed.read(file.unpacked + 1)  # never more than it should be
    except (OSError, EOFError, zlib.error):
        data = b""
    if len(data) != file.unpacked:
        raise VoiceError(f"the voice file {file.name} can't be unpacked")
    return data


def _https_only(request) -> None:
    if request.url.scheme != "https":  # also where a redirect leads
        raise VoiceError("a voice file's address led to one without https: nothing was saved")


def fetch(folder: Path, client: Any = None, files=FILES, said: Callable[[str], None] = lambda message: None) -> None:
    """Download what is missing. A file gets its name only once it is whole and checked."""
    import httpx  # here: it is slow to import

    wanted = missing(folder, files, check=True)
    hooks = {"request": [_https_only]}
    with client or httpx.Client(follow_redirects=True, timeout=30) as http:
        http.event_hooks = hooks
        for file in wanted:
            part = folder / f"{file.name}.part"
            try:
                folder.mkdir(parents=True, exist_ok=True)
                _get(http, file, part)
                _unpacked(file, part.read_bytes())
                os.replace(part, folder / file.name)
            except httpx.HTTPError as error:
                raise VoiceError(f"{file.name} could not be downloaded ({type(error).__name__}); "
                                 "what is complete is kept, so run it again") from None
            except OSError as error:
                raise VoiceError(f"{file.name} could not be saved: {error.strerror or error}") from None
            finally:
                try:
                    part.unlink(missing_ok=True)
                except OSError:
                    pass
            said(f"{file.name} is ready")


def _get(http: Any, file: VoiceFile, part: Path) -> None:
    digest, size = hashlib.sha256(), 0
    # "identity": a .gz file must arrive as it is, not unpacked on the way
    with http.stream("GET", file.url, headers={"Accept-Encoding": "identity"}) as answer:
        answer.raise_for_status()
        with open(part, "wb") as out:
            for piece in answer.iter_raw():
                size += len(piece)
                if size > file.size:
                    break
                digest.update(piece)
                out.write(piece)
    if size != file.size or digest.hexdigest() != file.sha256:
        raise VoiceError(f"{file.name} is not the file this version expects: nothing of it was kept")
