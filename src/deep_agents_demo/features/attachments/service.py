"""Attach a file to the current chat: check it, upload it into the chat's folder, convert
Office, PDF and HTML files to Markdown, record it, and make the note for the message.
Office files are converted by AnyDoc; PDF and HTML by MarkItDown (AnyDoc misreads some PDFs
and can't read HTML).

Three places a chat's files can live (``mode``):

- ``sandbox``: the chat's own jailed folder; the conversion runs in the jail.
- ``shared``: a sandbox without per-chat isolation; files go under ``uploads/<user>/<chat>/``.
- ``local``: no sandbox; the chat's local folder (``/chat-files/``), converted by a local process.

The kind of a file comes from its contents, never its name: a renamed executable is stored
as ``binary`` and never handed to a converter.
"""
import base64
import functools
import hashlib
import importlib.util
import io
import os
import re
import shlex
import struct
import subprocess
import sys
import unicodedata
import zipfile
import zlib
from pathlib import Path

from deep_agents_demo.core.media import sniff
from deep_agents_demo.core.results import format_size
from deep_agents_demo.core.sandbox_unavailable import unreachable_reason

OFFICE = ("doc", "docx", "xls", "xlsx", "ppt", "pptx", "rtf", "odt", "ods", "odp")
CONVERTED = ("pdf", "html", *OFFICE)
TEXT_KINDS = {".csv": "csv", ".tsv": "tsv", ".txt": "txt", ".md": "md", ".json": "json", ".html": "html"}
MAX_NAME = 100
MB = 1024 * 1024
MARKITDOWN_VERSION = "0.1.9"  # pinned the same in pyproject.toml (the ``attach`` extra)
NEEDS_EXTRA = "local conversion needs the attach extra: uv sync --extra attach"
# uv itself must trust nothing in the chat folder: no ``.venv`` there, no project, no uv settings
UV_RUN = "uv run --isolated --no-project --no-config"
# Run inside the chat folder: the paths are relative to it, and quoted. ``-x`` is the sniffed kind.
COMMAND = (UV_RUN + ' --with "markitdown[pdf]==' + MARKITDOWN_VERSION + '" '
           "markitdown {source} -x {extension} -o {target}")
ANYDOC_VERSION = "0.2.5"  # pinned the same in pyproject.toml
ANYDOC_NAMES = {"xls": "xlsx"}  # AnyDoc reads old and new Excel files under one name
REASON = "anydoc: "  # marks our line among whatever else the process prints
# uv's own progress lines, which say nothing about why a conversion failed
UV_LINE = re.compile(r"(Downloading|Downloaded|Installed|Resolved|Prepared|Audited|Uninstalled|Using|Building|Built) "
                     r"| [+~-] ")
# Run as ``python -I -c`` with: source, kind, target. -I keeps the chat folder's own files from being imported.
# AnyDoc's hosted OCR sends the file to another company:
# it is only used when asked for (``ocr=``), which this never does.
ANYDOC_SCRIPT = """
import sys
try:
    import anydoc
    source, kind, target = sys.argv[1:]
    with open(source, "rb") as file:
        text = anydoc.to_markdown_bytes(file.read(), kind)
    with open(target, "w", encoding="utf-8", errors="replace", newline="") as file:
        file.write(text)
except BaseException as error:  # a crash inside AnyDoc's compiled code is not an Exception
    damaged = "the file is damaged or not a valid document"
    reasons = {"EncryptedError": "it is password-protected", "MalformedError": damaged, "MissingPartError": damaged,
               "UnsupportedError": "this format or version is not supported",
               "ResourceLimitError": "it is too large or complex to convert"}
    sys.exit("anydoc: " + reasons.get(type(error).__name__, "the file could not be converted"))
"""
ANYDOC_CODE = f"exec({ANYDOC_SCRIPT!r})"  # one line, for a command in the sandbox
ANYDOC_COMMAND = (f'{UV_RUN} --with "firecrawl-anydoc=={ANYDOC_VERSION}" python -I -c '
                  "{code} {source} {kind} {target}")
LOCAL_ENV = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG", "LC_ALL", "HOME", "USERPROFILE")
OUTPUT_CAP = 64 * 1024  # bytes of a converter's output kept for the reason
NAME_SHOWN = 80  # characters of the original name shown to the model
EXISTS = 17  # exit code of "this path is already there"
PART = re.compile(r"[.]part-", re.IGNORECASE)
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # the container of the old Office files
OLE_STREAMS = (("WordDocument", "doc"), ("Workbook", "xls"), ("Book", "xls"), ("PowerPoint Document", "ppt"))
OLE_LAST = 0xFFFFFFFA  # sector numbers from here on mean "no sector"
ODF_KINDS = {b"application/vnd.oasis.opendocument." + name: kind for name, kind in
             ((b"text", "odt"), (b"spreadsheet", "ods"), (b"presentation", "odp"))}


class AttachError(ValueError):
    """A file that can't be attached, with a reason the user can act on."""


def _ole_names(data: bytes) -> set[str]:
    """The names at the top level of an OLE file; none when it can't be read. Only the top level
    says what the file is: an e-mail or a document can carry another document in a folder of its own."""
    try:
        size = 1 << struct.unpack_from("<H", data, 30)[0]
        if size not in (512, 4096):
            return set()
        per_sector = size // 4

        def sector(number):
            return struct.unpack_from(f"<{per_sector}I", data, (number + 1) * size)

        tables = list(struct.unpack_from("<109I", data, 76))  # where the allocation table is
        more = struct.unpack_from("<I", data, 68)[0]
        while more < OLE_LAST and len(tables) <= len(data) // size + 109:
            *found, more = sector(more)
            tables += found
        entries, number = [], struct.unpack_from("<I", data, 48)[0]
        seen: set[int] = set()
        while number < OLE_LAST and number not in seen and len(seen) < 4096:
            seen.add(number)
            start = (number + 1) * size
            entries += [data[at:at + 128] for at in range(start, start + size, 128)]
            number = sector(tables[number // per_sector])[number % per_sector]
        names, waiting, visited = set(), [struct.unpack_from("<I", entries[0], 76)[0]], set()
        while waiting:  # the root's children are a tree, linked left and right
            index = waiting.pop()
            if index >= len(entries) or index in visited:
                continue
            visited.add(index)
            length = struct.unpack_from("<H", entries[index], 64)[0]
            names.add(entries[index][:max(min(length, 64) - 2, 0)].decode("utf-16-le", "replace"))
            waiting += struct.unpack_from("<II", entries[index], 68)
        return names
    except (struct.error, IndexError):
        return set()


def _is_locked(data: bytes) -> bool:
    """A password-protected .docx, .xlsx or .pptx: an OLE file holding the encrypted whole."""
    return data.startswith(OLE_MAGIC) and "EncryptedPackage" in _ole_names(data)


def _odf_kind(archive: zipfile.ZipFile) -> str | None:
    """odt, ods or odp from the ZIP's ``mimetype`` entry; only a little of it is ever unpacked."""
    try:
        entry = archive.getinfo("mimetype")
        # only these two can be read a piece at a time
        if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) or entry.file_size > 100:
            return None
        with archive.open(entry) as file:
            return ODF_KINDS.get(file.read(100))
    except (KeyError, zipfile.BadZipFile, zlib.error, OSError, ValueError, RuntimeError):
        return None  # RuntimeError: the entry is encrypted


def sniff_kind(name: str, data: bytes) -> str:
    """The kind of a file from its contents (``name`` only picks among text formats)."""
    image = sniff(data)
    if image:
        return "png" if image == "image/png" else "jpg"
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"{\\rtf"):
        return "rtf"
    if data.startswith(OLE_MAGIC):
        streams = _ole_names(data)
        return next((kind for stream, kind in OLE_STREAMS if stream in streams), "binary")
    if data.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = archive.namelist()
                opendocument = _odf_kind(archive)
        except (zipfile.BadZipFile, OSError, ValueError, NotImplementedError):  # a ZIP version too new
            return "binary"
        if "word/document.xml" in names:
            return "docx"
        if any(n.startswith("xl/") for n in names):
            return "xlsx"
        if any(n.startswith("ppt/") for n in names):
            return "pptx"
        return opendocument or "binary"
    kind = TEXT_KINDS.get(os.path.splitext(name)[1].lower())
    if kind:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return "binary"
        return kind
    return "binary"


def local_converter(source: Path, target: Path, timeout: int, cwd: Path, kind: str) -> tuple[int, str]:
    """The converter for ``kind`` in a separate, isolated process in ``cwd``, with a small environment
    (no API keys); raises ``subprocess.TimeoutExpired``. The output is capped."""
    environment = {name: os.environ[name] for name in LOCAL_ENV if name in os.environ}
    if kind in OFFICE:
        arguments = ["-c", ANYDOC_CODE, str(source), ANYDOC_NAMES.get(kind, kind), str(target)]
    else:
        arguments = ["-m", "markitdown", str(source), "-x", kind, "-o", str(target)]
    result = subprocess.run([sys.executable, "-I", *arguments],
                            capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                            env=environment, cwd=cwd)
    output = (result.stdout + result.stderr)[:OUTPUT_CAP]
    return result.returncode, output.decode("utf-8", errors="replace")


def display_name(name: str) -> str:
    """``name`` safe to show the model in a note: no control characters or brackets, at most 80 characters."""
    cleaned = "".join("_" if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") or c in "[]" else c
                      for c in name)
    return cleaned[:NAME_SHOWN] + "…" if len(cleaned) > NAME_SHOWN else cleaned


def _chat_part(chat: str) -> str:
    """One folder name for a chat in a shared folder; look-alike names stay apart."""
    part = re.sub(r"[^A-Za-z0-9._-]", "_", chat) or "_"
    if part.startswith("."):
        part = "_" + part
    if part != chat or chat != chat.lower():
        part = f"{part}-{hashlib.sha1(chat.encode()).hexdigest()[:6]}"
    return part


def _first_line(text: str) -> str:
    return next((line.strip() for line in (text or "").splitlines() if line.strip()), "")


class Attachments:
    """Attaches files for one user, in whichever chat ``scope`` names.

    ``backend_for(chat)`` makes the backend bound to a copy of the chat scope for that chat (called
    once per attach, so the chat is pinned). ``base(chat)`` is where that chat's files are for the backend
    (an absolute path: the chat's sandbox folder, the shared workdir, or ``/chat-files``).
    ``local_folder(chat)`` is the real folder on this machine (local mode);
    ``convert(source, target, timeout, cwd)`` converts there. ``user_part`` is the user's folder name
    in the shared folder (shared mode).
    """

    def __init__(self, backend_for, store, settings, user: str, scope, mode: str, *, base,
                 local_folder=None, convert=local_converter, user_part=None):
        if mode not in ("sandbox", "shared", "local"):
            raise ValueError(f"unknown attachment mode {mode!r}")
        self.backend_for, self.store, self.settings = backend_for, store, settings
        self.user, self.scope, self.mode = user, scope, mode
        self.base, self.local_folder, self.convert, self.user_part = base, local_folder, convert, user_part

    # --- names ---
    def stored_name(self, name: str) -> str:
        """``name`` as one safe file name: letters, digits, ``.``, ``_``, ``-``; at most 100 characters."""
        cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", re.split(r"[\\/]", name)[-1]).lstrip(".")
        cleaned = PART.sub(".part_", cleaned)  # ``.part-`` marks an unfinished upload, which is swept
        stem, ext = os.path.splitext(cleaned)
        ext = ext[:20]
        return (stem[:MAX_NAME - len(ext)] + ext) if stem else "file"

    def _unused(self, stored: str, records: list[dict], chat: str, backend) -> str:
        """``stored``, or ``name-2.ext``, ...: not a recorded name, and nothing of that name in the folder."""
        taken = set()
        for record in records:
            taken.add(record.get("stored_name"))
            taken.add(os.path.basename((record.get("markdown") or {}).get("path") or ""))
        stem, ext = os.path.splitext(stored)
        candidate, number = stored, 1
        while (candidate in taken or candidate + ".md" in taken
               or self._exists(backend, chat, self._relative(chat, candidate))
               or self._exists(backend, chat, self._relative(chat, candidate) + ".md")):
            number += 1
            suffix = f"-{number}"
            candidate = f"{stem[:MAX_NAME - len(ext) - len(suffix)]}{suffix}{ext}"
        return candidate

    def _exists(self, backend, chat: str, relative: str) -> bool:
        """Whether the chat folder already has ``relative`` (a file the agent made, say)."""
        if self.mode == "local":
            return os.path.exists(Path(self.local_folder(chat)) / relative)
        result = backend.execute(f"[ -e {shlex.quote(relative)} ] && exit {EXISTS}; exit 0")
        if result.exit_code == EXISTS:
            return True
        if result.exit_code != 0:
            self._check_reachable(result)
            raise AttachError(f"could not check the chat folder for {relative} "
                              f"({_first_line(result.output) or 'exit code ' + str(result.exit_code)})")
        return False

    def _sweep(self, backend, chat: str) -> None:
        """Best effort: remove unfinished uploads (``*.part-*``) over an hour old from the chat's uploads folder."""
        if self.mode == "local":
            return
        folder = self._relative(chat, "x").rsplit("/", 1)[0]
        try:
            result = backend.execute(f"find {shlex.quote(folder)} -maxdepth 1 -name '*.part-*' -mmin +60 -delete 2>/dev/null; true")
        except Exception:
            return
        self._check_reachable(result)  # one connection attempt: if it failed, stop here

    @staticmethod
    def _check_reachable(result) -> None:
        reason = unreachable_reason(getattr(result, "output", None))
        if reason is not None:
            raise AttachError(f"the sandbox can't be reached ({reason})")

    def _relative(self, chat: str, stored: str) -> str:
        if self.mode == "shared":
            return f"uploads/{self.user_part}/{_chat_part(chat)}/{stored}"
        return f"uploads/{stored}"

    def absolute(self, relative: str, chat: str | None = None) -> str:
        """Where the agent finds ``relative`` (a path stored in a record)."""
        return f"{self.base(chat or self.scope.chat).rstrip('/')}/{relative}"

    # --- reading ---
    def list(self) -> list[dict]:
        """The current chat's attachments."""
        return self.store.list(self.user, self.scope.chat)

    def read_bytes(self, record: dict, chat: str | None = None) -> bytes:
        chat = chat or self.scope.chat
        backend = self.backend_for(chat)
        return self._download(backend, self.absolute(record["path"], chat), record["path"])

    @staticmethod
    def _download(backend, path: str, shown: str) -> bytes:
        [response] = backend.download_files([path])
        if response.error or response.content is None:
            raise AttachError(f"{shown} could not be read ({response.error or 'no content'})")
        return response.content

    # --- attaching ---
    def attach(self, path, on_convert=None) -> dict:
        """Attach the host file at ``path`` to the current chat; the record, plus its ``note``.
        ``on_convert(display name)`` is called right before a conversion starts (it can take a while)."""
        chat = self.scope.chat  # this chat for the whole call, even if the user switches meanwhile
        backend = self.backend_for(chat)  # bound to a copy of the scope: it can't follow a switch
        path = Path(path)
        if not os.path.isfile(path):  # Path.is_file() raises for a name too long for the disk
            raise AttachError(f"no file at {path}")
        limit = self.settings.max_mb
        try:
            if path.stat().st_size > limit * MB:
                raise AttachError(f"{path.name} is larger than {limit} MB")
            data = path.read_bytes()
        except OSError as error:
            raise AttachError(f"{path.name} could not be read ({error})") from None
        if len(data) > limit * MB:  # it grew after the size check
            raise AttachError(f"{path.name} is larger than {limit} MB")
        kind = sniff_kind(path.name, data)
        records = self.store.list(self.user, chat)
        self._sweep(backend, chat)
        stored = self._unused(self.stored_name(path.name), records, chat, backend)
        relative = self._relative(chat, stored)
        root = self.base(chat).rstrip("/")
        [uploaded] = backend.upload_files([(f"{root}/{relative}", data)])
        if uploaded.error:
            raise AttachError(f"{path.name} could not be uploaded ({uploaded.error})")
        if kind in CONVERTED and on_convert is not None:
            on_convert(display_name(path.name))
        record = {"name": path.name, "stored_name": stored, "kind": kind, "bytes": len(data),
                  "sha256": hashlib.sha256(data).hexdigest(), "path": relative,
                  "markdown": self._markdown(backend, chat, kind, relative, root) if kind in CONVERTED else None}
        if kind == "binary" and _is_locked(data):  # nothing to convert, but the user should know why
            record["markdown"] = self._converted(relative + ".md", "failed", "it is password-protected")
        saved = self.store.add(self.user, chat, record)
        return {**saved, "note": self.note(saved, chat)}

    def _run(self, backend, chat: str, kind: str, relative: str) -> tuple[int, str]:
        """Convert ``relative``; (exit code, output). May raise subprocess.TimeoutExpired."""
        timeout = self.settings.convert_timeout
        if self.mode == "local":
            if (kind not in OFFICE and self.convert is local_converter
                    and importlib.util.find_spec("markitdown") is None):
                return 1, NEEDS_EXTRA  # the optional extra isn't installed: don't start a process
            folder = Path(self.local_folder(chat))
            return self.convert(folder / relative, folder / (relative + ".md"), timeout, folder, kind)
        source, target = shlex.quote(relative), shlex.quote(relative + ".md")
        if kind in OFFICE:
            text = ANYDOC_COMMAND.format(code=shlex.quote(ANYDOC_CODE), source=source,
                                         kind=ANYDOC_NAMES.get(kind, kind), target=target)
        else:
            text = COMMAND.format(source=source, extension=kind, target=target)
        result = backend.execute(text, timeout=timeout)
        return result.exit_code, result.output or ""

    def _read_markdown(self, backend, chat: str, target: str, cap: int) -> bytes:
        """At most ``cap + 1`` bytes of the converted file; raises OSError when it can't be read."""
        if self.mode == "local":
            with open(Path(self.local_folder(chat)) / target, "rb") as file:
                return file.read(cap + 1)
        quoted = shlex.quote(target)
        size = backend.execute(f"stat -c %s -- {quoted}")
        if size.exit_code != 0 or not (size.output or "").strip().isdigit():
            raise OSError("the converted file is not there")
        wanted = min(int(size.output.strip()), cap + 1)
        if wanted == 0:
            return b""
        result = backend.execute(f"head -c {wanted} -- {quoted} | base64 -w0")
        if result.exit_code != 0:
            raise OSError("the converted file could not be read")
        try:
            return base64.b64decode((result.output or "").strip(), validate=True)
        except ValueError:
            raise OSError("the converted file could not be decoded") from None

    @staticmethod
    def _cut(data: bytes, cap: int) -> bytes:
        """The first ``cap`` bytes, shortened to the last whole UTF-8 character."""
        head = data[:cap]
        for drop in range(4):
            try:
                head[:len(head) - drop].decode("utf-8")
            except UnicodeDecodeError:
                continue
            return head[:len(head) - drop]
        return head

    @staticmethod
    def _converted(target: str, status: str, reason=None, content=b"", truncated=False) -> dict:
        """The record of a conversion to ``target``."""
        return {"path": target, "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest() if content else None,
                "status": status, "warnings": [reason] if reason else [], "truncated": truncated}

    def _markdown(self, backend, chat: str, kind: str, relative: str, root: str) -> dict:
        target = relative + ".md"
        result = functools.partial(self._converted, target)

        timeout = self.settings.convert_timeout
        try:
            code, output = self._run(backend, chat, kind, relative)
        except subprocess.TimeoutExpired:
            return result("failed", f"timed out after {timeout} s")
        except OSError as error:  # its full text would name a path of this computer
            return result("failed", error.strerror or _first_line(str(error)) or type(error).__name__)
        except Exception as error:
            return result("failed", _first_line(str(error)) or type(error).__name__)
        if code != 0:
            if kind in OFFICE:
                for line in output.splitlines():
                    if line.startswith(REASON):
                        return result("failed", line[len(REASON):].strip())
                if self.mode == "local":  # a crash: its output may name paths of this computer
                    return result("failed", f"conversion failed (exit code {code})")
            if output.startswith("OpenShell error"):  # the gateway's failures arrive as exit code 1
                if "DEADLINE_EXCEEDED" in output or "without an exit event" in output:
                    return result("failed", f"timed out after {timeout} s")
                return result("failed", f"conversion failed: {_first_line(output)}")
            if kind in OFFICE:
                said = [line.strip() for line in output.splitlines() if line.strip() and not UV_LINE.match(line)]
                return result("failed", said[-1] if said else f"conversion failed (exit code {code})")
            return result("failed", _first_line(output) or f"exit code {code}")
        cap = self.settings.markdown_max_mb * MB
        try:
            content = self._read_markdown(backend, chat, target, cap)
        except OSError:
            return result("failed", "the converted text could not be read")
        if not content.strip():
            return result("empty", "no text layer (scanned PDF?)" if kind == "pdf" else "no text found")
        if len(content) <= cap:
            return result("ok", content=content)
        cut = self._cut(content, cap)
        cut += f"\n\n[Truncated: the full text is longer than {self.settings.markdown_max_mb} MB.]".encode()
        [uploaded] = backend.upload_files([(f"{root}/{target}", cut)])
        if uploaded.error:
            return result("failed", "the converted text could not be shortened")
        return result("ok", content=cut, truncated=True)

    def note(self, record: dict, chat: str | None = None) -> str:
        """The line for the message: the paths are absolute, where the agent finds the files."""
        head = (f"[Attached file {record['id']}: {display_name(record['name'])} "
                f"({record['kind'].upper()}, {format_size(record['bytes'])}) at {self.absolute(record['path'], chat)}")
        markdown = record.get("markdown")
        if markdown is None:
            return head + "]"
        if markdown["status"] == "ok":
            return f"{head}; readable text: {self.absolute(markdown['path'], chat)} ({format_size(markdown['bytes'])})]"
        return f"{head}; no readable text: {(markdown['warnings'] or ['conversion failed'])[0]}]"
