"""The PDF check's own process: ``python -I pdf_worker.py MEMORY OUTPUT OBJECTS``.

It reads a PDF on stdin, rewrites it with pikepdf, checks every object of the copy and writes
the copy to stdout: what is delivered is what was checked. A refusal is one JSON line on
stderr and exit code 1. A separate process, so a file made to exhaust memory or to crash
the PDF library costs only this check. Only pikepdf and the standard library are imported.
"""
import io
import itertools
import json
import logging
import os
import re
import sys
import unicodedata
import warnings
from typing import Any

try:
    import pikepdf
except ImportError:  # said in words, before anything else needs it
    if __name__ != "__main__":
        raise
    os.write(2, json.dumps({"problem": "couldn't be checked: the PDF library pikepdf is missing or doesn't "
                                       "load; install it with `uv sync` in the project folder"}).encode() + b"\n")
    sys.exit(1)

# PDF names that run something or reach another machine (a //host path leaks the Windows
# login hash): action types, a script, an XFA form (its scripts run on open).
PDF_ACTIONS = {"/JavaScript", "/JS", "/Launch", "/GoToR", "/GoToE", "/SubmitForm", "/ImportData",
               "/Rendition", "/XFA", "/RichMediaExecute"}
# The links that pass: these, and relative ones. Any other kind opens a file, a network share, a
# script or another program. //host names another machine, and /?? any Windows path.
LINK_KINDS = ("http", "https", "mailto", "tel")
ANOTHER_MACHINE = ("//", "/??")
ATTACHED = ("has a file attached inside it ({}), which the check can't look into; leave it out and send "
            "the attachment as its own file")
OUTSIDE = "keeps content in a file outside the PDF ({}); put everything inside the PDF"
DAMAGED = ("can't be read whole as a PDF (damaged, truncated, too deeply nested or too large); "
           "build the file again")
ENCRYPTED = "is encrypted or password-protected, so it can't be checked; build it without encryption"
SIGNED = ("is digitally signed; the check rewrites the file, which would break the signature; "
          "build it without one")
TOO_MUCH_MEMORY = "needs too much memory to check; build a simpler file"
# qpdf goes on after an object it couldn't read (no memory, too deeply nested, damaged) and
# leaves it out, with only a warning. These are the warnings that mean something was lost.
NO_MEMORY = ("bad allocation", "bad_alloc", "Unknown exception")
LOST = ("treating", "error reading object", "limits error", "unexpected", "expected endstream")


class Problem(Exception):
    """What is wrong with the PDF, worded to follow its name."""


def limit_memory(limit: int) -> None:
    """Cap this process's memory: a job object on Windows, RLIMIT_AS on Linux. Elsewhere only
    the parent's time limit applies. A limit that can't be set refuses the file."""
    if sys.platform.startswith("linux"):
        import resource
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    elif sys.platform == "win32":
        _limit_memory_windows(limit)


def _limit_memory_windows(limit: int) -> None:
    """Put this process in a job object of its own, with a cap on its committed memory. It is
    the worker that does it: a venv's python.exe is a launcher, and this is its child."""
    if sys.platform != "win32":  # so the type checker skips the rest elsewhere
        raise OSError("job objects exist only on Windows")
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    information = Extended()
    information.BasicLimitInformation.LimitFlags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    information.ProcessMemoryLimit = limit
    job = kernel.CreateJobObjectW(None, None)  # never closed: it lasts as long as the process
    if not (job and kernel.SetInformationJobObject(job, 9, ctypes.byref(information), ctypes.sizeof(information))
            and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())


def check_objects(pdf: pikepdf.Pdf, most: int) -> None:
    """Every object and the trailer, nested values too: no action name as a key or a value, no
    signature, and no dictionary that ``check_dictionary`` refuses."""
    stream, dictionary = pikepdf.ObjectType.stream, pikepdf.ObjectType.dictionary
    seen = 0
    for top in itertools.chain([pdf.trailer], pdf.objects):
        todo = [top]
        while todo:
            item = todo.pop()
            seen += 1
            if seen > most:
                raise Problem("is too complex to check (too many objects); build a simpler file")
            if not isinstance(item, pikepdf.Object):  # numbers and booleans
                continue
            kind = item._type_code
            children: Any = []
            if kind == pikepdf.ObjectType.name_:
                # As written (#xx for unusual bytes): str() fails on a name that isn't UTF-8.
                _refuse_action(item.unparse(resolved=True).decode("latin-1"))
            elif kind in (dictionary, stream):
                entries = item.stream_dict if kind == stream else item
                keys = entries.keys()
                for key in keys:
                    _refuse_action(key)
                    children.append(entries[key])
                if "/ByteRange" in keys or "/Type" in keys and entries["/Type"] in (
                        pikepdf.Name("/Sig"), pikepdf.Name("/DocTimeStamp")):
                    raise Problem(SIGNED)
                check_dictionary(entries, keys, kind == stream)
            elif kind == pikepdf.ObjectType.array:
                children = item
            # An indirect value is one of pdf.objects, and is looked at there.
            todo += [child for child in children if not (isinstance(child, pikepdf.Object) and child.is_indirect)]


def check_dictionary(entries, keys, is_stream: bool) -> None:
    """Refuse an attached file, content kept outside the PDF, a thread in another file and a link
    to a file or a script. An ordinary /F (annotation flags, a font or field name) passes."""
    def named(key: str, name: str) -> bool:
        return key in keys and entries[key] == pikepdf.Name(name)

    if "/EF" in keys:
        raise Problem(ATTACHED.format("/EF"))
    if is_stream:
        if named("/Type", "/EmbeddedFile"):
            raise Problem(ATTACHED.format("an /EmbeddedFile stream"))
        if "/F" in keys or "/FFilter" in keys:  # the stream's data is read from that file
            raise Problem(OUTSIDE.format("a stream with /F or /FFilter"))
    if "/Ref" in keys and named("/Subtype", "/Form"):
        raise Problem(OUTSIDE.format("a form XObject with /Ref"))
    movie = entries["/Movie"] if "/Movie" in keys else None
    if (isinstance(movie, pikepdf.Dictionary) and "/F" in movie.keys()
            # on the annotation itself /F is its flags, a number
            or "/F" in keys and named("/Subtype", "/Movie") and isinstance(entries["/F"], pikepdf.Object)):
        raise Problem(OUTSIDE.format("a movie with /F"))
    if "/F" in keys and named("/S", "/Thread"):
        raise Problem("has an action that opens a thread in another file (/Thread with /F); take it out")
    if "/URI" in keys:
        _refuse_link(_written(entries["/URI"]))
    # A reader puts the catalog's base before each relative link, so two harmless halves can make
    # //host or file:///. Refused in any dictionary: readers take it from more than one shape.
    if "/Base" in keys:
        base = _written(entries["/Base"])
        if base is not None and not re.match(rb"https?://[a-z0-9]", base, re.IGNORECASE):
            raise Problem("has a base address for its links that isn't a web address (/Base); leave it out")


def _written(value) -> bytes | None:
    """The text a reader takes from a value: a string's bytes, a name or a number as text, and
    None for a dictionary, an array or a stream."""
    if not isinstance(value, pikepdf.Object):
        return str(value).encode()
    if value._type_code == pikepdf.ObjectType.string:
        return bytes(value)
    if value._type_code == pikepdf.ObjectType.name_:
        name = value.unparse(resolved=True)[1:]
        return re.sub(rb"#([0-9a-fA-F]{2})", lambda code: bytes([int(code[1], 16)]), name)
    return None


def _refuse_link(link: bytes | None) -> None:
    if link is None:
        return
    # As text (PDFDocEncoding, or UTF-16 by its BOM), and as the bytes a reader may take as they are.
    readings = [link.decode("utf-8", errors="ignore")]
    try:
        readings.append(str(pikepdf.String(link)))
    except UnicodeError:
        pass
    if link.startswith((b"\xfe\xff", b"\xff\xfe")):  # UTF-16: its bytes are not text by themselves
        readings = readings[1:] or readings
    for text in readings:
        plain = "".join(c for c in text if not c.isspace() and unicodedata.category(c)[0] != "C").lower()
        kind = re.match(r"([^/\\?#:|]*)[:|]", plain)  # up to the first colon (| is an old way to write a drive's)
        allowed = not kind or kind[1] in LINK_KINDS and kind[0][-1] == ":"
        # No web link has a backslash (Windows paths do) or an escape character (a language code).
        if not allowed or "\\" in text or "\x1b" in text or plain.startswith(ANOTHER_MACHINE):
            raise Problem(f"has a link to a local or network file, a script or another program (it starts with "
                          f"{plain[:12]}); use web, mail, tel or relative links")


def _refuse_action(name: str) -> None:
    if name in PDF_ACTIONS:
        raise Problem(f"contains scripts, launch or remote actions ({name}); build the PDF without them")


class _Capped(io.BytesIO):
    """The copy being written, refused as soon as it passes the limit."""

    def __init__(self, limit: int):
        super().__init__()
        self.limit = limit

    def write(self, part) -> int:
        if self.tell() + len(part) > self.limit:
            raise Problem(f"is larger than {self.limit // (1024 * 1024)} MB once rewritten for the check")
        return super().write(part)


def refuse_lost(warnings_given: list, strict: bool = False) -> None:
    """Refuse what qpdf could only read in part. ``strict``: any warning at all, for the copy,
    which qpdf wrote itself; an object read as empty there would go unchecked."""
    said = " ".join(map(str, warnings_given))
    if any(words in said for words in NO_MEMORY):
        raise Problem(TOO_MUCH_MEMORY)
    if any(words in said for words in LOST) or strict and warnings_given:
        raise Problem(DAMAGED)


def clean(data: bytes, output_limit: int, most_objects: int) -> bytes:
    """The rewritten copy of ``data``, checked. Raises Problem."""
    copy = _Capped(output_limit)
    # No recovery: a file whose contents have to be guessed at would lose parts without a word.
    with pikepdf.open(io.BytesIO(data), suppress_warnings=True, attempt_recovery=False) as pdf:
        if pdf.is_encrypted:
            raise Problem(ENCRYPTED)
        # deterministic_id: the same input gives the same bytes (deliveries are keyed and versioned)
        pdf.save(copy, object_stream_mode=pikepdf.ObjectStreamMode.disable, deterministic_id=True,
                 fix_metadata_version=False)
        refuse_lost(pdf.get_warnings())
    with pikepdf.open(io.BytesIO(copy.getvalue()), suppress_warnings=True, attempt_recovery=False) as pdf:
        check_objects(pdf, most_objects)
        refuse_lost(pdf.get_warnings(), strict=True)  # after the walk: objects are read as it reaches them
    return copy.getvalue()


def main() -> int:
    # Keep the two pipes for the protocol; anything a library prints goes nowhere.
    out, errors = os.dup(1), os.dup(2)
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)
    os.dup2(nowhere, 2)
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    try:
        memory, output_limit, most_objects = map(int, sys.argv[1:4])
        limit_memory(memory)
        with open(0, "rb", closefd=False) as given:  # the pipe from the parent, not a terminal
            data = given.read()
        _write(out, clean(data, output_limit, most_objects))
        return 0
    except Problem as error:
        problem = str(error)
    except MemoryError:
        problem = TOO_MUCH_MEMORY
    except pikepdf.PasswordError:
        problem = ENCRYPTED
    except UnicodeDecodeError:
        problem = "has a name that isn't UTF-8 text, so it can't be checked; build the file with another tool"
    except pikepdf.PdfError as error:
        problem = TOO_MUCH_MEMORY if any(words in str(error) for words in NO_MEMORY) else DAMAGED
    except BaseException as error:  # RecursionError, a library's own error...: still a refusal
        problem = _unexpected(error)
    _write(errors, json.dumps({"problem": problem}).encode() + b"\n")
    return 1


def _unexpected(error: BaseException) -> str:
    if any(words in str(error) for words in NO_MEMORY):
        return TOO_MUCH_MEMORY
    return f"can't be checked ({type(error).__name__}); the file may be damaged or need too much memory, build it again"


def _write(descriptor: int, content: bytes) -> None:
    view = memoryview(content)
    while view:
        view = view[os.write(descriptor, view[:1 << 20]):]


if __name__ == "__main__":
    sys.exit(main())
