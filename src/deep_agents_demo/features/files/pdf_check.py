"""The PDF check of a delivered file: no scripts, launch actions, attached files, or actions,
links and content that reach another file or machine. ``pdf_worker.py`` rewrites the file and checks the copy, in a process with limits of
its own; the copy is what gets delivered. pikepdf is imported there only, not in the app.

Best effort: it refuses the actions in the worker's list, which the PDFs an agent makes
(reportlab, matplotlib, LibreOffice) never contain.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

BINARY_LIMIT = 50 * 1024 * 1024  # an Office or PDF file, and the rewritten copy of a PDF
TIMEOUT = 30  # seconds for one check
MEMORY_LIMIT = 1024 * 1024 * 1024  # the check process's memory (Windows and Linux)
MAX_PDF_OBJECTS = 4_000_000  # objects and the values inside them
WORKER = Path(__file__).with_name("pdf_worker.py")
# The only variables the check process gets: no API keys.
WORKER_ENV = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG", "LC_ALL", "HOME", "USERPROFILE")


def _size(count: int) -> str:
    if count < 1024:
        return f"{count} B"
    if count < 1024 * 1024:
        return f"{count / 1024:.1f} KB"
    return f"{count / 1024 / 1024:.1f} MB"


def clean_pdf(name: str, data: bytes) -> tuple[bytes | None, str | None]:
    """(the checked copy, None), or (None, what is wrong, worded to follow the name). Every
    way the check can fail refuses the file."""
    command = [sys.executable, "-I", str(WORKER), str(MEMORY_LIMIT), str(BINARY_LIMIT), str(MAX_PDF_OBJECTS)]
    environment = {key: os.environ[key] for key in WORKER_ENV if key in os.environ}
    try:
        # run() kills the process when the time is up
        result = subprocess.run(command, input=data, capture_output=True, timeout=TIMEOUT, env=environment)
    except subprocess.TimeoutExpired:
        return None, f"{name} took too long to check (over {TIMEOUT} s); build a simpler file"
    except Exception as error:  # it couldn't start, or its output didn't fit in memory
        # The type only: the text of a start failure holds the interpreter's path.
        return None, f"{name} couldn't be checked (the check didn't run: {type(error).__name__})"
    if result.returncode == 0 and result.stdout.startswith(b"%PDF-"):
        return result.stdout, None
    return None, f"{name} {_reason(result.returncode, result.stderr)}"


def _reason(code: int, errors: bytes) -> str:
    """The worker's one line, or words for a process that died without one."""
    try:
        problem = json.loads(errors.strip().splitlines()[-1])["problem"]
        if isinstance(problem, str):
            return problem
    except (IndexError, KeyError, TypeError, ValueError, RecursionError):
        pass
    return (f"couldn't be checked (the check stopped, exit code {code}; the file may need too much "
            "memory); build a simpler file")
