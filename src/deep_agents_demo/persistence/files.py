"""Folder and file names on disk: the one rule for a user's folder, and for a portable file name."""
import hashlib
import re

_ILLEGAL = re.compile(r'[<>:"|?*\\\x00-\x1f\x7f]')
_DEVICES = {"CON", "PRN", "AUX", "NUL", *(f"{port}{n}" for port in ("COM", "LPT") for n in range(1, 10))}


def safe_folder_name(name: str) -> str:
    """``name`` usable as one folder name: anything but letters, digits, ``._-`` becomes ``_``.

    Look-alikes ("a b", "a_b") give the same result: a user's own folder is ``user_folder``."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name) or "_"


def has_uppercase(name: str) -> bool:
    return name != name.lower()


def hashed(folder: str, original: str) -> str:
    """``folder`` plus a hash of the original name, so look-alikes get different folders."""
    return f"{folder}-{hashlib.sha1(original.encode()).hexdigest()[:6]}"


def user_folder(user: str) -> str:
    """The folder name for ``user`` under a root: look-alike names get different folders.

    Raises ValueError for a user that could name something outside its own folder.
    """
    if user in ("", ".", "..") or any(c in user for c in ("/", "\\", "\x00")):
        raise ValueError(f"Unsafe user name for a folder: {user!r}")
    folder = safe_folder_name(user)
    if folder.startswith("."):
        folder = "_" + folder  # never a dot-directory (.venv, .cache...)
    if folder != user or has_uppercase(user):
        folder = hashed(folder, user)
    return folder


def unportable_path(rel: str) -> str | None:
    """Why a relative ``/`` path can't be a file on every system (Windows is the strict one), or None.

    A ``:`` would write an NTFS alternate stream (the file looks empty) and ``NUL`` saves nothing,
    both without an error, so such names are refused before writing."""
    for part in rel.split("/"):
        bad = _ILLEGAL.search(part)
        if bad:
            return f"{part!r} has a character that file names can't hold on Windows ({bad.group()!r})"
        if part not in ("", ".", "..") and part[-1] in " .":
            return f"{part!r} ends with a space or a dot"
        if part.split(".")[0].rstrip(" ").upper() in _DEVICES:
            return f"{part!r} is a device name on Windows"
    return None
