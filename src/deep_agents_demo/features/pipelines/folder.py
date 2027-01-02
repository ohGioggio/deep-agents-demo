"""One chat's folder, and nothing outside it.

Every path a pipeline touches (a model's answer can end up in one) goes through ``safe`` first:
relative, no ``..``, no backslash, no NUL, no drive letter. ``base`` is where the chat's files
are for the backend; ``mode`` is how the Attachments service stores them (sandbox, shared, local).
Writes and moves never overwrite: they create the target with a hard link (or an exclusive
create), so a name that is taken, even by a parallel node, gets ``-2``, ``-3``...

Shared mode has no isolation by design (the agent can already write anywhere in the shared
sandbox), so symlinks inside it are not checked; sandbox mode is jailed and local mode resolves them.
"""
from __future__ import annotations

import os
import posixpath
import re
import shlex
import uuid
from pathlib import Path

from deep_agents_demo.persistence.files import unportable_path

EXISTS = 17  # exit code of "this path is already there"
IS_DIR = 20  # exit code of "this path is a folder"
FAILED = 22  # exit code of "the source could not be removed"
SAME = 21  # exit code of "the recorded target is the source's own link: the source is gone now"
MAX_SUFFIX = 1000
DRIVE = re.compile(r"^[A-Za-z]:")
MODES = ("sandbox", "shared", "local")


class PathError(ValueError):
    """A path that isn't a plain relative path inside the chat folder."""


class ChatFolder:
    def __init__(self, backend, base: str, mode: str, host_root: Path | None = None):
        if mode not in MODES:
            raise ValueError(f"unknown folder mode {mode!r}")
        if mode == "local" and host_root is None:
            raise ValueError("local mode needs host_root")
        self.backend, self.base, self.mode = backend, base.rstrip("/"), mode
        self.host_root = Path(host_root) if host_root is not None else None

    # --- paths ---
    @staticmethod
    def safe(rel: str) -> str:
        """``rel`` as a normalised relative path inside the folder, or PathError."""
        if not isinstance(rel, str) or not rel.strip():
            raise PathError("the path is empty")
        if "\x00" in rel or any(ord(c) < 32 or ord(c) == 127 for c in rel):
            raise PathError("the path has a control character")
        if "\\" in rel:
            raise PathError("the path has a backslash")
        if rel.startswith("/") or DRIVE.match(rel):
            raise PathError("the path is absolute")
        parts = [p for p in rel.split("/") if p not in ("", ".")]
        if not parts:
            raise PathError("the path is empty")
        if ".." in parts:
            raise PathError("the path goes outside the chat folder (..)")
        if any(DRIVE.match(p) for p in parts):
            raise PathError("the path has a drive")
        return "/".join(parts)

    def _full(self, rel: str) -> str:
        return f"{self.base}/{self.safe(rel)}"

    def _root(self) -> Path:
        if self.host_root is None:  # local mode always has one (see __init__)
            raise PathError("there is no local chat folder")
        return self.host_root

    def _host(self, rel: str) -> Path:
        """The real path in local mode, which must stay under host_root (symlinks included)."""
        root = self._root().resolve()
        path = (self._root() / self.safe(rel)).resolve()
        if path != root and root not in path.parents:
            raise PathError("the path goes outside the chat folder")
        return path

    def _run(self, command: str) -> tuple[int, str]:
        if self.mode == "shared":
            command = f"cd {shlex.quote(self.base)} && {command}"
        result = self.backend.execute(command)
        return result.exit_code, result.output or ""

    # --- files ---
    def exists(self, rel: str) -> bool:
        """Whether ``rel`` is there; a folder that can't be asked raises NodeFailed (never "absent")."""
        rel = self.safe(rel)
        if self.mode == "local":
            return self._host(rel).exists()
        code, output = self._run(f"[ -e {shlex.quote(rel)} ] && exit {EXISTS}; exit 0")
        if code == EXISTS:
            return True
        if code != 0:
            from . import ops
            first = next((line.strip() for line in output.splitlines() if line.strip()), "")
            raise ops.NodeFailed("folder_unavailable", f"could not check the chat folder for {rel} "
                                                       f"({first or 'exit code ' + str(code)})")
        return False

    def read(self, rel: str) -> bytes:
        [found] = self.backend.download_files([self._full(rel)])
        if found.error or found.content is None:
            raise FileNotFoundError(f"{rel} could not be read ({found.error or 'no content'})")
        return found.content

    @staticmethod
    def _candidates(rel: str):
        stem, ext = posixpath.splitext(rel)
        yield rel
        for number in range(2, MAX_SUFFIX + 1):
            yield f"{stem}-{number}{ext}"
        raise OSError(f"{rel}: too many files of that name")

    @staticmethod
    def _noting(candidates, remember):
        """The candidate names, each passed to ``remember`` just before it is tried."""
        for candidate in candidates:
            if remember is not None:
                remember(candidate)
            yield candidate

    def _link(self, source: str, rels, remove_source: bool) -> str:
        """Hard-link ``source`` to the first free name of ``rels`` (never overwriting), and drop
        ``source`` when ``remove_source``; the name used."""
        for candidate in rels:
            code, output = self._run(
                f"if ln -T -- {shlex.quote(source)} {shlex.quote(candidate)} 2>/dev/null; then "
                f"{'rm -f -- ' + shlex.quote(source) + '; ' if remove_source else ''}exit 0; "
                f"elif [ -e {shlex.quote(candidate)} ]; then exit {EXISTS}; else exit 1; fi")
            if code == 0:
                return candidate
            if code != EXISTS:
                raise OSError(f"{candidate} could not be created ({output.strip()[:200] or 'exit code ' + str(code)})")
        raise OSError("no free name")

    def write_new(self, rel: str, data: bytes, *, remember=None) -> str:
        """Write ``data`` to ``rel``, or to ``name-2.ext``... when that exists; the path used.
        ``remember(path)`` is called with each name before it is tried."""
        rel = self.safe(rel)
        if self.mode == "local":
            # The host's disk: on Windows "a: b.md" would hide the text in a stream of the file "a".
            problem = unportable_path(rel) if os.name == "nt" else None
            if problem:
                raise PathError(problem)
            for candidate in self._noting(self._candidates(rel), remember):
                path = self._host(candidate)
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with open(path, "xb") as file:
                        file.write(data)
                except FileExistsError:
                    continue
                return candidate
        folder = posixpath.dirname(rel)
        temp = posixpath.join(folder, f".pipeline-{uuid.uuid4().hex}.tmp")
        [uploaded] = self.backend.upload_files([(self._full(temp), data)])
        if uploaded.error:
            raise OSError(f"{rel} could not be written ({uploaded.error})")
        try:
            return self._link(temp, self._noting(self._candidates(rel), remember), remove_source=False)
        finally:
            try:
                self._run(f"rm -f -- {shlex.quote(temp)}")
            except Exception:
                pass

    def move(self, rel: str, to_folder: str, *, remember=None, recalled: str | None = None) -> str:
        """Move ``rel`` into ``to_folder`` keeping its name; a clash becomes ``-2``...; a no-op
        when it is already there. Returns the new path.

        Idempotent. ``remember(path)`` is called with each name before it is tried, so the caller
        keeps the one that was used; a rerun passes it back as ``recalled``. When ``rel`` is gone:
        with a ``recalled`` path, that file there means the move was done; with none, a file of
        ``rel``'s name in ``to_folder`` is taken as the done move (the first run may have used
        ``-2``, or the file may be another one, which a recorded name rules out)."""
        rel, to_folder = self.safe(rel), self.safe(to_folder)
        if posixpath.dirname(rel) == to_folder:
            return rel
        wanted = f"{to_folder}/{posixpath.basename(rel)}"
        if not self.exists(rel):
            if recalled is not None:
                if self.exists(recalled):
                    return recalled
            elif self.exists(wanted):
                return wanted
            raise FileNotFoundError(f"{rel} is not in the chat folder")
        if recalled is not None:
            recalled = self.safe(recalled)
        if self.mode == "local":
            source = self._host(rel)
            if source.is_dir():
                from . import ops
                raise ops.NodeFailed("not_a_file", f"{rel} is a folder, not a file")
            if recalled is not None:  # a crash between the link and the unlink left both names
                moved = self._host(recalled)
                plain = self._root() / recalled  # _host resolves links: the name itself must be no link
                if (moved.is_file() and not plain.is_symlink() and not (self._root() / rel).is_symlink()
                        and os.path.samefile(source, moved)
                        and os.path.realpath(source) != os.path.realpath(moved)):  # not a folder alias
                    source.unlink()
                    return recalled
            for candidate in self._noting(self._candidates(wanted), remember):
                destination = self._host(candidate)
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    try:
                        os.link(source, destination)
                    except FileExistsError:
                        continue
                    except OSError:  # no hard links here: an exclusive copy instead
                        with open(destination, "xb") as copy:
                            copy.write(source.read_bytes())
                except FileExistsError:
                    continue
                source.unlink()
                return candidate
        quoted = shlex.quote(rel)
        code, output = self._run(f"[ -d {quoted} ] && exit {IS_DIR}; exit 0")
        if code == IS_DIR:
            from . import ops
            raise ops.NodeFailed("not_a_file", f"{rel} is a folder, not a file")
        if recalled is not None:
            target = shlex.quote(recalled)
            code, output = self._run(
                f"if [ -f {target} ] && [ ! -L {target} ] && [ ! -L {quoted} ] && [ {quoted} -ef {target} ] "
                f"&& [ \"$(readlink -f -- {quoted})\" != \"$(readlink -f -- {target})\" ]; "
                f"then rm -f -- {quoted} || exit {FAILED}; exit {SAME}; fi; exit 0")
            if code == FAILED:
                from . import ops
                first = next((line.strip() for line in output.splitlines() if line.strip()), "")
                raise ops.NodeFailed("move_failed", f"{rel} could not be removed after the move "
                                                    f"({first or 'exit code ' + str(code)})")
            if code == SAME:
                return recalled
        code, output = self._run(f"mkdir -p -- {shlex.quote(to_folder)}")
        if code != 0:
            raise OSError(f"{to_folder} could not be created ({output.strip()[:200] or 'exit code ' + str(code)})")
        return self._link(rel, self._noting(self._candidates(wanted), remember), remove_source=True)


def folder_for(runtime, scope) -> ChatFolder:
    """The folder of ``scope``'s chat (a scope with ``.chat``, or the chat name), from the
    Attachments service ``runtime``: the same backend and base it stores attachments with."""
    chat = getattr(scope, "chat", scope)
    host = Path(runtime.local_folder(chat)) if runtime.mode == "local" else None
    return ChatFolder(runtime.backend_for(chat), runtime.base(chat), runtime.mode, host)
