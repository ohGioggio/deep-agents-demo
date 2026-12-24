"""A local-files backend that shows only the shared folders and one user's own."""
import posixpath
from pathlib import Path

from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)

from deep_agents_demo.features.sandbox.chat_files import unwritable

SHARED = frozenset({"skills", "sandbox-skills", "memories", "agents"})
PER_USER = frozenset({"user-skills", "installed-skills", "uploads", "rooms"})
# Shared folders the agent may write through its file tools: the file memory (memories/AGENTS.md).
# The other shared folders are kept by the app itself, so they are read-only here.
WRITABLE_SHARED = frozenset({"memories"})


def _parts(path):
    """The path's parts after normalising, or None if it is unusable or has a ``..``."""
    if not isinstance(path, str) or "\\" in path or "\x00" in path or ".." in path:
        return None
    return [p for p in posixpath.normpath("/" + path.lstrip("/")).split("/") if p]


class UserScopedBackend(BackendProtocol):
    """Wraps a local backend; anything outside the shared folders and ``user_folder``'s is "not found".

    The root, every top folder and every user folder can only be listed. Shared folders are
    read-only (except ``WRITABLE_SHARED``). A symlink is followed before checking, so one that
    leads into another user's folder is refused. ``root`` defaults to the inner backend's root.
    """

    def __init__(self, inner, user_folder: str, root=None):
        self.inner, self.user_folder = inner, user_folder
        self.root = Path(root if root is not None else inner.cwd).resolve()

    def _level(self, parts, op):
        """Whether ``op`` ("list", "read" or "write") is allowed on these normalised parts."""
        if not parts:
            return op == "list"
        top = parts[0]
        if top in SHARED:
            if len(parts) == 1:
                return op == "list"
            return op != "write" or top in WRITABLE_SHARED
        if top in PER_USER:
            if len(parts) == 1:
                return op == "list"
            if parts[1] != self.user_folder:
                return False
            return len(parts) > 2 or op == "list"
        return False

    def _real(self, parts):
        try:
            return list((self.root / "/".join(parts)).resolve().relative_to(self.root).parts)
        except (ValueError, OSError, RuntimeError):
            return None

    def _allowed(self, path, op="read"):
        parts = _parts(path)
        if parts is None or not self._level(parts, op):
            return False
        real = self._real(parts)
        return real is not None and self._level(real, op)

    def _shown(self, item):
        return self._allowed(item["path"], "list" if item.get("is_dir") else "read")

    @staticmethod
    def _missing(path):
        return f"File '{path}' not found"

    def ls(self, path):
        if not self._allowed(path, "list"):
            return LsResult(entries=[])
        result = self.inner.ls(path)
        if result.entries is not None:
            result.entries = [e for e in result.entries if self._allowed(e["path"], "list")]
        return result

    def read(self, file_path, offset=0, limit=2000):
        if not self._allowed(file_path):
            return ReadResult(error=self._missing(file_path))
        return self.inner.read(file_path, offset, limit)

    def write(self, file_path, content):
        if not self._allowed(file_path, "write"):
            return WriteResult(error=f"Error: cannot write '{file_path}': not found")
        if problem := unwritable(file_path):
            return WriteResult(error=f"Error: cannot write '{file_path}': {problem}")
        return self.inner.write(file_path, content)

    def edit(self, file_path, old_string, new_string, replace_all=False):
        if not self._allowed(file_path, "write"):
            return EditResult(error=f"Error: {self._missing(file_path)}")
        if problem := unwritable(file_path):
            return EditResult(error=f"Error: cannot write '{file_path}': {problem}")
        return self.inner.edit(file_path, old_string, new_string, replace_all)

    def delete(self, file_path):
        if not self._allowed(file_path, "write"):
            return DeleteResult(error=f"Error: '{file_path}' not found")
        return self.inner.delete(file_path)

    def grep(self, pattern, path=None, glob=None, **kwargs):
        if path is not None and not self._allowed(path, "list"):
            return GrepResult(matches=[])
        result = self.inner.grep(pattern, path, glob, **kwargs)
        if result.matches is not None:
            result.matches = [m for m in result.matches if self._shown(m)]
        return result

    def glob(self, pattern, path=None):
        if path is not None and not self._allowed(path, "list"):
            return GlobResult(matches=[])
        result = self.inner.glob(pattern, path)
        if result.matches is not None:
            result.matches = [m for m in result.matches if self._shown(m)]
        return result

    def upload_files(self, files):
        def ok(p):
            return self._allowed(p, "write") and not unwritable(p)

        allowed = [(p, c) for p, c in files if ok(p)]
        done = iter(self.inner.upload_files(allowed) if allowed else [])
        return [next(done) if ok(p) else FileUploadResponse(path=p, error="permission_denied")
                for p, _ in files]

    def file_size(self, path) -> int | None:
        """The size of a file this user may read, or None."""
        if not self._allowed(path):
            return None
        try:
            return self.inner._resolve_path(path).stat().st_size
        except (ValueError, OSError, RuntimeError):
            return None

    def download_files(self, paths):
        allowed = [p for p in paths if self._allowed(p)]
        done = iter(self.inner.download_files(allowed) if allowed else [])
        return [next(done) if self._allowed(p) else FileDownloadResponse(path=p, content=None, error="file_not_found")
                for p in paths]
