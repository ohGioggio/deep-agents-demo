"""A chat's local files (what Deep Agents offloads, and the working folder without a sandbox),
and moving or removing a chat's folders when the chat is renamed or deleted."""
import os
import posixpath
import shlex
import shutil
from pathlib import Path

from deepagents.backends import FilesystemBackend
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

from deep_agents_demo.features.sandbox.scope import ChatScope, chat_folder
from deep_agents_demo.persistence.files import unportable_path

# Where the agent sees the current chat's local folder. CompositeBackend(artifacts_root=CHAT_FILES)
# makes Deep Agents write its offloaded tool results and history under it.
CHAT_FILES = "/chat-files"
LOCAL_FOLDERS = "chats"  # <workspace>/chats/<user folder>/<chat>/


def local_chat_folder(workspace, user: str, chat: str) -> Path:
    return Path(chat_folder((Path(workspace) / LOCAL_FOLDERS).as_posix(), user, chat))


def unwritable(path) -> str | None:
    """On Windows, why a local write to ``path`` would save nothing or something else
    (``NUL``, ``a:b``), though it reports success; None elsewhere or for a good name."""
    if os.name != "nt":
        return None
    return unportable_path(str(path).replace("\\", "/").lstrip("/"))


class ChatFilesBackend(BackendProtocol):
    """The current chat's local folder, resolved on every call from the ``ChatScope``.

    Paths are relative to ``<workspace>/chats/<user folder>/<chat>/`` and cannot leave it;
    the folder is created on the first write. Another chat's or user's files are not reachable.
    """

    def __init__(self, workspace, scope: ChatScope):
        self.workspace, self.scope = Path(workspace), scope

    def _folder(self) -> Path:
        return local_chat_folder(self.workspace, self.scope.user, self.scope.chat)

    def _files(self, create=False) -> FilesystemBackend:
        folder = self._folder()
        if create:
            folder.mkdir(parents=True, exist_ok=True)
        return FilesystemBackend(root_dir=str(folder), virtual_mode=True)

    def _call(self, name, failed, *args, create=False, **kwargs):
        """``name`` on the chat's folder; ``failed(error)`` when the path is refused (``..``, ``~``).
        Without the folder there is nothing to find: ``failed(None)``."""
        try:
            if not create and not self._folder().is_dir():
                return failed(None)
            return getattr(self._files(create), name)(*args, **kwargs)
        except (ValueError, OSError) as error:  # a refused path or name, a symlink loop, a full disk
            return failed(error)

    def ls(self, path):
        return self._call("ls", lambda _e: LsResult(entries=[]), path)

    def read(self, file_path, offset=0, limit=2000):
        return self._call("read", lambda _e: ReadResult(error=f"File '{file_path}' not found"),
                          file_path, offset, limit)

    def write(self, file_path, content):
        if problem := unwritable(file_path):
            return WriteResult(error=f"Error: cannot write '{file_path}': {problem}")
        return self._call("write", lambda e: WriteResult(error=f"Error: cannot write '{file_path}': {e}"),
                          file_path, content, create=True)

    def edit(self, file_path, old_string, new_string, replace_all=False):
        if problem := unwritable(file_path):
            return EditResult(error=f"Error: cannot write '{file_path}': {problem}")
        return self._call("edit", lambda _e: EditResult(error=f"Error: File '{file_path}' not found"),
                          file_path, old_string, new_string, replace_all)

    def delete(self, file_path):
        return self._call("delete", lambda _e: DeleteResult(error=f"Error: '{file_path}' not found"), file_path)

    def grep(self, pattern, path=None, glob=None, **kwargs):
        return self._call("grep", lambda _e: GrepResult(matches=[]), pattern, path, glob, **kwargs)

    def glob(self, pattern, path=None):
        return self._call("glob", lambda _e: GlobResult(matches=[]), pattern, path)

    def upload_files(self, files):
        good = [(p, c) for p, c in files if not unwritable(p)]
        done = iter(self._call(
            "upload_files", lambda _e: [FileUploadResponse(path=p, error="permission_denied") for p, _ in good],
            good, create=True) if good else [])
        return [FileUploadResponse(path=p, error="invalid_path") if unwritable(p) else next(done)
                for p, _ in files]

    def file_size(self, path) -> int | None:
        """The size of a file in the chat's folder, or None when there is none to tell."""
        try:
            return self._files()._resolve_path(path).stat().st_size
        except (ValueError, OSError, RuntimeError):
            return None

    def download_files(self, paths):
        return self._call("download_files",
                          lambda _e: [FileDownloadResponse(path=p, content=None, error="file_not_found")
                                      for p in paths], paths)


class ChatFolders:
    """Moves or removes a chat's folders: in the sandbox (through the app's unjailed maintenance
    command) and in the local workspace. Both are best effort: a problem is returned as text.

    ``maintain(command) -> ExecuteResponse`` is None when no folder lives in the sandbox.
    ``forget(folder)`` tells the backend that a folder it made is gone.
    """

    def __init__(self, user: str, root: str | None = None, maintain=None, workspace=None, forget=None):
        self.user, self.root, self.maintain = user, root, maintain
        self.workspace, self.forget = workspace, forget

    def sandbox_folder(self, chat: str) -> str:
        return chat_folder(self.root, self.user, chat)  # type: ignore[arg-type]  # a sandbox has a root

    def _run(self, command: str) -> str | None:
        try:
            result = self.maintain(command)
        except Exception as error:
            return str(error) or type(error).__name__
        if result.exit_code != 0:
            return (result.output or "").strip() or f"exit code {result.exit_code}"
        return None

    def leftover(self, name: str) -> tuple[bool, str] | None:
        """Whether a folder named ``name`` is already there, sandbox or local: ``(confirmed, sentence)``.
        Decided by exit code (17: it exists), never by output text. A failed check is "unknown"
        (``confirmed`` False), so callers can fail closed. None when the way is clear."""
        try:
            if self.maintain is not None:
                target = shlex.quote(self.sandbox_folder(name))
                try:
                    result = self.maintain(f"[ -e {target} ] && exit 17; exit 0")
                except ValueError:
                    raise
                except Exception as error:
                    return False, f"Couldn't check the sandbox for a folder named {name!r}: {error or type(error).__name__}"
                if result.exit_code == 17:
                    return True, f"A sandbox folder named {name!r} already exists"
                if result.exit_code != 0:
                    return False, (f"Couldn't check the sandbox for a folder named {name!r} "
                                   f"(exit code {result.exit_code}): {(result.output or '').strip()[:100]}")
            if self.workspace is not None and local_chat_folder(self.workspace, self.user, name).exists():
                return True, f"A local folder named {name!r} already exists"
        except ValueError:  # a bad name: the rename or the chat reports it
            return None
        return None

    def blocked(self, old: str, new: str) -> str | None:
        """Why ``old`` cannot be renamed to ``new``: a folder named ``new`` is left over somewhere
        (the chat would silently adopt its files), or that could not be checked."""
        if old == new:
            return None
        found = self.leftover(new)
        return f"{found[1]}, so the chat was not renamed." if found else None

    def rename(self, old: str, new: str) -> list[str]:
        """Move the folders of chat ``old`` to ``new``; the problems found, if any."""
        try:
            return self._rename(old, new)
        except ValueError as error:
            return [f"Couldn't move the folders of {old!r}: {error}"]

    def delete(self, chat: str) -> list[str]:
        """Remove the folders of chat ``chat``; the problems found, if any."""
        try:
            return self._delete(chat)
        except ValueError as error:
            return [f"Refused to delete the folders of {chat!r}: {error}"]

    def _rename(self, old: str, new: str) -> list[str]:
        problems = []
        if self.maintain is not None:
            source, target = (shlex.quote(self.sandbox_folder(c)) for c in (old, new))
            command = (f"if [ -e {source} ]; then "
                       f"if [ -e {target} ]; then echo 'a folder named {new} already exists' >&2; exit 17; fi; "
                       f"mv -- {source} {target}; fi")
            problem = self._run(command)
            if self.forget is not None:
                self.forget(self.sandbox_folder(old))
            if problem:
                problems.append(f"Couldn't move the sandbox folder of {old!r}: {problem}")
        if self.workspace is not None:
            try:
                before, after = (local_chat_folder(self.workspace, self.user, c) for c in (old, new))
                if before.exists() and not after.exists():
                    shutil.move(str(before), str(after))
                elif before.exists():
                    problems.append(f"Couldn't move the local files of {old!r}: {new!r} already has a folder.")
            except (OSError, ValueError) as error:
                problems.append(f"Couldn't move the local files of {old!r}: {error}")
        return problems

    def _delete(self, chat: str) -> list[str]:
        problems = []
        if self.maintain is not None:
            assert self.root is not None  # a sandbox has a root
            folder = self.sandbox_folder(chat)
            # <root>/<user folder>/<chat>: never the user's folder or the root itself.
            below_root = folder[len(self.root.rstrip("/")):].strip("/").split("/")
            if len(below_root) != 2 or not posixpath.basename(folder).startswith(chat):
                problems.append(f"Refused to delete {folder!r} in the sandbox.")
            else:
                problem = self._run(f"rm -rf -- {shlex.quote(folder)}")
                if self.forget is not None:
                    self.forget(folder)
                if problem:
                    problems.append(f"Couldn't delete the sandbox folder of {chat!r}: {problem}")
        if self.workspace is not None:
            try:
                shutil.rmtree(local_chat_folder(self.workspace, self.user, chat), ignore_errors=False)
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as error:
                problems.append(f"Couldn't delete the local files of {chat!r}: {error}")
        return problems
