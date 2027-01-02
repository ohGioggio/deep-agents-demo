"""Backend selection: local files only, or a Daytona / OpenShell sandbox."""
import contextlib
import shlex
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

from deep_agents_demo.config import SettingsError
from deep_agents_demo.core.feature import Feature
from deep_agents_demo.features.sandbox.feature import sandbox_feature
from deep_agents_demo.providers.registry import ProviderRegistry

# Empties the working directory and removes the sandbox user's own top-level
# entries in the temp directory. If the working directory lives inside the temp
# directory, the entry that contains it is kept.
# Prints "<workdir entries> <tmp entries>" removed (top level only).
_CLEAR_SCRIPT = """\
set -u
W={workdir}
T={tmpdir}
[ -d "$W" ] || {{ echo "missing working directory: $W" >&2; exit 3; }}
KEEP=
case "$W/" in "$T"/?*) rel=${{W#"$T"/}}; KEEP="$T/${{rel%%/*}}" ;; esac
work=$(find "$W" -mindepth 1 -maxdepth 1 | wc -l)
find "$W" -mindepth 1 -delete
tmp=0
if [ -d "$T" ]; then
  tmp=$(find "$T" -mindepth 1 -maxdepth 1 -user "$(id -u)" ! -path "$KEEP" | wc -l)
  find "$T" -mindepth 1 -maxdepth 1 -user "$(id -u)" ! -path "$KEEP" -exec rm -rf -- {{}} + 2>/dev/null || true
fi
echo "$work $tmp"
"""


def _safe_dir(path, what):
    if not path or not path.startswith("/") or path.rstrip("/") == "":
        raise ValueError(f"Refusing to clear unsafe {what}: {path!r}")
    return path.rstrip("/")


def clear_sandbox(backend, workdir, tmpdir="/tmp"):
    """Delete everything in the sandbox working directory and the user's temp files.

    Returns ``(workdir_entries, tmp_entries)`` removed. The sandbox, its image and
    its policy are untouched; only files the agent created are deleted.
    """
    workdir, tmpdir = _safe_dir(workdir, "working directory"), _safe_dir(tmpdir, "temp directory")
    script = _CLEAR_SCRIPT.format(workdir=shlex.quote(workdir), tmpdir=shlex.quote(tmpdir))
    run = backend.maintenance_execute if hasattr(type(backend), "maintenance_execute") else backend.execute
    result = run(script, timeout=120)
    if result.exit_code != 0:
        raise RuntimeError(f"Clearing the sandbox failed: {result.output.strip()}")
    work, tmp = result.output.split()[-2:]
    return int(work), int(tmp)



def _quiet(*_args, **_kwargs) -> None:
    """The default for notes: say nothing (a front end passes where they go)."""
    return None


def _usable(backend) -> bool:
    """Connected, and not marked as having lost the sandbox."""
    lost = getattr(backend, "lost", None)
    return backend is not None and not (isinstance(lost, threading.Event) and lost.is_set())


class LazySandbox(BaseSandbox):
    """Connects to the real sandbox on first use, not when the chat starts.

    Chats that never run a command or touch a sandbox file don't need the
    sandbox (or its gateway and Docker) at all. Deep Agents still sees a sandbox,
    so the execute tool is offered, and every file tool goes through execute,
    upload_files and download_files, which are the only methods wrapped here.
    If the sandbox can't be reached, the tool gets an error message instead of
    the chat crashing, and the next call tries to connect again. So does the call
    after one that found a connected sandbox unavailable (its ``lost`` event).
    """

    def __init__(self, connect, label, say=None):
        self._connect, self._label, self._say = connect, label, say or _quiet
        self._backend = None
        self._lock = threading.Lock()

    @property
    def connected(self) -> bool:
        return self._backend is not None

    @property
    def id(self) -> str:
        return self._backend.id if self._backend is not None else self._label

    def _get(self):
        backend = self._backend
        if _usable(backend):
            return backend
        with self._lock:  # parallel callers share one connection
            if not _usable(self._backend):
                again = " again" if self._backend is not None else " (first use in this session)"
                self._backend = self._connect()
                self._say(f"Connected to {self._label}{again}.")
            return self._backend

    def scoped(self, scope) -> "LazySandbox":
        """The same connection, working for one ``ChatScope`` (each user's runtime has its own).

        A backend that can't be scoped (Daytona) is returned as it is."""
        def connect():
            backend = self._get()
            return backend.with_scope(scope) if hasattr(backend, "with_scope") else backend
        return LazySandbox(connect, self._label)

    def forget_folder(self, folder: str) -> None:
        """A chat folder was moved or removed (a no-op until connected, and for other sandboxes)."""
        if self._backend is not None and hasattr(self._backend, "forget_folder"):
            self._backend.forget_folder(folder)

    def _unavailable(self, error) -> str:
        return (f"Sandbox unavailable ({self._label}): {error}. The command did not run. "
                "Tell the user the sandbox could not be reached.")

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        try:
            backend = self._get()
        except Exception as error:  # gateway down, Docker off, sandbox missing...
            return ExecuteResponse(output=self._unavailable(error), exit_code=1, truncated=False)
        return backend.execute(command, timeout=timeout)

    def maintenance_execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """App housekeeping (not the agent's tools): unjailed where the backend supports it."""
        try:
            backend = self._get()
        except Exception as error:
            return ExecuteResponse(output=self._unavailable(error), exit_code=1, truncated=False)
        run = getattr(backend, "maintenance_execute", backend.execute)
        return run(command, timeout=timeout)

    def file_size(self, path: str) -> int | None:
        """The size of a sandbox file, or None where the sandbox can't say (Daytona).
        A sandbox that can't be reached raises: asking again to download would only wait again."""
        ask = getattr(self._get(), "file_size", None)
        return ask(path) if ask else None

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        try:
            backend = self._get()
        except Exception:
            return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]
        return backend.upload_files(files)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        try:
            backend = self._get()
        except Exception as error:  # not "file_not_found": the file may well be there
            why = f"sandbox unavailable ({self._label}): {error}"
            return [FileDownloadResponse(path=path, content=None, error=why) for path in paths]
        return backend.download_files(paths)


@dataclass(frozen=True)
class Remote:
    """A configured remote sandbox: the (lazily connecting) backend and where to work."""
    backend: LazySandbox
    workdir: str
    openshell_skill: bool = False  # offer the OpenShell sandbox skill


# Remote sandbox providers by SANDBOX_PROVIDER value ("none" means local files).
# To add one, write a function like these two, decorated with @SANDBOXES.register;
# config.SANDBOX_PROVIDERS must list the same names (a test keeps them in step).
SANDBOXES: ProviderRegistry[Any] = ProviderRegistry("sandbox provider")


@SANDBOXES.register("daytona")
def _daytona(settings, data, stack, say, scope=None) -> Remote:
    def connect():
        if settings.isolation == "chat":
            raise SettingsError("Daytona can't isolate chats yet. "
                                "Set SANDBOX_ISOLATION=none to use it shared.")
        # The Daytona client reads DAYTONA_API_KEY from the environment itself.
        from daytona import Daytona
        from langchain_daytona import DaytonaSandbox
        client = Daytona()
        id_file = data / "daytona_sandbox_id.txt"
        sandbox_id = settings.daytona_sandbox_id
        if not sandbox_id and id_file.exists():
            sandbox_id = id_file.read_text().strip()
        sandbox = client.get(sandbox_id) if sandbox_id else client.create()
        id_file.write_text(sandbox.id)
        return DaytonaSandbox(sandbox=sandbox, timeout=120)

    return Remote(LazySandbox(connect, "Daytona sandbox", say), "/home/daytona")


@SANDBOXES.register("openshell")
def _openshell(settings, data, stack, say, scope=None) -> Remote:
    clients: list[Any] = []  # the current one last, after at most the one it replaced

    def close(old):
        for client in old:
            with contextlib.suppress(Exception):
                client.close()

    stack.callback(lambda: close(clients))

    def connect():
        from deep_agents_demo.features.sandbox.openshell import OpenShellBackend
        from deep_agents_demo.features.sandbox.openshell import connect as open_session
        client, session = open_session(settings.openshell_name, settings.openshell_workspace, say=say)
        clients.append(client)
        # The one just replaced stays open: a parallel call may still be running on it.
        close(clients[:-2])
        del clients[:-2]
        return OpenShellBackend(session, workdir=settings.openshell_workdir,
                                scope=scope, isolation=settings.isolation)

    label = f"OpenShell sandbox '{settings.openshell_name}'"
    return Remote(LazySandbox(connect, label, say), settings.openshell_workdir, openshell_skill=True)


@dataclass(frozen=True)
class BackendSetup:
    """Where the agent's file and shell tools act, and what it needs to know about it."""
    backend: Any
    skills_prefix: str = ""          # where the local workspace (skills, file memory) is mounted
    feature: Feature | None = None           # sandbox rules for the agent, or None for local files
    workdir: str | None = None       # the sandbox working directory
    for_user: Callable | None = None          # (user, scope=None) -> backend for that user's runtime, or None




def make_backend(settings, workspace, data, stack, say=None, scope=None, *, user=None):
    """Return a ``BackendSetup`` for the configured provider.

    Without a sandbox: local files, no prefix, no feature. With one, normal paths
    are remote and only ``/instructions/`` maps to the local workspace (skills and
    file memory); the feature tells the agent how to work in the sandbox.
    With ``user``, the local files shown are the shared folders and that user's own;
    without, all of them (``setup.for_user(name, scope)`` makes the backend for one user).
    With a ``scope`` (the user's current chat), the files Deep Agents offloads (large tool results,
    old history) go to ``/chat-files/``, the chat's own local folder, and without a sandbox that
    folder is also the working folder. ``settings`` is a validated ``config.SandboxSettings``;
    ``stack`` (an ExitStack) receives cleanup callbacks.
    """
    from deepagents.backends import CompositeBackend, FilesystemBackend

    from deep_agents_demo.features.sandbox.chat_files import (
        CHAT_FILES,
        ChatFilesBackend,
    )
    from deep_agents_demo.features.sandbox.local_filter import UserScopedBackend
    from deep_agents_demo.persistence.files import user_folder

    def chat_files(scope):
        return {f"{CHAT_FILES}/": ChatFilesBackend(workspace, scope)} if scope is not None else {}

    def local(name, scope=scope):
        files: Any = FilesystemBackend(root_dir=str(workspace), virtual_mode=True)
        files = files if name is None else UserScopedBackend(files, user_folder(name))
        if scope is None:
            return files
        return CompositeBackend(default=files, routes=chat_files(scope), artifacts_root=CHAT_FILES)

    if settings.provider == "none":
        return BackendSetup(local(user), for_user=local)
    try:
        provider = SANDBOXES.get(settings.provider)
    except KeyError:
        raise SettingsError(f"Unknown sandbox provider {settings.provider!r}") from None
    remote = provider(settings, data, stack, say or _quiet, scope)

    def routed(name, scope=scope):
        sandbox = remote.backend
        if scope is not None and hasattr(sandbox, "scoped"):
            sandbox = sandbox.scoped(scope)
        # ``local(name, None)`` is the plain local backend (the composite below adds the chat files).
        return CompositeBackend(default=sandbox, routes={"/instructions/": local(name, None), **chat_files(scope)},
                                artifacts_root=CHAT_FILES if scope is not None else "/")

    isolated = remote.openshell_skill and settings.isolation == "chat"
    return BackendSetup(routed(user), "/instructions",
                        sandbox_feature(remote.workdir, remote.openshell_skill, isolated), remote.workdir, routed)
