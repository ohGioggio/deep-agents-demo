"""Deep Agents backend that runs commands in a local NVIDIA OpenShell sandbox.

Isolation comes from the sandbox policy (policy.yaml), enforced by the kernel
and the OpenShell network proxy, not from instructions in the prompt.

BaseSandbox implements read, write, edit, ls, grep and glob as shell commands
run through ``execute``, so only execution and file transfer are needed here.
Adapted from langchain-ai/openshell-deepagent for the openshell 0.1 SDK, where
every gateway call is scoped to a workspace.
"""
import base64
import hashlib
import posixpath
import shlex
import threading
import time
import uuid

import grpc
from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

from deep_agents_demo.features.sandbox.jail import (
    NO_CHAT,
    NO_LANDLOCK,
    jail_command,
    probe_command,
)
from deep_agents_demo.features.sandbox.scope import ChatScope

IS_DIRECTORY_EXIT = 3
UPLOAD_CHUNK = 2 * 1024 * 1024  # bytes per gRPC message when uploading a file
USER_MARKER = ".chat-folders"  # in each user's folder: "this is a chat-folders user folder"
# Gateway errors after which the connection is dropped, so the next call makes a new one.
LOST_CODES = (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.FAILED_PRECONDITION)


class IsolationUnavailable(Exception):
    """The sandbox can't confine commands to a chat folder."""


class OpenShellBackend(BaseSandbox):
    """Wrap an open ``openshell.SandboxSession``."""

    def __init__(self, session, *, workdir="/sandbox", default_timeout=120,
                 scope: ChatScope | None = None, isolation: str = "none"):
        self._session = session
        self._workdir = workdir
        self._default_timeout = default_timeout
        self._scope = scope
        self._isolation = isolation
        self._made: set[str] = set()
        self._abi: int | None = None
        self.lost = threading.Event()  # the gateway or sandbox became unavailable

    def with_scope(self, scope: ChatScope) -> "OpenShellBackend":
        """The same sandbox connection working for another ``ChatScope`` (one per user's runtime).
        The folders made so far are shared, so forgetting one forgets it for every scope."""
        other = OpenShellBackend(self._session, workdir=self._workdir, default_timeout=self._default_timeout,
                                 scope=scope, isolation=self._isolation)
        other._made, other._abi, other.lost = self._made, self._abi, self.lost
        return other

    def forget_folder(self, folder: str) -> None:
        """A folder made earlier was moved or removed: make it again on next use."""
        self._made.discard(folder)

    @property
    def id(self) -> str:
        return self._session.id

    @property
    def _jailed(self) -> bool:
        return self._isolation == "chat" and self._scope is not None

    def maintenance_execute(self, command, *, timeout=None) -> ExecuteResponse:
        """``maintenance`` for app housekeeping, as an ``ExecuteResponse`` (never offered to the agent)."""
        result = self.maintenance(command, timeout=timeout)
        output = result.stdout
        if result.stderr:
            output = f"{output}\n{result.stderr}" if output else result.stderr
        return ExecuteResponse(output=output, exit_code=result.exit_code, truncated=False)

    def workdir_now(self) -> str:
        """The current chat folder, or the plain working directory when not isolating."""
        return self._scope.folder(self._workdir) if self._jailed and self._scope is not None else self._workdir

    def maintenance(self, command, *, timeout=None):
        """Run a command unjailed (for the app's own housekeeping, never the agent's tools)."""
        return self._session_exec(
            ["bash", "-c", command], workdir=self._workdir, no_login_shell=True,
            timeout_seconds=timeout if timeout is not None else self._default_timeout,
        )

    def _session_exec(self, argv, **kwargs):
        """Every call to the gateway: one that finds it unavailable marks the connection lost.
        The failed command is not run again, as it may have run."""
        try:
            return self._session.exec(argv, **kwargs)
        except grpc.RpcError as error:
            code = getattr(error, "code", None)
            if callable(code) and code() in LOST_CODES:
                self.lost.set()
            raise

    def landlock_ok(self) -> bool:
        """Whether the sandbox kernel has Landlock. Only a successful probe is cached.
        A probe that could not run (a gateway error) raises: it says nothing about Landlock."""
        if self._abi is None:
            try:
                result = self.maintenance(probe_command())
                abi = int(result.stdout.strip().splitlines()[-1]) if result.exit_code == 0 else 0
            except (ValueError, IndexError):
                abi = 0
            if abi >= 1:
                self._abi = abi
            return False if abi < 1 else True
        return True

    def ensure_folder(self) -> None:
        """Create the current chat folder (once per folder per connection)."""
        folder = self.workdir_now()
        if folder in self._made:
            return
        quoted = shlex.quote(folder)
        marker = shlex.quote(f"{posixpath.dirname(folder)}/{USER_MARKER}")
        result = self.maintenance(
            f'mkdir -p -- {quoted} && [ "$(realpath -- {quoted})" = {quoted} ] && touch -- {marker}')
        if result.exit_code != 0:
            raise IsolationUnavailable(
                f"Could not create {folder} as a real folder: {(result.stderr or result.stdout).strip()}")
        self._made.add(folder)

    def _exec(self, command, *, stdin=None, timeout=None):
        try:
            folder = self.workdir_now()
        except ValueError as error:
            raise IsolationUnavailable(str(error)) from None
        if self._isolation == "chat":
            if self._scope is None:
                raise IsolationUnavailable(NO_CHAT)
            if not self.landlock_ok():
                raise IsolationUnavailable(NO_LANDLOCK)
            self.ensure_folder()
            command = jail_command(command, folder)
        # Jailed commands start in "/" and the jail moves into the folder once restricted.
        return self._session_exec(
            ["bash", "-c", command], workdir="/" if self._isolation == "chat" else folder, stdin=stdin,
            no_login_shell=True, timeout_seconds=timeout if timeout is not None else self._default_timeout,
        )

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        from openshell import SandboxError
        try:
            result = self._exec(command, timeout=timeout)
        except IsolationUnavailable as error:
            return ExecuteResponse(output=str(error), exit_code=1, truncated=False)
        except (grpc.RpcError, SandboxError) as error:
            # Report gateway failures to the agent instead of ending the run.
            return ExecuteResponse(output=f"OpenShell error: {error}", exit_code=1, truncated=False)
        output = result.stdout
        if result.stderr:
            output = f"{output}\n{result.stderr}" if output else result.stderr
        return ExecuteResponse(output=output, exit_code=result.exit_code, truncated=False)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses = []
        for path, content in files:
            if not path.startswith("/"):
                responses.append(FileUploadResponse(path=path, error="invalid_path"))
                continue
            error = self._upload(path, content)
            responses.append(FileUploadResponse(path=path, error=error))
        return responses

    def _upload(self, path: str, content: bytes) -> str | None:
        """Send ``content`` in chunks to a temporary file beside ``path`` (one gRPC message each,
        all jailed like every command), check its SHA-256 there, and only then move it over ``path``
        (overwriting, as the agent's write tool needs; ``-T`` makes a directory at ``path`` an error).
        Returns None, or the error; a failed upload leaves ``path`` as it was and removes the
        temporary file."""
        temp = f"{path}.part-{uuid.uuid4().hex[:8]}"
        quoted, target = shlex.quote(temp), shlex.quote(path)
        chunks = [content[i:i + UPLOAD_CHUNK] for i in range(0, len(content), UPLOAD_CHUNK)] or [b""]
        error = "permission_denied"
        try:
            for index, chunk in enumerate(chunks):
                command = (f"mkdir -p -- {shlex.quote(path.rsplit('/', 1)[0] or '/')} && cat > {quoted}"
                           if index == 0 else f"cat >> {quoted}")
                if self._exec(command, stdin=chunk).exit_code != 0:
                    raise OSError("chunk failed")
            check = self._exec(f"sha256sum -- {quoted}")
            words = check.stdout.split()
            if check.exit_code != 0 or not words or words[0] != hashlib.sha256(content).hexdigest():
                raise OSError("digest mismatch")
            if self._exec(f"mv -f -T -- {quoted} {target}").exit_code != 0:
                raise OSError("move failed")
            return None
        except IsolationUnavailable:
            return error
        except Exception:
            pass
        try:
            self._exec(f"rm -f -- {quoted}")
        except Exception:
            pass
        return error

    def file_size(self, path: str) -> int | None:
        """The size of a sandbox file in bytes, or None when it can't be told (the download says why)."""
        try:
            result = self._exec(f"stat -L -c %s -- {shlex.quote(path)}")
            return int(result.stdout.strip()) if result.exit_code == 0 else None
        except Exception:
            return None

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses = []
        for path in paths:
            content, error = self._download(path)
            responses.append(FileDownloadResponse(path=path, content=content, error=error))
        return responses

    def _download(self, path: str) -> tuple[bytes | None, str | None]:
        """(content, None) or (None, why). ``file_not_found`` only when the command ran and
        found no file: anything else would send the agent to write it again."""
        quoted = shlex.quote(path)
        command = f"if [ -d {quoted} ]; then exit {IS_DIRECTORY_EXIT}; fi; base64 -- {quoted}"
        try:
            result = self._exec(command)
            if result.exit_code == 0:
                return base64.b64decode(result.stdout), None
        except IsolationUnavailable as error:
            return None, str(error)
        except Exception as error:
            return None, f"OpenShell error: {error}"
        if result.exit_code == IS_DIRECTORY_EXIT:
            return None, "is_directory"
        said = (result.stderr or "").strip()
        if "No such file" in said or "Not a directory" in said:
            return None, "file_not_found"
        if "Permission denied" in said:
            return None, "permission_denied"
        return None, f"the sandbox could not read it ({said[-200:] or f'exit code {result.exit_code}'})"


# Restarting a sandbox stuck in Error is tried once per process for each (workspace, name). The lock
# is held for the whole recovery, so a parallel caller waits for it and then sees the result.
_error_recovery_lock = threading.Lock()
_error_recovery_tried: set[tuple[str, str]] = set()


def _reset_error_recovery():
    """Forget which sandboxes were tried (for tests)."""
    with _error_recovery_lock:
        _error_recovery_tried.clear()


def _error_state_message(name):
    return (f"Sandbox {name!r} is in an error state (usually after Windows shuts down). Fix: in WSL run "
            f"`openshell sandbox stop {name} && openshell sandbox start {name}` — your files are kept")


def _wait_for_phase(client, name, workspace, done, timeout_seconds):
    """Read the sandbox's phase about once a second until ``done(phase)``; False at the deadline."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        if done(client.get(name, workspace=workspace).phase):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(1)


def _recover_from_error(client, name, workspace, timeout_seconds, say, openshell_pb2):
    """Stop and start a sandbox in the Error phase (the caller holds the lock). True once tried."""
    key = (workspace, name)
    if key in _error_recovery_tried:
        raise RuntimeError(_error_state_message(name))
    _error_recovery_tried.add(key)
    if say:
        say("The sandbox was in an error state after a restart; restarting it (your files are kept)…")
    stuck = (openshell_pb2.SANDBOX_PHASE_ERROR, openshell_pb2.SANDBOX_PHASE_STOPPING)
    try:
        client.stop(name, workspace=workspace)
        if not _wait_for_phase(client, name, workspace, lambda phase: phase not in stuck, timeout_seconds):
            raise RuntimeError(_error_state_message(name))
        client.start(name, workspace=workspace)
        if not _wait_for_phase(client, name, workspace,
                               lambda phase: phase == openshell_pb2.SANDBOX_PHASE_READY, timeout_seconds):
            raise RuntimeError(_error_state_message(name))
    except grpc.RpcError:
        raise RuntimeError(_error_state_message(name)) from None
    return True


def connect(name, workspace="default", timeout_seconds=120, say=None):
    """Return ``(client, session)`` for an existing, ready sandbox.

    The sandbox must be created beforehand with the CLI and ``--policy``, so the
    agent never runs in a sandbox that lacks the project policy. One in the Error
    phase (the gateway leaves it so after a Windows shutdown) is stopped and started
    once per process; if that does not help, the error names the command to run.
    """
    from openshell import SandboxClient, SandboxError, SandboxSession
    from openshell._proto import openshell_pb2
    client = SandboxClient.from_active_cluster()
    recovering = False
    try:
        ref = client.get(name, workspace=workspace)
    except grpc.RpcError as error:
        client.close()
        if error.code() == grpc.StatusCode.NOT_FOUND:
            raise ValueError(
                f"OpenShell sandbox {name!r} not found in workspace {workspace!r}. Create it with: "
                f"docker build -t deep-agents-demo-sandbox:0.1 sandbox/ && "
                f"openshell sandbox create --name {name} --from deep-agents-demo-sandbox:0.1 "
                f"--policy policy.yaml --detach"
            ) from None
        raise
    try:
        if getattr(ref, "phase", None) == openshell_pb2.SANDBOX_PHASE_ERROR:
            with _error_recovery_lock:
                # Another caller may have recovered it while this one waited for the lock.
                if getattr(client.get(name, workspace=workspace), "phase", None) == openshell_pb2.SANDBOX_PHASE_ERROR:
                    recovering = _recover_from_error(client, name, workspace, timeout_seconds, say, openshell_pb2)
        ref = client.wait_ready(name, workspace=workspace, timeout_seconds=timeout_seconds)
    except SandboxError:
        client.close()
        # A sandbox already tried (by this call or an earlier one) gets the fix command, whatever phase it is in now.
        if recovering or (workspace, name) in _error_recovery_tried:
            raise RuntimeError(_error_state_message(name)) from None
        raise
    except BaseException:
        client.close()
        raise
    return client, SandboxSession(client, ref)
