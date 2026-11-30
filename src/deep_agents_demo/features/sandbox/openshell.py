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

    def with_scope(self, scope: ChatScope) -> "OpenShellBackend":
        """The same sandbox connection working for another ``ChatScope`` (one per user's runtime).
        The folders made so far are shared, so forgetting one forgets it for every scope."""
        other = OpenShellBackend(self._session, workdir=self._workdir, default_timeout=self._default_timeout,
                                 scope=scope, isolation=self._isolation)
        other._made, other._abi = self._made, self._abi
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
        return self._scope.folder(self._workdir) if self._jailed else self._workdir

    def maintenance(self, command, *, timeout=None):
        """Run a command unjailed (for the app's own housekeeping, never the agent's tools)."""
        return self._session.exec(
            ["bash", "-c", command], workdir=self._workdir, no_login_shell=True,
            timeout_seconds=timeout if timeout is not None else self._default_timeout,
        )

    def landlock_ok(self) -> bool:
        """Whether the sandbox kernel has Landlock. Only a successful probe is cached."""
        if self._abi is None:
            try:
                result = self.maintenance(probe_command())
                abi = int(result.stdout.strip().splitlines()[-1]) if result.exit_code == 0 else 0
            except (ValueError, IndexError, grpc.RpcError):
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
        return self._session.exec(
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

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses = []
        for path in paths:
            quoted = shlex.quote(path)
            command = f"if [ -d {quoted} ]; then exit {IS_DIRECTORY_EXIT}; fi; base64 -- {quoted}"
            try:
                result = self._exec(command)
            except Exception:
                responses.append(FileDownloadResponse(path=path, content=None, error="file_not_found"))
                continue
            if result.exit_code == 0:
                responses.append(FileDownloadResponse(
                    path=path, content=base64.b64decode(result.stdout), error=None))
            else:
                error = "is_directory" if result.exit_code == IS_DIRECTORY_EXIT else "file_not_found"
                responses.append(FileDownloadResponse(path=path, content=None, error=error))
        return responses


def connect(name, workspace="default", timeout_seconds=120):
    """Return ``(client, session)`` for an existing, ready sandbox.

    The sandbox must be created beforehand with the CLI and ``--policy``, so the
    agent never runs in a sandbox that lacks the project policy.
    """
    from openshell import SandboxClient, SandboxSession
    client = SandboxClient.from_active_cluster()
    try:
        client.get(name, workspace=workspace)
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
        ref = client.wait_ready(name, workspace=workspace, timeout_seconds=timeout_seconds)
    except BaseException:
        client.close()
        raise
    return client, SandboxSession(client, ref)
