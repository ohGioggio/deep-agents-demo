"""Fake sandboxes and backends. Each one emulates a different set of operations."""
import base64
import re
import shlex

import grpc
from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse
from deepagents.backends.sandbox import BaseSandbox

ROOT = "/sandbox/alice/parks"


class ConvertingBackend:
    """Remembers uploads and commands; ``markdown`` is what a conversion writes (None: nothing).

    ``root`` is the folder relative paths in commands are in. ``scope`` is the ChatScope copy the
    factory handed over; ``calls`` records which chat every call was made for."""

    def __init__(self, scope=None, root=ROOT):
        self.files, self.commands, self.uploads, self.downloads, self.calls = {}, [], [], [], []
        self.exit_code, self.output, self.markdown = 0, "", b"# Title\n\ntext\n"
        self.scope, self.root, self.stat_size, self.agent_made = scope, root, None, set()
        self.live, self.move_to, self.find_exit = None, None, 0

    def _note(self, what):
        self.calls.append((what, self.scope.chat if self.scope else None))

    def upload_files(self, files):
        self._note("upload")
        self.uploads.append([path for path, _ in files])
        for path, content in files:
            self.files[path] = content
        if self.move_to is not None:  # the live chat changes while the upload runs
            self.live.chat = self.move_to
        return [FileUploadResponse(path=path, error=None) for path, _ in files]

    def download_files(self, paths):
        self._note("download")
        self.downloads.extend(paths)
        return [FileDownloadResponse(path=p, content=self.files.get(p), error=None if p in self.files else "file_not_found")
                for p in paths]

    def execute(self, command, *, timeout=None):
        self._note("execute")
        self.commands.append((command, timeout))
        if command.startswith("uv run"):
            words = shlex.split(command)
            if "markitdown" in words:  # PDF and HTML
                source = words[words.index("markitdown") + 1]
            else:  # Office files: python -c <code> source kind target
                source = words[words.index("-c") + 2]
            if self.exit_code == 0 and self.markdown is not None:
                self.files[f"{self.root}/{source}.md"] = self.markdown
            return ExecuteResponse(output=self.output, exit_code=self.exit_code, truncated=False)
        if command.startswith("stat -c %s -- "):
            relative = shlex.split(command)[-1]
            if self.stat_size is None and f"{self.root}/{relative}" not in self.files:
                return ExecuteResponse(output="stat: cannot statx: No such file", exit_code=1, truncated=False)
            size = self.stat_size if self.stat_size is not None else len(self.files[f"{self.root}/{relative}"])
            return ExecuteResponse(output=f"{size}\n", exit_code=0, truncated=False)
        match = re.fullmatch(r"head -c (\d+) -- (.+) \| base64 -w0", command)
        if match:
            data = self.files.get(f"{self.root}/{shlex.split(match.group(2))[0]}", b"")[:int(match.group(1))]
            return ExecuteResponse(output=base64.b64encode(data).decode(), exit_code=0, truncated=False)
        if command.startswith("find "):
            return ExecuteResponse(output="", exit_code=self.find_exit, truncated=False)
        if command.startswith("rm -f -- "):
            self.files.pop(f"{self.root}/{shlex.split(command)[-1]}", None)
            return ExecuteResponse(output="", exit_code=0, truncated=False)
        if command.startswith("[ -e "):
            relative = shlex.split(command)[2]
            exists = relative in self.agent_made or f"{self.root}/{relative}" in self.files
            return ExecuteResponse(output="", exit_code=17 if exists else 0, truncated=False)
        raise AssertionError(f"unexpected command {command!r}")


class DownloadOnlyBackend:
    """A sandbox: files exist only behind download_files, not on the local disk."""

    def __init__(self, files):
        self.files, self.asked = files, []

    def download_files(self, paths):
        self.asked += list(paths)
        return [FileDownloadResponse(path=p, content=self.files.get(p),
                                     error=None if p in self.files else "file_not_found") for p in paths]


def shell_reply(code=0, output=""):
    return ExecuteResponse(output=output, exit_code=code, truncated=False)


class FileOpsBackend:
    """A sandbox: files in a dict keyed by absolute path, commands recorded and emulated
    (``[ -e P ]``, ``ln -- A B``, ``rm -f -- P``, ``mkdir``); ``before_ln`` can race a writer."""

    def __init__(self, base="/b"):
        self.base, self.files, self.commands, self.fail_code, self.before_ln = base, {}, [], None, None
        self.dirs = set()

    def download_files(self, paths):
        return [FileDownloadResponse(path=p, content=self.files.get(p),
                                     error=None if p in self.files else "file_not_found") for p in paths]

    def upload_files(self, items):
        for path, data in items:
            self.files[path] = data
        return [FileUploadResponse(path=p, error=None) for p, _ in items]

    def _abs(self, rel):
        return f"{self.base}/{rel}"

    def execute(self, command, timeout=None):
        self.commands.append(command)
        if self.fail_code is not None:
            return shell_reply(self.fail_code, "sandbox down\nmore")
        words = shlex.split(command)
        if "ln" in words:
            i = words.index("ln")
            source, target = self._abs(words[i + 3]), self._abs(words[i + 4])
            if self.before_ln:
                self.before_ln(target)
            if target in self.files:
                return shell_reply(17)
            self.files[target] = self.files[source]
            if "rm" in words:  # a move: the source goes
                del self.files[source]
            return shell_reply(0)
        if "[" in words and "-d" in words:
            return shell_reply(20 if self._abs(words[words.index("-d") + 1]) in self.dirs else 0)
        if "[" in words and "-ef" in words:
            return shell_reply(1)
        if "[" in words:
            return shell_reply(17 if self._abs(words[words.index("-e") + 1]) in self.files else 0)
        if "rm" in words:
            self.files.pop(self._abs(words[-1]), None)
        return shell_reply()


class RecordingSandbox(BaseSandbox):
    """Records commands instead of running them."""

    def __init__(self):
        self.ran = []

    @property
    def id(self):
        return "fake"

    def execute(self, command, *, timeout=None):
        self.ran.append(command)
        return ExecuteResponse(output=f"ran: {command}", exit_code=0, truncated=False)

    def upload_files(self, files):
        return []

    def download_files(self, paths):
        return []


class FakeRpcError(grpc.RpcError):
    def __init__(self, code):
        self._code = code

    def code(self):
        return self._code
