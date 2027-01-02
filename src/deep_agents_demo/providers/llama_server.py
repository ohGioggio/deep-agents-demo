"""The embedding model on this computer: llama.cpp's ``llama-server``, started and stopped by the app.

It listens on 127.0.0.1 only, on a free port, with a key made for this run, and gets none of the
app's own keys. It starts without waiting, so the chat opens at once; the first search waits for it.
"""
import atexit
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from openai import DefaultHttpxClient, OpenAI

from deep_agents_demo.config import SettingsError

READY_SECONDS = 60  # loading the model takes about 3 s; a cold disk or a busy computer takes longer
STARTS = 2          # the first one, and once more if it stopped by itself
PASSED_ON = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LOCALAPPDATA",
             "CUDA_PATH", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")


class LocalModelError(RuntimeError):
    """The local model can't answer; the message is written for the user."""


def find_program(given: str | None) -> str:
    """The llama-server to run: the one set, else on PATH, else the one Unsloth installs."""
    if given:
        if Path(given).expanduser().is_file():
            return str(Path(given).expanduser())
        raise SettingsError(f"LLAMA_SERVER: there is no file {given}")
    home = Path.home() / ".unsloth" / "llama.cpp"
    places = (home / "build/bin/Release/llama-server.exe", home / "build/bin/llama-server", home / "llama-server")
    found = shutil.which("llama-server") or next((str(p) for p in places if p.is_file()), None)
    if found is None:
        raise SettingsError("EMBEDDING_PROVIDER=local needs llama.cpp's llama-server, and none was found. "
                            "Install llama.cpp, or set LLAMA_SERVER to the program.")
    return found


def _environment(key: str) -> dict[str, str]:
    return {**{name: os.environ[name] for name in PASSED_ON if name in os.environ}, "LLAMA_API_KEY": key}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def has_card(program: str) -> bool:
    """Whether this llama.cpp sees a graphics card it can use."""
    try:
        run = subprocess.run([program, "--list-devices"], capture_output=True, text=True, errors="replace",
                             timeout=30, env=_environment(""), stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return False
    lines = [line.strip() for line in (run.stdout + run.stderr).partition("Available devices:")[2].splitlines()]
    return any(line and line != "(none)" for line in lines)


def _end_with_app(process: subprocess.Popen):
    """Windows: the program also ends when the app is killed. Returns what must stay referenced."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (64-bit): 144 bytes, LimitFlags at byte 16
    limits = (ctypes.c_uint32 * 36)()
    limits[4] = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    job = kernel.CreateJobObjectW(None, None)
    if job and kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        kernel.AssignProcessToJobObject(job, int(vars(process)["_handle"]))
    return job  # never closed here: Windows closes it when the app ends, however it ends


class LlamaServer:
    """Runs the program and passes requests on: it stands where the OpenAI client does
    (``client.embeddings.create``)."""

    def __init__(self, program: str, model_file: str, device: str = "auto", timeout: float | None = None,
                 ready_seconds: float = READY_SECONDS):
        self.command = [program, "-m", model_file, "--embedding", "--offline", "--no-webui",
                        "-c", "8192", "-b", "2048", "-ub", "2048"]
        if device == "cpu":
            self.command += ["--device", "none"]
        self.timeout, self.ready_seconds = timeout, ready_seconds
        self.embeddings = self
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._client: OpenAI | None = None
        self._ready = self._closed = False
        self._starts = 0
        self._began = 0.0
        self._job = None
        self._log = tempfile.TemporaryFile()  # only its last line is read, when the start fails
        atexit.register(self.close)  # for a caller that forgets

    def start(self) -> None:
        """Start the program without waiting for it. A failure is reported by the first request."""
        with self._lock:
            try:
                self._start()
            except LocalModelError:
                pass

    def _start(self) -> None:
        if self._closed:
            raise LocalModelError("the local embedding model was closed")
        if self._process is not None and self._process.poll() is None:
            return
        if self._starts >= STARTS:
            raise LocalModelError(f"the local embedding model stopped by itself ({self._last_line()}); "
                                  "start the app again to retry")
        self._starts += 1
        self._ready = False
        key, port = secrets.token_urlsafe(24), _free_port()
        # Its own group: Ctrl+C in the chat stops a reply, not the model.
        group: dict[str, Any] = {"start_new_session": True}
        if sys.platform == "win32":
            group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        try:
            self._process = subprocess.Popen([*self.command, "--host", "127.0.0.1", "--port", str(port)],
                                             stdin=subprocess.DEVNULL, stdout=self._log, stderr=self._log,
                                             env=_environment(key), **group)
        except OSError as error:
            raise LocalModelError(f"llama-server could not start ({error})") from None
        self._job = _end_with_app(self._process)
        self._began = time.monotonic()
        if self._client is not None:
            self._client.close()
        limits: dict[str, Any] = {} if self.timeout is None else {"timeout": self.timeout}
        self._client = OpenAI(api_key=key, base_url=f"http://127.0.0.1:{port}/v1", max_retries=0,
                              http_client=DefaultHttpxClient(trust_env=False, **limits), **limits)  # never a proxy
        self._health = f"http://127.0.0.1:{port}/health"

    def _last_line(self) -> str:
        self._log.seek(0, os.SEEK_END)
        self._log.seek(max(0, self._log.tell() - 4000))
        lines = [line.strip() for line in self._log.read().decode("utf-8", "replace").splitlines() if line.strip()]
        return lines[-1][:200] if lines else "no message"

    def _answering(self) -> OpenAI:
        """The client of a running, loaded model; waits for it, and starts it if it isn't running."""
        import httpx
        with self._lock:
            self._start()
            process, client = self._process, self._client
            assert process is not None and client is not None
            while not self._ready:
                if process.poll() is not None:
                    raise LocalModelError(f"llama-server stopped while loading the model ({self._last_line()})")
                try:
                    self._ready = httpx.get(self._health, timeout=2, trust_env=False).status_code == 200
                except httpx.HTTPError:
                    pass
                if not self._ready:
                    if time.monotonic() - self._began > self.ready_seconds:
                        raise LocalModelError(f"the local embedding model was not ready in {self.ready_seconds:.0f} s")
                    time.sleep(0.1)
            return client

    def create(self, **request):
        return self._answering().embeddings.create(**request)

    def _stop(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(5)

    def close(self) -> None:
        atexit.unregister(self.close)
        self._closed = True  # no new start from here on
        self._stop()  # first, so that a request waiting for the model gives the lock back
        with self._lock:
            self._stop()
            if self._client is not None:
                self._client.close()
            self._log.close()


def local_server(settings, timeout: float | None = None) -> LlamaServer:
    """From ``config.EmbeddingSettings``: checks the program, the file and the device first."""
    program = find_program(settings.server_program)
    if not Path(settings.model_file).is_file():
        raise SettingsError(f"EMBEDDING_MODEL_FILE: there is no file {settings.model_file}")
    if settings.device == "gpu" and not has_card(program):
        raise SettingsError("EMBEDDING_DEVICE=gpu, but this llama.cpp sees no graphics card. Use auto or cpu.")
    return LlamaServer(program, settings.model_file, settings.device, timeout)
