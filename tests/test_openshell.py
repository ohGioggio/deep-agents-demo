"""OpenShell backend tests with a fake SDK session (no gateway needed)."""
import base64
import contextlib
import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import grpc
from openshell import ExecResult

from deep_agents_demo.features.sandbox import openshell as openshell_backend
from deep_agents_demo.features.sandbox.feature import sandbox_feature
from deep_agents_demo.features.sandbox.openshell import OpenShellBackend
from deep_agents_demo.features.sandbox.providers import (
    LazySandbox,
    clear_sandbox,
    make_backend,
)

POLICY = Path(__file__).resolve().parents[1] / "policy.yaml"


class FakeRpcError(grpc.RpcError):
    def __init__(self, code):
        self._code = code

    def code(self):
        return self._code


def session_returning(*results):
    session = Mock(id="sbx-1")
    session.exec.side_effect = list(results)
    return session


class ExecuteTests(unittest.TestCase):
    def test_runs_bash_in_workdir_with_default_timeout(self):
        session = session_returning(ExecResult(exit_code=0, stdout="hi\n", stderr=""))
        response = OpenShellBackend(session, workdir="/sandbox", default_timeout=120).execute("echo hi")
        self.assertEqual((response.output, response.exit_code), ("hi\n", 0))
        args, kwargs = session.exec.call_args
        self.assertEqual(args[0], ["bash", "-c", "echo hi"])
        self.assertEqual((kwargs["workdir"], kwargs["timeout_seconds"]), ("/sandbox", 120))

    def test_merges_stderr_and_honours_timeout(self):
        session = session_returning(ExecResult(exit_code=2, stdout="out", stderr="err"))
        response = OpenShellBackend(session).execute("false", timeout=5)
        self.assertEqual((response.output, response.exit_code), ("out\nerr", 2))
        self.assertEqual(session.exec.call_args.kwargs["timeout_seconds"], 5)

    def test_gateway_error_becomes_failed_command(self):
        session = Mock()
        session.exec.side_effect = FakeRpcError(grpc.StatusCode.UNAVAILABLE)
        response = OpenShellBackend(session).execute("ls")
        self.assertEqual(response.exit_code, 1)
        self.assertIn("OpenShell error", response.output)

    def test_id_comes_from_session(self):
        self.assertEqual(OpenShellBackend(Mock(id="sbx-1")).id, "sbx-1")


MIB = 1024 * 1024


class UploadSession:
    """A sandbox that keeps what ``cat``, ``cat >>`` and ``mv -f -T`` write, and answers ``sha256sum``.

    ``existing``: a file already at the target. ``directory``: the target is a directory, so ``mv -T``
    cannot replace it and fails."""
    id = "sbx"

    def __init__(self, corrupt=False, fail_on=None, existing=None, directory=False):
        self.calls, self.corrupt, self.fail_on, self.data = [], corrupt, fail_on, b""
        self.final, self.directory = existing, directory

    def exec(self, argv, *, stdin=None, **_):
        command = argv[2]
        self.calls.append((command, stdin))
        if self.fail_on and self.fail_on in command and not command.startswith("rm "):
            return ExecResult(exit_code=1, stdout="", stderr="denied")
        if " cat > " in command:
            self.data = stdin
        elif command.startswith("cat >> "):
            self.data += stdin
        elif command.startswith("mv -f -T -- "):
            if self.directory:
                return ExecResult(exit_code=1, stdout="", stderr="mv: cannot overwrite directory")
            self.final, self.data = self.data, None  # overwrites whatever was at the target
        elif command.startswith("rm -f"):
            self.data = None
        elif command.startswith("sha256sum"):
            data = (self.data or b"") + (b"!" if self.corrupt else b"")
            return ExecResult(exit_code=0, stdout=hashlib.sha256(data).hexdigest() + "  x", stderr="")
        return ExecResult(exit_code=0, stdout="", stderr="")


class FileTransferTests(unittest.TestCase):
    def test_upload_checks_the_temp_file_then_moves_it_into_place(self):
        session = UploadSession()
        [response] = OpenShellBackend(session).upload_files([("/sandbox/a b/x.py", b"print(1)")])
        self.assertIsNone(response.error)
        first, check, move = session.calls
        self.assertRegex(first[0], r"^mkdir -p -- '/sandbox/a b' && cat > '/sandbox/a b/x\.py\.part-[0-9a-f]+'$")
        self.assertEqual(first[1], b"print(1)")
        temp = first[0].split("cat > ")[1]
        self.assertEqual(check[0], f"sha256sum -- {temp}")
        self.assertEqual(move[0], f"mv -f -T -- {temp} '/sandbox/a b/x.py'")
        self.assertEqual(session.final, b"print(1)")
        self.assertEqual(len(session.calls), 3)  # nothing else: no confirmation, no removal

    def test_writing_over_an_existing_file_replaces_it(self):
        session = UploadSession(existing=b"old")
        [response] = OpenShellBackend(session).upload_files([("/sandbox/x.py", b"print(1)")])
        self.assertIsNone(response.error)
        self.assertEqual(session.final, b"print(1)")
        self.assertTrue(session.calls[-1][0].startswith("mv -f -T -- "))

    def test_write_tool_overwrites_an_existing_sandbox_file(self):
        session = UploadSession(existing=b"old")
        result = OpenShellBackend(session).write("/sandbox/x.py", "new\n")
        self.assertIsNone(result.error)
        self.assertEqual(session.final, b"new\n")

    def test_a_directory_at_the_target_is_an_error_and_the_temp_file_goes(self):
        session = UploadSession(directory=True)
        [response] = OpenShellBackend(session).upload_files([("/sandbox/x", b"data")])
        self.assertIsNotNone(response.error)
        commands = [c for c, _ in session.calls]
        self.assertTrue(commands[2].startswith("mv -f -T -- "))
        self.assertTrue(commands[-1].startswith("rm -f -- "))
        self.assertIsNone(session.data)
        self.assertIsNone(session.final)

    def test_upload_sends_2_mib_chunks_in_order(self):
        content = b"a" * (2 * MIB) + b"b" * (2 * MIB) + b"c" * MIB
        session = UploadSession()
        [response] = OpenShellBackend(session).upload_files([("/sandbox/big.bin", content)])
        self.assertIsNone(response.error)
        commands = [c for c, _ in session.calls]
        self.assertTrue(commands[0].startswith("mkdir -p -- /sandbox && cat > "))
        self.assertEqual([c.startswith("cat >> ") for c in commands[1:3]], [True, True])
        self.assertTrue(commands[3].startswith("sha256sum -- "))
        self.assertTrue(commands[4].startswith("mv -f -T -- "))
        self.assertEqual([len(s) for _, s in session.calls[:3]], [2 * MIB, 2 * MIB, MIB])
        self.assertEqual(session.final, content)

    def test_an_empty_file_is_one_empty_chunk(self):
        session = UploadSession()
        [response] = OpenShellBackend(session).upload_files([("/sandbox/e", b"")])
        self.assertIsNone(response.error)
        self.assertEqual(session.calls[0][1], b"")
        self.assertEqual(len(session.calls), 3)

    def test_a_digest_mismatch_is_an_upload_error_and_the_temp_file_goes(self):
        session = UploadSession(corrupt=True)
        [response] = OpenShellBackend(session).upload_files([("/sandbox/x.py", b"print(1)")])
        self.assertEqual(response.error, "permission_denied")
        commands = [c for c, _ in session.calls]
        self.assertFalse(any(c.startswith("mv ") for c in commands))
        self.assertTrue(commands[-1].startswith("rm -f -- "))
        self.assertIsNone(session.final)

    def test_a_failed_chunk_stops_the_upload_without_moving_it(self):
        session = UploadSession(fail_on="cat >> ")
        content = b"a" * (3 * MIB)
        [response] = OpenShellBackend(session).upload_files([("/sandbox/x.bin", content)])
        self.assertEqual(response.error, "permission_denied")
        commands = [c for c, _ in session.calls]
        self.assertFalse(any(c.startswith(("mv ", "sha256sum")) for c in commands))
        self.assertTrue(commands[-1].startswith("rm -f -- "))

    def test_upload_rejects_relative_path_and_reports_failures(self):
        session = session_returning(ExecResult(exit_code=1, stdout="", stderr="denied"))
        relative, denied = OpenShellBackend(session).upload_files([("x.py", b""), ("/etc/x", b"")])
        self.assertEqual((relative.error, denied.error), ("invalid_path", "permission_denied"))

    def test_download_decodes_and_maps_errors(self):
        encoded = base64.b64encode(b"data" * 40).decode()
        wrapped = "\n".join(encoded[i:i + 76] for i in range(0, len(encoded), 76)) + "\n"
        session = session_returning(
            ExecResult(exit_code=0, stdout=wrapped, stderr=""),
            ExecResult(exit_code=openshell_backend.IS_DIRECTORY_EXIT, stdout="", stderr=""),
            ExecResult(exit_code=1, stdout="", stderr="No such file"),
        )
        ok, directory, missing = OpenShellBackend(session).download_files(["/a", "/b", "/c"])
        self.assertEqual(ok.content, b"data" * 40)
        self.assertEqual((directory.error, missing.error), ("is_directory", "file_not_found"))


class LocalBashSession:
    """Runs sandbox commands with the host's bash, standing in for a Linux sandbox."""
    id = "local"

    def exec(self, command, *, workdir=None, stdin=None, timeout_seconds=None, **_):
        import subprocess
        done = subprocess.run(command, cwd=workdir, input=stdin, capture_output=True,
                              timeout=timeout_seconds)
        return ExecResult(exit_code=done.returncode, stdout=done.stdout.decode(errors="replace"),
                          stderr=done.stderr.decode(errors="replace"))


@unittest.skipUnless(sys.platform == "linux" and shutil.which("bash") and shutil.which("python3"),
                     "needs Linux with bash and python3, like the sandbox image")
class BaseSandboxRoundTripTests(unittest.TestCase):
    """Deep Agents' file tools run as shell commands through execute()."""

    def test_write_read_edit_ls_grep(self):
        with tempfile.TemporaryDirectory() as root:
            backend = OpenShellBackend(LocalBashSession(), workdir=root)
            path = f"{root}/pkg/hello.py"
            self.assertIsNone(backend.write(path, "print('hello')\n").error)
            self.assertIn("print('hello')", str(backend.read(path).file_data))
            self.assertIsNone(backend.edit(path, "hello", "sandbox").error)
            self.assertEqual(backend.execute(f"python3 {path}").output.strip(), "sandbox")
            self.assertIn(path, str(backend.ls(f"{root}/pkg")))
            self.assertIn(path, str(backend.grep("sandbox", path=root)))
            [download] = backend.download_files([path])
            self.assertEqual(download.content, b"print('sandbox')\n")


class ClearSandboxTests(unittest.TestCase):
    def test_refuses_unsafe_workdirs(self):
        for workdir in (None, "", "/", "//", "relative/dir"):
            with self.assertRaises(ValueError):
                clear_sandbox(Mock(), workdir)

    def test_reports_counts_and_failures(self):
        backend = Mock()
        backend.execute.return_value = Mock(exit_code=0, output="5 2\n")
        self.assertEqual(clear_sandbox(backend, "/sandbox"), (5, 2))
        self.assertIn("W=/sandbox", backend.execute.call_args.args[0])
        backend.execute.return_value = Mock(exit_code=3, output="missing working directory")
        with self.assertRaisesRegex(RuntimeError, "missing working directory"):
            clear_sandbox(backend, "/sandbox")

    def test_refuses_unsafe_tmpdir(self):
        with self.assertRaises(ValueError):
            clear_sandbox(Mock(), "/sandbox", tmpdir="/")

    # These tests run the real script, so they point it at a private fake /tmp:
    # never let a test clear the host's real temp directory.
    @unittest.skipUnless(sys.platform == "linux" and shutil.which("bash"), "needs Linux bash")
    def test_empties_workdir_and_user_tmp_entries(self):
        with tempfile.TemporaryDirectory() as root:
            workdir, tmp = Path(root) / "sandbox", Path(root) / "tmp"
            (workdir / ".cache/uv").mkdir(parents=True)
            (workdir / "venv/bin").mkdir(parents=True)
            (workdir / "plot.png").write_bytes(b"png")
            (workdir / ".cache/uv/wheel").write_bytes(b"x")
            (tmp / "clone/.git").mkdir(parents=True)
            (tmp / "uv.lock").write_bytes(b"")
            backend = OpenShellBackend(LocalBashSession(), workdir=str(workdir))
            self.assertEqual(clear_sandbox(backend, str(workdir), tmpdir=str(tmp)), (3, 2))
            self.assertTrue(workdir.is_dir())
            self.assertEqual(list(workdir.iterdir()), [])
            self.assertTrue(tmp.is_dir())
            self.assertEqual(list(tmp.iterdir()), [])

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("bash"), "needs Linux bash")
    def test_keeps_workdir_that_lives_inside_tmp(self):
        with tempfile.TemporaryDirectory() as root:
            tmp = Path(root) / "tmp"
            workdir = tmp / "agent/work"
            (workdir / "out").mkdir(parents=True)
            (tmp / "scratch.txt").write_bytes(b"x")
            backend = OpenShellBackend(LocalBashSession(), workdir=str(workdir))
            self.assertEqual(clear_sandbox(backend, str(workdir), tmpdir=str(tmp)), (1, 1))
            self.assertTrue(workdir.is_dir())
            self.assertEqual(list(workdir.iterdir()), [])
            self.assertEqual(sorted(p.name for p in tmp.iterdir()), ["agent"])


class ConnectTests(unittest.TestCase):
    def test_missing_sandbox_explains_how_to_create_it(self):
        client = Mock()
        client.get.side_effect = FakeRpcError(grpc.StatusCode.NOT_FOUND)
        with patch("openshell.SandboxClient.from_active_cluster", return_value=client):
            with self.assertRaisesRegex(ValueError, "--policy policy.yaml"):
                openshell_backend.connect("demo", "default")
        client.close.assert_called_once()

    def test_connects_to_ready_sandbox_in_workspace(self):
        client = Mock()
        ref = Mock(id="sbx-1", workspace="team")
        client.wait_ready.return_value = ref
        with patch("openshell.SandboxClient.from_active_cluster", return_value=client):
            _, session = openshell_backend.connect("demo", "team")
        client.get.assert_called_once_with("demo", workspace="team")
        self.assertEqual(session.id, "sbx-1")


class ErrorPhaseTests(unittest.TestCase):
    def setUp(self):
        openshell_backend._reset_error_recovery()
        self.addCleanup(openshell_backend._reset_error_recovery)
        for target in ("time.sleep",):
            patcher = patch(f"deep_agents_demo.features.sandbox.openshell.{target}")
            patcher.start()
            self.addCleanup(patcher.stop)

    def _client(self, *phases):
        """A fake whose get() returns the phases in turn (the last one repeats)."""
        client = Mock()
        sequence = list(phases)
        def get(name, workspace):
            phase = sequence.pop(0) if len(sequence) > 1 else sequence[0]
            return Mock(id="sbx-1", workspace=workspace, phase=phase)
        client.get.side_effect = get
        client.wait_ready.return_value = Mock(id="sbx-1", workspace="default")
        return client

    def _connect(self, client, say=None, timeout_seconds=120):
        with patch("openshell.SandboxClient.from_active_cluster", return_value=client):
            return openshell_backend.connect("demo", "default", timeout_seconds=timeout_seconds, say=say)

    def test_error_phase_waits_for_each_step_then_recovers(self):
        from openshell._proto import openshell_pb2 as pb
        client = self._client(pb.SANDBOX_PHASE_ERROR,  # connect's own read
                              pb.SANDBOX_PHASE_ERROR,  # the re-read under the lock
                              pb.SANDBOX_PHASE_ERROR, pb.SANDBOX_PHASE_ERROR, pb.SANDBOX_PHASE_STOPPED,
                              pb.SANDBOX_PHASE_STOPPED, pb.SANDBOX_PHASE_PROVISIONING, pb.SANDBOX_PHASE_READY)
        order = []
        client.stop.side_effect = lambda *a, **k: order.append("stop")
        client.start.side_effect = lambda *a, **k: order.append("start")
        notes = []
        _, session = self._connect(client, say=notes.append)
        self.assertEqual(order, ["stop", "start"])
        self.assertEqual(session.id, "sbx-1")
        self.assertIn("your files are kept", notes[0])

    def test_stuck_in_error_after_stop_gives_the_fix_and_does_not_loop(self):
        from openshell._proto import openshell_pb2 as pb
        client = self._client(pb.SANDBOX_PHASE_ERROR)
        clock = iter(range(0, 1000, 50))
        with patch("deep_agents_demo.features.sandbox.openshell.time.monotonic", side_effect=lambda: next(clock)):
            with self.assertRaisesRegex(RuntimeError, "openshell sandbox stop demo && openshell sandbox start demo"):
                self._connect(client)
        with self.assertRaisesRegex(RuntimeError, "error state"):
            self._connect(client)
        client.stop.assert_called_once()
        client.start.assert_not_called()

    def test_stop_failing_gives_the_fix(self):
        from openshell._proto import openshell_pb2 as pb
        client = self._client(pb.SANDBOX_PHASE_ERROR)
        client.stop.side_effect = FakeRpcError(grpc.StatusCode.UNAVAILABLE)
        with self.assertRaisesRegex(RuntimeError, "error state"):
            self._connect(client)
        client.start.assert_not_called()

    def test_ready_and_stopped_are_left_alone(self):
        from openshell._proto import openshell_pb2 as pb
        for phase in (pb.SANDBOX_PHASE_READY, pb.SANDBOX_PHASE_STOPPED):
            client = self._client(phase)
            self._connect(client)
            client.stop.assert_not_called()
            client.start.assert_not_called()

    def test_failed_recovery_gives_every_later_caller_the_fix_without_a_restart(self):
        from openshell._proto import openshell_pb2 as pb
        client = self._client(pb.SANDBOX_PHASE_ERROR)
        clock = iter(range(0, 10000, 50))
        with patch("deep_agents_demo.features.sandbox.openshell.time.monotonic", side_effect=lambda: next(clock)):
            with self.assertRaisesRegex(RuntimeError, "openshell sandbox stop demo && openshell sandbox start demo"):
                self._connect(client)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "openshell sandbox stop demo && openshell sandbox start demo"):
                self._connect(client)
        client.stop.assert_called_once()
        client.start.assert_not_called()

    def test_a_tried_sandbox_that_is_now_stopped_gives_the_fix_without_a_restart(self):
        from openshell import SandboxError
        from openshell._proto import openshell_pb2 as pb
        client = self._client(pb.SANDBOX_PHASE_STOPPED)
        client.wait_ready.side_effect = SandboxError("sandbox 'demo' stopped before becoming ready")
        openshell_backend._error_recovery_tried.add(("default", "demo"))
        with self.assertRaisesRegex(RuntimeError, "openshell sandbox stop demo && openshell sandbox start demo"):
            self._connect(client)
        client.stop.assert_not_called()
        client.start.assert_not_called()
        client.close.assert_called_once()

    def test_a_tried_sandbox_that_is_now_ready_connects_normally(self):
        from openshell._proto import openshell_pb2 as pb
        client = self._client(pb.SANDBOX_PHASE_READY)
        openshell_backend._error_recovery_tried.add(("default", "demo"))
        _, session = self._connect(client)
        self.assertEqual(session.id, "sbx-1")
        client.stop.assert_not_called()
        client.start.assert_not_called()

    def test_a_never_tried_stopped_sandbox_keeps_the_gateway_error_and_is_not_restarted(self):
        from openshell import SandboxError
        from openshell._proto import openshell_pb2 as pb
        client = self._client(pb.SANDBOX_PHASE_STOPPED)
        client.wait_ready.side_effect = SandboxError("sandbox 'demo' stopped before becoming ready")
        with self.assertRaisesRegex(SandboxError, "stopped before becoming ready"):
            self._connect(client)
        client.stop.assert_not_called()
        client.start.assert_not_called()

    def test_each_sandbox_name_is_tried_once(self):
        from openshell._proto import openshell_pb2 as pb
        client = self._client(pb.SANDBOX_PHASE_ERROR)
        clock = iter(range(0, 100000, 50))
        with patch("deep_agents_demo.features.sandbox.openshell.time.monotonic", side_effect=lambda: next(clock)),                 patch("openshell.SandboxClient.from_active_cluster", return_value=client):
            for name in ("one", "two", "one", "two"):
                with self.assertRaisesRegex(RuntimeError, f"sandbox start {name}"):
                    openshell_backend.connect(name, "default", timeout_seconds=120)
        self.assertEqual([c.args[0] for c in client.stop.call_args_list], ["one", "two"])

    def test_two_parallel_connects_share_one_restart(self):
        import threading
        from openshell._proto import openshell_pb2 as pb
        state = {"phase": pb.SANDBOX_PHASE_ERROR}
        calls = {"stop": 0, "start": 0}
        stopping, release = threading.Event(), threading.Event()
        second_read = threading.Event()
        first_thread = []

        def get(name, workspace):
            me = threading.current_thread()
            if first_thread and me is not first_thread[0]:
                second_read.set()
            return Mock(id="sbx-1", workspace=workspace, phase=state["phase"])

        def stop(*_a, **_k):
            calls["stop"] += 1
            stopping.set()
            release.wait(5)
            state["phase"] = pb.SANDBOX_PHASE_STOPPED

        def start(*_a, **_k):
            calls["start"] += 1
            state["phase"] = pb.SANDBOX_PHASE_READY

        client = Mock()
        client.get.side_effect = get
        client.stop.side_effect, client.start.side_effect = stop, start
        client.wait_ready.return_value = Mock(id="sbx-1", workspace="default")
        results, notes = [], []

        def run():
            try:
                results.append(self._connect(client, say=notes.append)[1].id)
            except Exception as error:  # reported by the assertions below
                results.append(error)

        with patch("openshell.SandboxClient.from_active_cluster", return_value=client):
            first = threading.Thread(target=run)
            first_thread.append(first)
            first.start()
            self.assertTrue(stopping.wait(5))
            second = threading.Thread(target=run)
            second.start()
            self.assertTrue(second_read.wait(5))
            release.set()
            first.join(10)
            second.join(10)
        self.assertEqual(results, ["sbx-1", "sbx-1"])
        self.assertEqual(calls, {"stop": 1, "start": 1})
        self.assertEqual(len(notes), 1)


class ProviderSelectionTests(unittest.TestCase):
    def test_local_shell_provider_is_rejected(self):
        from deep_agents_demo.config import Settings
        with self.assertRaisesRegex(ValueError, "none, daytona, openshell"):
            Settings.from_env({"SANDBOX_PROVIDER": "local"})

    def test_openshell_connects_on_first_use_and_routes_skills_locally(self):
        client = Mock()
        client.exec.return_value = ExecResult(exit_code=0, stdout="hi\n", stderr="")
        said = []
        from deep_agents_demo.config import SandboxSettings
        with patch("openshell.SandboxClient.from_active_cluster", return_value=client) as connect, \
                contextlib.ExitStack() as stack:
            setup = make_backend(SandboxSettings(provider="openshell", isolation="none"),
                                 Path("."), Path("."), stack, said.append)
            backend = setup.backend
            self.assertEqual((setup.skills_prefix, setup.workdir), ("/instructions", "/sandbox"))
            self.assertEqual(setup.feature.skill_dirs, ("sandbox-skills/",))
            self.assertIsInstance(backend.default, LazySandbox)
            connect.assert_not_called()  # starting a chat doesn't need the sandbox
            self.assertEqual(said, [])
            self.assertEqual(backend.execute("echo hi").output, "hi\n")
            backend.execute("echo again")
            connect.assert_called_once()  # connected once, on first use
            self.assertIsInstance(backend.default._backend, OpenShellBackend)
            self.assertEqual(len(said), 1)
        client.close.assert_called_once()

    def test_the_provider_passes_say_to_connect_so_the_restart_notice_reaches_the_user(self):
        from deep_agents_demo.config import SandboxSettings
        said = []
        with patch("deep_agents_demo.features.sandbox.openshell.connect",
                   side_effect=ConnectionError("stop here")) as connect, contextlib.ExitStack() as stack:
            setup = make_backend(SandboxSettings(provider="openshell", isolation="none"),
                                 Path("."), Path("."), stack, said.append)
            setup.backend.execute("echo hi")
        connect.assert_called_once()
        self.assertIs(connect.call_args.kwargs["say"].__self__, said)

    def test_unreachable_sandbox_is_reported_to_the_agent_and_retried(self):
        attempts = []

        def connect():
            attempts.append(1)
            if len(attempts) == 1:
                raise ConnectionError("gateway not running")
            return OpenShellBackend(Mock(exec=Mock(return_value=ExecResult(0, "ok", ""))))

        lazy = LazySandbox(connect, "OpenShell sandbox 'demo'", say=lambda *_: None)
        first = lazy.execute("ls")
        self.assertEqual(first.exit_code, 1)
        self.assertIn("Sandbox unavailable", first.output)
        self.assertIn("gateway not running", first.output)
        self.assertFalse(lazy.connected)
        self.assertEqual(lazy.execute("ls").output, "ok")
        [failed] = LazySandbox(lambda: 1 / 0, "x", say=print).download_files(["/a"])
        self.assertIn("sandbox unavailable", failed.error)

    def test_agent_turn_without_commands_never_connects(self):
        from deepagents.backends import CompositeBackend, FilesystemBackend
        from langchain_core.language_models.fake_chat_models import (
            FakeMessagesListChatModel,
        )
        from langchain_core.messages import AIMessage
        from langgraph.checkpoint.memory import InMemorySaver

        from deep_agents_demo.core.assembly import build_agent

        class Model(FakeMessagesListChatModel):
            tool_names: list = []

            def bind_tools(self, tools, **kwargs):
                self.tool_names.extend(getattr(t, "name", None) or t.get("name") for t in tools)
                return self

        def never():
            raise AssertionError("connected without being used")

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "skills").mkdir()
            local = FilesystemBackend(root_dir=tmp, virtual_mode=True)
            lazy = LazySandbox(never, "OpenShell sandbox 'demo'", say=lambda *_: None)
            backend = CompositeBackend(default=lazy, routes={"/instructions/": local})
            model = Model(responses=[AIMessage(content="ok")], tool_names=[])
            agent = build_agent(model, InMemorySaver(), backend, [sandbox_feature("/sandbox")],
                                skills_prefix="/instructions")
            agent.invoke({"messages": [{"role": "user", "content": "hello"}]},
                         {"configurable": {"thread_id": "t"}})
        self.assertFalse(lazy.connected)
        self.assertIn("execute", model.tool_names, "the agent must still be offered execute")

    def test_parallel_first_uses_share_one_connection(self):
        import threading
        import time
        entered, release, calls, said = threading.Event(), threading.Event(), [], []

        def connect():
            calls.append(1)
            entered.set()
            release.wait(5)
            return OpenShellBackend(Mock(exec=Mock(return_value=ExecResult(0, "ok", ""))))

        lazy = LazySandbox(connect, "demo", say=said.append)
        got = []
        threads = [threading.Thread(target=lambda: got.append(lazy._get())) for _ in range(2)]
        threads[0].start()
        self.assertTrue(entered.wait(5))
        threads[1].start()
        time.sleep(0.1)  # let the second caller reach the lock while the first is connecting
        release.set()
        for thread in threads:
            thread.join(10)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(said), 1)
        self.assertIs(got[0], got[1])


class PolicyFileTests(unittest.TestCase):
    def test_policy_denies_by_default_and_enforces_every_endpoint(self):
        import yaml
        policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
        self.assertEqual(policy["version"], 1)
        self.assertEqual(set(policy["network_policies"]), {"pypi", "github-clone"})
        for rule in policy["network_policies"].values():
            self.assertTrue(rule["binaries"])
            for endpoint in rule["endpoints"]:
                self.assertEqual(endpoint["enforcement"], "enforce")


if __name__ == "__main__":
    unittest.main()
