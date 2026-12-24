"""A gateway outage is called one, and the next call reconnects."""
import base64
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import grpc
from openshell import ExecResult, SandboxError
from support.backends import FakeRpcError

from deep_agents_demo.features.files.feature import make_send_file
from deep_agents_demo.features.sandbox import openshell as openshell_backend
from deep_agents_demo.features.sandbox import providers
from deep_agents_demo.features.sandbox.jail import NO_LANDLOCK
from deep_agents_demo.features.sandbox.openshell import OpenShellBackend
from deep_agents_demo.features.sandbox.providers import LazySandbox
from deep_agents_demo.features.sandbox.scope import ChatScope


def down(code=grpc.StatusCode.UNAVAILABLE):
    session = Mock(id="down")
    session.exec.side_effect = FakeRpcError(code)
    return session


def up(abi="7\n"):
    def run(argv, **kwargs):
        probing = "create_ruleset" not in argv[2] and "libc.syscall(444" in argv[2]
        return ExecResult(exit_code=0, stdout=abi if probing else "ok", stderr="")
    session = Mock(id="up")
    session.exec.side_effect = run
    return session


def jailed(session):
    return OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation="chat")


def send(backend, path="/sandbox/alice/c1/a.md"):
    tool = make_send_file(backend, Mock(), "alice", lambda: "c1")
    return tool.func(path=path, runtime=None)[0]


class OutageIsNotMissingIsolationTests(unittest.TestCase):
    def test_a_probe_that_could_not_run_is_an_openshell_error(self):
        for failure in (FakeRpcError(grpc.StatusCode.UNAVAILABLE), SandboxError("gone")):
            with self.subTest(failure=failure):
                session = Mock()
                session.exec.side_effect = failure
                response = jailed(session).execute("ls")
                self.assertEqual(response.exit_code, 1)
                self.assertIn("OpenShell error", response.output)
                self.assertNotIn("SANDBOX_ISOLATION", response.output)
                self.assertEqual(session.exec.call_count, 1)  # the command itself never ran

    def test_a_probe_that_ran_and_found_none_still_says_so(self):
        self.assertEqual(jailed(up("0\n")).execute("ls").output, NO_LANDLOCK)

    def test_send_file_in_an_outage_does_not_say_the_file_is_missing(self):
        for backend in (jailed(down()), OpenShellBackend(down()),
                        LazySandbox(Mock(side_effect=RuntimeError("Docker is off")), "box")):
            with self.subTest(backend=backend):
                for path in ("/sandbox/alice/c1/a.md", "a.md"):
                    message = send(backend, path)
                    self.assertNotIn("Write the file first", message)
                    self.assertNotIn("file_not_found", message)
                    self.assertNotIn("SANDBOX_ISOLATION", message)

    def test_only_a_missing_file_is_file_not_found(self):
        cases = [("base64: /a: No such file or directory", "file_not_found"),
                 ("base64: /a: Permission denied", "permission_denied"),
                 ("base64: /a: Input/output error", None)]
        for stderr, expected in cases:
            session = Mock()
            session.exec.return_value = ExecResult(exit_code=1, stdout="", stderr=stderr)
            [response] = OpenShellBackend(session).download_files(["/a"])
            with self.subTest(stderr=stderr):
                if expected:
                    self.assertEqual(response.error, expected)
                else:
                    self.assertIn("Input/output error", response.error)


class ReconnectTests(unittest.TestCase):
    def lazy(self, *sessions):
        connect = Mock(side_effect=[OpenShellBackend(s) for s in sessions])
        return LazySandbox(connect, "box"), connect

    def test_the_next_call_reconnects_and_the_failed_command_is_not_rerun(self):
        first, second = down(), up()
        lazy, connect = self.lazy(first, second)
        self.assertIn("OpenShell error", lazy.execute("touch x").output)
        self.assertEqual((connect.call_count, first.exec.call_count), (1, 1))
        self.assertEqual(lazy.execute("ls").output, "ok")
        self.assertEqual((connect.call_count, second.exec.call_count), (2, 1))
        self.assertEqual(lazy.execute("ls").output, "ok")
        self.assertEqual(connect.call_count, 2)

    def test_a_scoped_sandbox_drops_the_shared_connection_too(self):
        first, second = down(), up()
        lazy, connect = self.lazy(first, second)
        one = lazy.scoped(ChatScope("alice", "c1"))
        other = lazy.scoped(ChatScope("bob", "c1"))
        self.assertEqual(other.id, "box")
        self.assertIn("OpenShell error", one.execute("ls").output)
        self.assertEqual(one.execute("ls").output, "ok")
        self.assertEqual(other.execute("ls").output, "ok")
        self.assertEqual(connect.call_count, 2)

    def test_a_failed_file_transfer_reconnects_too(self):
        for transfer in (lambda b: b.download_files(["/a"]), lambda b: b.upload_files([("/a", b"x")])):
            lazy, connect = self.lazy(down(), up())
            transfer(lazy)
            self.assertEqual(lazy.execute("ls").output, "ok")
            self.assertEqual(connect.call_count, 2)

    def test_a_reconnect_that_fails_is_tried_once_per_call(self):
        connect = Mock(side_effect=[OpenShellBackend(down()), RuntimeError("off"), OpenShellBackend(up())])
        lazy = LazySandbox(connect, "box")
        scoped = lazy.scoped(ChatScope("alice", "c1"))
        scoped.execute("ls")
        self.assertIn("Sandbox unavailable", scoped.execute("ls").output)
        self.assertEqual(connect.call_count, 2)
        self.assertEqual(scoped.execute("ls").output, "ok")
        self.assertEqual(connect.call_count, 3)

    def test_other_errors_keep_the_connection(self):
        session = down(grpc.StatusCode.DEADLINE_EXCEEDED)
        lazy, connect = self.lazy(session, up())
        lazy.execute("sleep 999")
        lazy.execute("sleep 999")
        self.assertEqual(connect.call_count, 1)

    def test_parallel_calls_share_one_reconnect(self):
        lazy, connect = self.lazy(down(), up(), up())
        lazy.execute("ls")
        barrier = threading.Barrier(8)

        def run(_):
            barrier.wait()
            return lazy.execute("ls").output
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(run, range(8))), ["ok"] * 8)
        self.assertEqual(connect.call_count, 2)

    def test_old_clients_are_closed(self):
        clients = [Mock(), Mock(), Mock()]
        sessions = [down(), down(), up()]
        callbacks = []
        stack = SimpleNamespace(callback=lambda fn, *a: callbacks.append(lambda: fn(*a)))
        settings = SimpleNamespace(openshell_name="s", openshell_workspace="default",
                                   openshell_workdir="/sandbox", isolation="none")
        with patch.object(openshell_backend, "connect", side_effect=list(zip(clients, sessions))):
            sandbox = providers.SANDBOXES.get("openshell")(settings, None, stack, None).backend
            for _ in range(3):
                sandbox.execute("ls")
        self.assertTrue(clients[0].close.called)
        self.assertFalse(clients[2].close.called)
        for callback in callbacks:
            callback()
        self.assertTrue(all(client.close.called for client in clients))


if __name__ == "__main__":
    unittest.main()
