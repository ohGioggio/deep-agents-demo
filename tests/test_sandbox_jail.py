"""Per-chat Landlock jail: folder names, command building, and the jailed OpenShell backend."""
import shlex
import unittest
from unittest.mock import Mock

from openshell import ExecResult

from deep_agents_demo.config import SandboxSettings, Settings
from deep_agents_demo.features.sandbox.jail import (
    JAIL_PROGRAM,
    NO_CHAT,
    NO_LANDLOCK,
    PROBE_PROGRAM,
    jail_command,
    probe_command,
)
from deep_agents_demo.features.sandbox.openshell import OpenShellBackend
from deep_agents_demo.features.sandbox.providers import SANDBOXES
from deep_agents_demo.features.sandbox.scope import ChatScope, chat_folder

DAYTONA_ERROR = "Daytona can't isolate chats yet. Set SANDBOX_ISOLATION=none to use it shared."


class FolderTests(unittest.TestCase):
    def test_plain_user(self):
        self.assertEqual(chat_folder("/sandbox", "alice", "c1"), "/sandbox/alice/c1")

    def test_unsafe_names_are_refused(self):
        for user, chat in (("", "c1"), (".", "c1"), ("..", "c1"), ("alice", ""), ("alice", "."),
                           ("alice", ".."), ("alice", "a/b"), ("alice", "a\\b"), ("alice", "c1\n"),
                           ("alice", "c1" + chr(0)), ("al/ice", "..")):
            with self.subTest(user=user, chat=chat), self.assertRaises(ValueError):
                chat_folder("/sandbox", user, chat)

    def test_valid_name_rejects_trailing_newline(self):
        from deep_agents_demo.persistence.chats import valid_name
        self.assertFalse(valid_name("c1\n"))
        self.assertTrue(valid_name("c1"))

    def test_unsafe_user_gets_a_suffix_and_lookalikes_differ(self):
        bang = chat_folder("/sandbox", "bob!", "c1")
        self.assertRegex(bang, r"^/sandbox/bob_-[0-9a-f]{6}/c1$")
        self.assertNotEqual(bang, chat_folder("/sandbox", "bob?", "c1"))
        self.assertNotEqual(bang, chat_folder("/sandbox", "bob_", "c1"))

    def test_dot_user_folders_never_alias_sandbox_dot_directories(self):
        folder = chat_folder("/sandbox", ".venv", "c1")
        self.assertRegex(folder, r"^/sandbox/_\.venv-[0-9a-f]{6}/c1$")
        self.assertRegex(chat_folder("/sandbox", ".cache", "c1"), r"^/sandbox/_\.cache-[0-9a-f]{6}/c1$")

    def test_scope_is_mutable(self):
        scope = ChatScope("alice", "c1")
        scope.chat = "c2"
        self.assertEqual(scope.folder("/sandbox"), "/sandbox/alice/c2")


class JailCommandTests(unittest.TestCase):
    def test_command_and_folder_arrive_as_data(self):
        command = "echo 'a' \"b\" $(rm -rf /)\nls -- x"
        parts = shlex.split(jail_command(command, "/sandbox/alice/c1"))
        self.assertEqual(parts[:3], ["python3", "-I", "-c"])
        self.assertEqual(parts[3], JAIL_PROGRAM)
        self.assertEqual(parts[-2:], ["/sandbox/alice/c1", command])

    def test_program_compiles_and_names_every_path(self):
        compile(JAIL_PROGRAM, "jail", "exec")
        for path in ("/tmp", "/usr", "/lib", "/lib64", "/etc", "/bin", "/proc",
                     "/dev", "/run/openshell-supervisor-ca", "UV_PYTHON", "UV_NO_CONFIG", "UV_CACHE_DIR",
                     "TMPDIR", "/dev/null", "/dev/shm", "/dev/urandom"):
            self.assertIn(path, JAIL_PROGRAM)
        self.assertIn(NO_LANDLOCK, JAIL_PROGRAM)
        self.assertNotIn("/sandbox/.cache", JAIL_PROGRAM)
        self.assertIn("Couldn't prepare the chat folder", JAIL_PROGRAM)

    def test_folder_check_refuses_symlinks(self):
        import os
        import tempfile
        start = JAIL_PROGRAM.index("def check_folder")
        end = JAIL_PROGRAM.index("try:" + chr(10) + "    check_folder()")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = os.path.realpath(tmp)
            real = os.path.join(tmp, "real")
            os.mkdir(real)
            try:
                os.symlink(real, os.path.join(tmp, "link"))
            except (OSError, NotImplementedError):
                self.skipTest("symlinks not permitted")
            for folder, ok in ((os.path.join(tmp, "new", "c1"), True), (os.path.join(tmp, "link", "c1"), False)):
                scope = {"os": os, "folder": folder}
                exec(JAIL_PROGRAM[start:end], scope)
                if ok:
                    scope["check_folder"]()
                else:
                    with self.assertRaisesRegex(OSError, "not a real folder"):
                        scope["check_folder"]()

    def test_cache_and_temp_are_made_after_restricting(self):
        self.assertLess(JAIL_PROGRAM.index("    restrict()"), JAIL_PROGRAM.index('"/.cache/uv", folder + "/.tmp"'))

    def test_probe_is_isolated_too(self):
        self.assertEqual(shlex.split(probe_command()), ["python3", "-I", "-c", PROBE_PROGRAM])


def fake_session(abi="7\n"):
    session = Mock(id="sbx")

    def run(argv, **kwargs):
        if "print(max(abi" in argv[2]:
            return ExecResult(exit_code=0, stdout=abi, stderr="")
        return ExecResult(exit_code=0, stdout="eA==", stderr="")

    session.exec.side_effect = run
    return session


class JailedBackendTests(unittest.TestCase):
    def test_chat_isolation_jails_the_command_after_one_mkdir(self):
        session = fake_session()
        backend = OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation="chat")
        backend.execute("ls")
        backend.execute("ls")
        folder = "/sandbox/alice/c1"
        calls = session.exec.call_args_list
        mkdirs = [c for c in calls if c.args[0][2].startswith("mkdir")]
        self.assertEqual(len(mkdirs), 1)
        self.assertTrue(mkdirs[0].args[0][2].startswith(f"mkdir -p -- {folder} && "))
        self.assertEqual(mkdirs[0].kwargs["workdir"], "/sandbox")
        last = calls[-1]
        self.assertEqual(last.args[0], ["bash", "-c", jail_command("ls", folder)])
        self.assertEqual(last.kwargs["workdir"], "/")  # the jail moves into the folder itself
        self.assertLess(calls.index(mkdirs[0]), calls.index(last))

    def test_switching_chat_changes_the_folder(self):
        session = fake_session()
        scope = ChatScope("alice", "c1")
        backend = OpenShellBackend(session, scope=scope, isolation="chat")
        backend.execute("ls")
        scope.chat = "c2"
        backend.execute("ls")
        self.assertIn("/sandbox/alice/c2", session.exec.call_args.args[0][2])
        self.assertEqual(backend.workdir_now(), "/sandbox/alice/c2")

    def test_file_transfers_are_jailed_too(self):
        session = fake_session()
        backend = OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation="chat")
        backend.upload_files([("/sandbox/alice/c1/a.txt", b"x")])
        backend.download_files(["/sandbox/alice/c1/a.txt"])
        sent = [c.args[0][2] for c in session.exec.call_args_list]
        transfers = [cmd for cmd in sent if "print(max(abi" not in cmd and not cmd.startswith("mkdir")]
        self.assertGreaterEqual(len(transfers), 2)  # an upload is several commands now
        self.assertTrue(all(cmd.startswith("python3 -I -c") and "os.execvpe" in cmd for cmd in transfers))

    def test_isolation_none_is_todays_call(self):
        session = fake_session()
        backend = OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation="none")
        backend.execute("ls")
        session.exec.assert_called_once()
        self.assertEqual(session.exec.call_args.args[0], ["bash", "-c", "ls"])
        self.assertEqual(session.exec.call_args.kwargs["workdir"], "/sandbox")
        self.assertEqual(backend.workdir_now(), "/sandbox")

    def test_no_scope_fails_closed_but_maintenance_still_runs(self):
        session = fake_session()
        backend = OpenShellBackend(session, isolation="chat")
        response = backend.execute("ls")
        self.assertEqual((response.output, response.exit_code), (NO_CHAT, 1))
        self.assertEqual(backend.upload_files([("/sandbox/a", b"x")])[0].error, "permission_denied")
        session.exec.assert_not_called()
        self.assertEqual(backend.maintenance_execute("ls").exit_code, 0)
        self.assertEqual(session.exec.call_args.args[0], ["bash", "-c", "ls"])

    def test_failed_probe_is_retried_but_success_is_cached(self):
        session = Mock()
        session.exec.side_effect = [ExecResult(1, "", "boom"), ExecResult(0, "7", ""),
                                    ExecResult(0, "", ""), ExecResult(0, "", ""), ExecResult(0, "", "")]
        backend = OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation="chat")
        self.assertEqual(backend.execute("ls").output, NO_LANDLOCK)
        self.assertEqual(backend.execute("ls").exit_code, 0)
        backend.execute("ls")
        probes = [c for c in session.exec.call_args_list if "print(max(abi" in c.args[0][2]]
        self.assertEqual(len(probes), 2)

    def test_without_landlock_agent_commands_are_refused(self):
        session = fake_session(abi="0\n")
        backend = OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation="chat")
        response = backend.execute("ls")
        self.assertEqual((response.output, response.exit_code), (NO_LANDLOCK, 1))
        self.assertEqual(backend.upload_files([("/sandbox/a", b"x")])[0].error, "permission_denied")
        self.assertEqual(backend.download_files(["/sandbox/a"])[0].error, "file_not_found")
        self.assertFalse(any(c.args[0][2] == "ls" or "execvpe" in c.args[0][2]
                             for c in session.exec.call_args_list))
        probes = [c for c in session.exec.call_args_list if "print(max(abi" in c.args[0][2]]
        self.assertEqual(len(probes), 3)  # a negative probe is not cached: one per call


class RoundTwoTests(unittest.TestCase):
    def test_every_exec_skips_the_login_shell(self):
        for isolation in ("chat", "none"):
            session = fake_session()
            backend = OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation=isolation)
            backend.execute("ls")
            backend.upload_files([("/sandbox/a", b"x")])
            backend.download_files(["/sandbox/a"])
            backend.maintenance_execute("ls")
            self.assertTrue(session.exec.call_args_list)
            for call in session.exec.call_args_list:
                self.assertIs(call.kwargs.get("no_login_shell"), True)

    def test_folder_must_be_real(self):
        session = fake_session()
        OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation="chat").execute("ls")
        mkdir = [c.args[0][2] for c in session.exec.call_args_list if c.args[0][2].startswith("mkdir")][0]
        self.assertIn('[ "$(realpath -- /sandbox/alice/c1)" = /sandbox/alice/c1 ]', mkdir)

    def test_bad_names_become_errors_not_exceptions(self):
        session = fake_session()
        backend = OpenShellBackend(session, scope=ChatScope("alice", ".."), isolation="chat")
        response = backend.execute("ls")
        self.assertEqual(response.exit_code, 1)
        self.assertIn("Unsafe", response.output)
        self.assertEqual(backend.upload_files([("/sandbox/a", b"x")])[0].error, "permission_denied")
        self.assertEqual(backend.download_files(["/sandbox/a"])[0].error, "file_not_found")
        session.exec.assert_not_called()


class DaytonaAndConfigTests(unittest.TestCase):
    def test_daytona_refuses_chat_isolation(self):
        settings = SandboxSettings(provider="daytona", isolation="chat")
        remote = SANDBOXES.get("daytona")(settings, None, None, lambda *_: None)
        with self.assertRaises(ValueError) as caught:
            remote.backend._connect()
        self.assertEqual(str(caught.exception), DAYTONA_ERROR)

    def test_isolation_setting(self):
        self.assertEqual(Settings.from_env({}).sandbox.isolation, "chat")
        self.assertEqual(Settings.from_env({"SANDBOX_ISOLATION": "none"}).sandbox.isolation, "none")
        with self.assertRaisesRegex(ValueError, "SANDBOX_ISOLATION must be one of"):
            Settings.from_env({"SANDBOX_ISOLATION": "x"})


if __name__ == "__main__":
    unittest.main()
