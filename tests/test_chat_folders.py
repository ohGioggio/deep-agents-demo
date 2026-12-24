"""Chat folders wired in: the scope follows the chat, rename/delete move folders, the prompt names the
folder, deepagents' offload files are per chat, and --tidy-sandbox."""
import contextlib
import hashlib
import io
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from deepagents.backends.protocol import ExecuteResponse
from langchain_core.messages import AIMessage, SystemMessage
from openshell import ExecResult
from support.agents import ToolRecordingModel as Model

from deep_agents_demo.config import (
    ChatSettings,
    MemorySettings,
    Paths,
    SandboxSettings,
    Settings,
)
from deep_agents_demo.features.sandbox.chat_files import (
    CHAT_FILES,
    ChatFilesBackend,
    ChatFolders,
    local_chat_folder,
)
from deep_agents_demo.features.sandbox.feature import ChatFolderPrompt, sandbox_feature
from deep_agents_demo.features.sandbox.openshell import OpenShellBackend
from deep_agents_demo.features.sandbox.providers import make_backend
from deep_agents_demo.features.sandbox.scope import ChatScope
from deep_agents_demo.features.sandbox.tidy import apply_plan, describe, make_plan
from deep_agents_demo.startup import runtime as runtime_module
from deep_agents_demo.startup.resources import Resources
from deep_agents_demo.startup.runtime import build_runtime
from deep_agents_demo.startup.workspace import SEED_DIR, SUPERSEDED, prepare_workspace
from deep_agents_demo.ui.cli import commands
from deep_agents_demo.ui.cli.main import dispatch, parse_args
from deep_agents_demo.ui.cli.session import ChatSession


def ok(output=""):
    return ExecuteResponse(output=output, exit_code=0, truncated=False)


class FakeChats:
    """Enough of Chats for /rename, /delete and /switch."""

    def __init__(self, *names):
        self.names = set(names)
        self.user = "alice"

    def exists(self, name):
        return name in self.names

    def rename(self, old, new):
        self.names.discard(old)
        self.names.add(new)

    def delete(self, name):
        self.names.discard(name)

    def info(self, name):
        return SimpleNamespace(turns=3)


class SessionFolderTests(unittest.TestCase):
    def setUp(self):
        self.said, self.commands = [], []
        self.fail = None
        self.scope = ChatScope("alice", "c1")

        def maintain(command, timeout=None):
            self.commands.append(command)
            if command.startswith("[ -e "):  # the leftover check passes; the move or removal is what fails
                return ok()
            if isinstance(self.fail, Exception):
                raise self.fail
            return self.fail or ok()
        self.folders = ChatFolders("alice", "/sandbox", maintain)
        self.session = ChatSession(FakeChats("c1", "c2"), "c1", ask=lambda _: "y", say=self.said.append,
                                   scope=self.scope, folders=self.folders)

    def test_entering_a_chat_moves_the_scope(self):
        self.session._enter("c2", "hi")
        self.assertEqual(self.scope.chat, "c2")
        self.session.handle("/new fresh")
        self.assertEqual(self.scope.chat, "fresh")
        self.session.handle("/switch c2")
        self.assertEqual((self.scope.chat, self.session.current), ("c2", "c2"))

    def test_rename_updates_the_scope_and_moves_the_folder(self):
        self.session.handle("/rename c3")
        self.assertEqual(self.scope.chat, "c3")
        command = self.commands[-1]
        self.assertIn("mv -- /sandbox/alice/c1 /sandbox/alice/c3", command)
        self.assertTrue(command.startswith("if [ -e /sandbox/alice/c1 ]"), "only when the old folder exists")

    def test_rename_reports_maintenance_failures_without_raising(self):
        for failure in (RuntimeError("gateway down"), ExecuteResponse("mv: nope", 1, False)):
            with self.subTest(failure=failure):
                self.said.clear()
                self.fail = failure
                self.session.current, self.scope.chat = "c1", "c1"
                self.session.chats.names = {"c1", "c2"}
                self.session.handle("/rename c3")
                self.assertEqual(self.session.current, "c3")
                self.assertTrue(any("sandbox folder" in line for line in self.said), self.said)

    def test_rename_never_moves_onto_an_existing_folder(self):
        self.session.handle("/rename c3")
        command = self.commands[-1]
        self.assertIn("exit 17", command)
        self.assertLess(command.index("exit 17"), command.index("mv --"))

    def test_delete_removes_exactly_the_chat_folder(self):
        self.session.handle("/delete c2")
        self.assertEqual(self.commands, ["rm -rf -- /sandbox/alice/c2"])
        path = self.commands[0].split("-- ")[1]
        self.assertEqual(len(path.split("/")), 4)
        self.assertTrue(path.endswith("/c2"))

    def test_delete_reports_failures_without_raising(self):
        self.fail = ExecuteResponse("rm: busy", 1, False)
        self.session.handle("/delete c2")
        self.assertTrue(any("Couldn't delete the sandbox folder" in line for line in self.said), self.said)
        self.fail = RuntimeError("gateway down")
        self.session.chats.names.add("c2")
        self.said.clear()
        self.session.handle("/delete c2")
        self.assertTrue(any("gateway down" in line for line in self.said), self.said)

    def test_delete_never_touches_the_user_root_or_the_sandbox(self):
        for chat in ("", ".", "..", "a/b"):
            with self.subTest(chat=chat):
                [problem] = self.folders.delete(chat)
                self.assertIn("Refused", problem)
        self.assertEqual(self.commands, [])

    def test_deleting_forgets_the_made_folder_so_it_is_made_again(self):
        session = Mock()
        session.exec.return_value = ExecResult(0, "7", "")
        backend = OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation="chat")
        backend.ensure_folder()
        ChatFolders("alice", "/sandbox", backend.maintenance_execute, forget=backend.forget_folder).delete("c1")
        session.exec.reset_mock()
        backend.ensure_folder()
        self.assertTrue(session.exec.call_args.args[0][2].startswith("mkdir -p -- /sandbox/alice/c1"))

    def test_local_folders_follow_rename_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders = ChatFolders("alice", None, None, Path(tmp))
            old = Path(tmp) / "chats" / "alice" / "c1"
            old.mkdir(parents=True)
            (old / "x.txt").write_text("x")
            self.assertEqual(folders.rename("c1", "c2"), [])
            self.assertEqual((Path(tmp) / "chats/alice/c2/x.txt").read_text(), "x")
            self.assertEqual(folders.delete("c2"), [])
            self.assertFalse((Path(tmp) / "chats/alice/c2").exists())
            self.assertEqual(folders.delete("never-existed"), [])


class PromptTests(unittest.TestCase):
    def request(self, system="base"):
        request = MagicMock()
        request.system_message = SystemMessage(content=system)
        request.override.side_effect = lambda system_message: SimpleNamespace(system_message=system_message)
        return request

    def test_the_line_names_the_current_folder_each_call(self):
        scope = ChatScope("alice", "c1")
        middleware = ChatFolderPrompt(lambda: scope.folder("/sandbox"))
        seen = []
        middleware.wrap_model_call(self.request(), lambda r: seen.append(r.system_message.content))
        scope.chat = "c2"
        middleware.wrap_model_call(self.request(), lambda r: seen.append(r.system_message.content))
        line = ("Your working folder for this chat is {}. Keep your files there; "
                "other chats' folders are not accessible.")
        self.assertEqual(seen, ["base\n\n" + line.format("/sandbox/alice/c1"),
                                "base\n\n" + line.format("/sandbox/alice/c2")])

    def test_an_unusable_name_adds_nothing(self):
        middleware = ChatFolderPrompt(lambda: ChatScope("alice", "..").folder("/sandbox"))
        seen = []
        middleware.wrap_model_call(self.request(), lambda r: seen.append(r.system_message.content))
        self.assertEqual(seen, ["base"])

    def test_isolated_prompt_uses_the_chat_folder_not_sandbox(self):
        isolated = sandbox_feature("/sandbox", True, isolated=True).prompt
        self.assertNotIn("under /sandbox", isolated)
        self.assertIn("chat folder", isolated)
        self.assertIn("under /sandbox", sandbox_feature("/sandbox", True).prompt)

    def test_the_skill_says_chat_folder_and_the_old_hash_is_superseded(self):
        skill = (SEED_DIR / "sandbox-skills/sandbox/SKILL.md").read_text(encoding="utf-8")
        self.assertNotIn("cd /sandbox", skill)
        self.assertIn("cd <your chat folder> &&", skill)
        self.assertIn("78071b038c5f23ebe61320b2955f2d61e4228abf16fc67abb4fb05be48f62070",
                      SUPERSEDED["sandbox-skills/sandbox/SKILL.md"])
        current = hashlib.sha256(skill.replace("\r\n", "\n").encode()).hexdigest()
        self.assertNotIn(current, SUPERSEDED["sandbox-skills/sandbox/SKILL.md"])


class OffloadTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.scope = ChatScope("alice", "c1")
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)

    def setup_for(self, user="alice", scope=None):
        return make_backend(SandboxSettings(provider="none"), self.root, self.root, self.stack,
                            scope=scope or self.scope, user=user)

    def test_offloaded_files_land_in_the_chat_folder_and_follow_the_chat(self):
        backend = self.setup_for().backend
        self.assertEqual(backend.artifacts_root, CHAT_FILES)
        self.assertIsNone(backend.write(f"{CHAT_FILES}/large_tool_results/t1", "big").error)
        self.assertEqual((self.root / "chats/alice/c1/large_tool_results/t1").read_text(), "big")
        self.assertIn("big", backend.read(f"{CHAT_FILES}/large_tool_results/t1").file_data["content"])
        self.scope.chat = "c2"
        self.assertIsNotNone(backend.read(f"{CHAT_FILES}/large_tool_results/t1").error)
        backend.write(f"{CHAT_FILES}/conversation_history/h.md", "old")
        self.assertTrue((self.root / "chats/alice/c2/conversation_history/h.md").exists())

    def test_the_middlewares_use_the_chat_files_prefix(self):
        from deepagents.middleware.filesystem import FilesystemMiddleware
        middleware = FilesystemMiddleware(backend=self.setup_for().backend)
        self.assertEqual(middleware._large_tool_results_prefix, "/chat-files/large_tool_results")
        self.assertEqual(middleware._conversation_history_prefix, "/chat-files/conversation_history")

    def test_other_chats_and_users_are_not_reachable_through_chat_files(self):
        bob = self.setup_for("bob", ChatScope("bob", "c1")).backend
        bob.write(f"{CHAT_FILES}/secret.txt", "bob-private")
        alice = self.setup_for().backend
        for path in (f"{CHAT_FILES}/../bob/c1/secret.txt", f"{CHAT_FILES}/secret.txt", "/chats/bob/c1/secret.txt",
                     "/chat-files/../../chats/bob/c1/secret.txt"):
            with self.subTest(path=path):
                self.assertIsNotNone(alice.read(path).error)
        self.assertEqual(alice.grep("bob-private").matches, [])
        self.assertEqual(alice.ls(CHAT_FILES).entries, [])

    def test_local_working_folder_is_chat_files_and_the_root_is_still_read_only(self):
        backend = self.setup_for().backend
        self.assertIsNone(backend.write(f"{CHAT_FILES}/notes.txt", "hi").error)
        self.assertIsNotNone(backend.write("/notes.txt", "hi").error)
        self.assertFalse((self.root / "notes.txt").exists())
        self.assertIsNone(backend.edit(f"{CHAT_FILES}/notes.txt", "hi", "yo").error)
        self.assertEqual((self.root / "chats/alice/c1/notes.txt").read_text(), "yo")

    def test_the_workspace_chats_folder_is_hidden_from_the_agent(self):
        backend = self.setup_for().backend
        backend.write(f"{CHAT_FILES}/a.txt", "x")
        self.assertIsNotNone(backend.read("/chats/alice/c1/a.txt").error)
        self.assertNotIn("/chats/", [e["path"] for e in backend.ls("/").entries])

    def test_chat_files_backend_refuses_traversal_cleanly(self):
        files = ChatFilesBackend(self.root, self.scope)
        self.assertIsNotNone(files.write("/../x", "x").error)
        self.assertIsNotNone(files.read("/../x").error)

    def test_a_sandbox_gets_the_route_too_and_each_user_scopes_the_connection(self):
        client = Mock()
        client.exec.return_value = ExecResult(exit_code=0, stdout="7", stderr="")
        with patch("openshell.SandboxClient.from_active_cluster", return_value=client), \
                contextlib.ExitStack() as stack:
            setup = make_backend(SandboxSettings(provider="openshell", isolation="chat"),
                                 self.root, self.root, stack)
            alice = setup.for_user("alice", ChatScope("alice", "c1"))
            bob = setup.for_user("bob", ChatScope("bob", "c9"))
            self.assertEqual(alice.artifacts_root, CHAT_FILES)
            alice.default.execute("echo a")
            bob.default.execute("echo b")
            sent = " ".join(str(c) for c in client.exec.call_args_list)
            self.assertIn("/sandbox/alice/c1", sent)
            self.assertIn("/sandbox/bob/c9", sent)
            self.assertEqual(setup.backend.default.execute("ls").exit_code, 1)  # no scope: refused
            self.assertIn("chat folder", setup.feature.prompt)


class EnsureFolderMarkerTests(unittest.TestCase):
    def test_ensure_folder_marks_the_user_folder(self):
        session = Mock()
        session.exec.return_value = ExecResult(0, "7", "")
        OpenShellBackend(session, scope=ChatScope("alice", "c1"), isolation="chat").ensure_folder()
        command = session.exec.call_args.args[0][2]
        self.assertIn("touch -- /sandbox/alice/.chat-folders", command)
        self.assertTrue(session.exec.call_args.kwargs["no_login_shell"])


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.settings = Settings(
            chat=ChatSettings(api_key="unused", model="unused", base_url=None),
            memory=MemorySettings(enabled=False), rag_enabled=False,
            paths=Paths(data=self.root / "data", workspace=self.root / "ws",
                        checkpoints=self.root / "data" / "checkpoints.sqlite"))
        prepare_workspace(self.settings)
        patch.object(runtime_module, "chat_model", return_value=Model(responses=[AIMessage(content="hi")])).start()
        self.addCleanup(patch.stopall)

    def test_the_runtime_has_one_scope_for_the_starting_chat_and_workers_share_the_backend(self):
        backends = []
        real_build, real_worker = runtime_module.build_agent, runtime_module.worker_factory

        def build(model, saver, backend, *args, **kwargs):
            backends.append(backend)
            return real_build(model, saver, backend, *args, **kwargs)

        def worker(model, saver, backend, *args, **kwargs):
            backends.append(backend)
            return real_worker(model, saver, backend, *args, **kwargs)
        patch.object(runtime_module, "build_agent", side_effect=build).start()
        patch.object(runtime_module, "worker_factory", side_effect=worker).start()
        with Resources.open(self.settings) as resources:
            runtime = build_runtime(resources, "alice", chat="parks")
        self.assertEqual((runtime.scope.user, runtime.scope.chat), ("alice", "parks"))
        self.assertEqual(len(backends), 2)
        self.assertIs(backends[0], backends[1])
        self.assertEqual(backends[0].artifacts_root, CHAT_FILES)
        self.assertIsNotNone(runtime.make_worker("reviewer"))

    def test_local_mode_names_chat_files_as_the_working_folder(self):
        with Resources.open(self.settings) as resources:
            runtime = build_runtime(resources, "alice", chat="parks")
            folder = runtime_module.working_folder(self.settings, resources.sandbox, runtime.scope)
        self.assertEqual(folder(), "/chat-files/")

    def test_openshell_names_the_scope_folder_and_shared_names_nothing(self):
        setup = SimpleNamespace(workdir="/sandbox")
        scope = ChatScope("alice", "c1")
        isolated = replace(self.settings, sandbox=SandboxSettings(provider="openshell", isolation="chat"))
        shared = replace(self.settings, sandbox=SandboxSettings(provider="openshell", isolation="none"))
        folder = runtime_module.working_folder(isolated, setup, scope)
        scope.chat = "c2"
        self.assertEqual(folder(), "/sandbox/alice/c2")
        self.assertIsNone(runtime_module.working_folder(shared, setup, scope))


class PinnedScopeTests(unittest.TestCase):
    def test_pinned_refuses_changes(self):
        live = ChatScope("u", "a")
        p = live.pinned()
        self.assertIsInstance(p, ChatScope)
        with self.assertRaises(AttributeError):
            p.chat = "b"
        with self.assertRaises(AttributeError):
            p.user = "v"
        live.chat = "b"
        self.assertEqual(p.chat, "a")
        self.assertEqual(p.folder("/sandbox"), ChatScope("u", "a").folder("/sandbox"))
        self.assertIs(p.pinned(), p)

    def test_runtime_backend_for(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        settings = Settings(
            chat=ChatSettings(api_key="unused", model="unused", base_url=None),
            memory=MemorySettings(enabled=False), rag_enabled=False,
            paths=Paths(data=root / "data", workspace=root / "ws",
                        checkpoints=root / "data" / "checkpoints.sqlite"))
        prepare_workspace(settings)
        with patch.object(runtime_module, "chat_model", return_value=Model(responses=[AIMessage(content="hi")])),                 Resources.open(settings) as resources:
            runtime = build_runtime(resources, "alice", chat="parks")
            self.assertTrue(callable(runtime.backend_for))
            pinned = runtime.backend_for(runtime.scope.pinned())
            runtime.scope.chat = "other"  # a /switch after pinning must not move the pinned backend
            pinned.write("/chat-files/note.txt", "hello")
            self.assertEqual((local_chat_folder(settings.paths.workspace, "alice", "parks") / "note.txt").read_text(), "hello")
            self.assertFalse((local_chat_folder(settings.paths.workspace, "alice", "other") / "note.txt").exists())


class StartupChatNameTests(unittest.TestCase):
    settings = Settings(chat=ChatSettings(api_key="k", model="m", base_url=None))

    def test_an_invalid_thread_is_a_clear_startup_error(self):
        for bad in ("a/b", "bad name", "x\n", "..\\x"):
            _, args = parse_args(["--thread", bad])
            with self.subTest(thread=bad), patch("deep_agents_demo.ui.cli.main.run_chat") as run:
                with self.assertRaisesRegex(commands.UsageError, "not a valid chat name"):
                    dispatch(self.settings, args)
                run.assert_not_called()

    def test_a_valid_thread_still_starts(self):
        _, args = parse_args(["--thread", "parks-1.v2"])
        with patch("deep_agents_demo.ui.cli.main.run_chat") as run:
            dispatch(self.settings, args)
        run.assert_called_once()


class FakeSandbox:
    """A tiny pretend sandbox that answers the tidy commands."""

    def __init__(self, top, marked=(), old=(), legacy=()):
        self.top, self.marked, self.old, self.legacy = list(top), list(marked), list(old), list(legacy)
        self.ran, self.timeouts = [], {}

    def __call__(self, command, timeout=None):
        self.ran.append(command)
        self.timeouts[command] = timeout
        assert "\x00" not in command, "a NUL byte cannot go into a command"
        if ".tmp" in command and command.startswith("find"):
            return ok("".join(f"{u}/{c}/.cache\0" for u, c in self.legacy))
        if "-name .chat-folders" in command:
            return ok("".join(f"{m}/.chat-folders\0" for m in self.marked))
        if command.startswith("[ -d"):
            return ok("".join(f"{o}\0" for o in self.old))
        if command.startswith("find"):
            return ok("".join(f"{t}\0" for t in self.top))
        return ok()


class TidyTests(unittest.TestCase):
    def test_plan_moves_leftovers_deletes_rebuildables_and_keeps_chat_folders(self):
        run = FakeSandbox([".venv", ".cache", ".config", "alice", "bob", "make_plot.py", "data", "notes"],
                          marked=["bob"])
        plan = make_plan(run, "/sandbox", "alice")
        self.assertEqual(plan.folder, "/sandbox/alice/old-files")
        self.assertEqual(plan.deletes, ["/sandbox/.cache", "/sandbox/.venv"])
        self.assertEqual([m[0] for m in plan.moves], ["/sandbox/data", "/sandbox/make_plot.py", "/sandbox/notes"])
        self.assertEqual(plan.moves[0][1], "/sandbox/alice/old-files/data")
        self.assertEqual(sorted(plan.kept), [".config", "alice", "bob"])

    def test_name_clashes_get_a_number(self):
        run = FakeSandbox(["a.txt", "b.txt"], old=["a.txt", "a.txt-1"])
        plan = make_plan(run, "/sandbox", "alice")
        self.assertEqual(plan.moves, [("/sandbox/a.txt", "/sandbox/alice/old-files/a.txt-2"),
                                      ("/sandbox/b.txt", "/sandbox/alice/old-files/b.txt")])

    def test_apply_runs_mkdir_marker_moves_and_deletes(self):
        run = FakeSandbox([".venv", "x y"])
        plan = make_plan(run, "/sandbox", "alice")
        run.ran.clear()
        self.assertEqual(apply_plan(run, plan), [])
        self.assertEqual(run.ran[0], "mkdir -p -- /sandbox/alice/old-files && touch -- /sandbox/alice/.chat-folders")
        self.assertIn("mv -- '/sandbox/x y' '/sandbox/alice/old-files/x y'", run.ran)
        self.assertIn("rm -rf -- /sandbox/.venv", run.ran)

    def test_a_failed_step_is_reported_and_the_rest_go_on(self):
        run = FakeSandbox(["a", "b"])
        plan = make_plan(run, "/sandbox", "alice")

        def flaky(command, timeout=None):
            if command.startswith("mv -- /sandbox/a "):
                return ExecuteResponse("mv: denied", 1, False)
            return run(command)
        problems = apply_plan(flaky, plan)
        self.assertEqual(len(problems), 1)
        self.assertIn("/sandbox/a", problems[0])
        self.assertTrue(any(c.startswith("mv -- /sandbox/b ") for c in run.ran))

    def test_nothing_to_tidy(self):
        plan = make_plan(FakeSandbox([".config", "bob"], marked=["bob"]), "/sandbox", "alice")
        self.assertEqual(describe(plan, False)[0], "Nothing to tidy.")

    def command(self, run, *, dry_run, provider="openshell", isolation="chat", user="alice"):
        settings = Settings(chat=ChatSettings(api_key="k", model="m", base_url=None),
                            sandbox=SandboxSettings(provider=provider, isolation=isolation))
        setup = SimpleNamespace(backend=SimpleNamespace(default=SimpleNamespace(maintenance_execute=run)),
                                workdir="/sandbox")
        said = []
        commands.tidy_openshell_sandbox(settings, user, dry_run, say=said.append, setup=setup)
        return said

    def test_dry_run_prints_the_plan_and_changes_nothing(self):
        run = FakeSandbox([".venv", "old.py"])
        said = self.command(run, dry_run=True)
        self.assertIn("Would move '/sandbox/old.py' -> '/sandbox/alice/old-files/old.py'", said)
        self.assertIn("Would delete '/sandbox/.venv'", said)
        self.assertEqual([c for c in run.ran if c.startswith(("mv", "rm", "mkdir", "touch"))], [])

    def test_a_real_run_prints_what_it_did(self):
        run = FakeSandbox([".venv", "old.py"])
        said = self.command(run, dry_run=False)
        self.assertIn("Moved '/sandbox/old.py' -> '/sandbox/alice/old-files/old.py'", said)
        self.assertIn("Deleted '/sandbox/.venv'", said)

    def test_refusals(self):
        run = FakeSandbox(["x"])
        with self.assertRaisesRegex(commands.UsageError, "nothing to tidy"):
            self.command(run, dry_run=False, isolation="none")
        with self.assertRaisesRegex(commands.UsageError, "needs --user"):
            self.command(run, dry_run=False, user=None)
        with self.assertRaisesRegex(commands.UsageError, "openshell"):
            self.command(run, dry_run=False, provider="none")
        self.assertEqual(run.ran, [])

    def test_the_flag_needs_an_explicit_user_and_dry_run_needs_the_flag(self):
        settings = Settings(chat=ChatSettings(api_key="k", model="m", base_url=None),
                            sandbox=SandboxSettings(provider="openshell"))
        _, args = parse_args(["--tidy-sandbox"])
        self.assertEqual((args.user, args.user_given), ("demo-user", False))
        with patch.object(commands, "tidy_openshell_sandbox") as tidy:
            dispatch(settings, args)
            tidy.assert_called_once_with(settings, None, False)
            tidy.reset_mock()
            dispatch(settings, parse_args(["--tidy-sandbox", "--user", "bob", "--dry-run"])[1])
            tidy.assert_called_once_with(settings, "bob", True)
        with self.assertRaisesRegex(commands.UsageError, "--dry-run"):
            dispatch(settings, parse_args(["--dry-run"])[1])


if __name__ == "__main__":
    unittest.main()


class FixRoundTests(unittest.TestCase):
    def test_tidy_listing_commands_carry_no_nul_byte_and_drop_stderr(self):
        run = FakeSandbox([".venv", "x"])
        plan = make_plan(run, "/sandbox", "alice")
        apply_plan(run, plan)
        self.assertTrue(run.ran)
        for command in run.ran:
            self.assertNotIn("\x00", command)
            if command.startswith("find") and command is not run.ran[0]:  # the top listing keeps stderr
                self.assertIn("2>/dev/null", command)
                self.assertIn("\\0", command)

    def test_deleting_the_venv_gets_a_long_timeout(self):
        run = FakeSandbox([".venv"])
        apply_plan(run, make_plan(run, "/sandbox", "alice"))
        self.assertEqual(run.timeouts["rm -rf -- /sandbox/.venv"], 600)

    def test_tidy_keeps_hidden_entries_and_unmarked_legacy_user_folders(self):
        run = FakeSandbox([".profile", ".local", ".config", ".venv", "bob", "carol", "empty", "x.txt", "alice"],
                          legacy=[("bob", "chat-1"), ("carol", "bad name")])
        plan = make_plan(run, "/sandbox", "alice")
        self.assertEqual(plan.deletes, ["/sandbox/.venv"])
        self.assertEqual(sorted(m[0] for m in plan.moves), ["/sandbox/carol", "/sandbox/empty", "/sandbox/x.txt"])
        for kept in (".profile", ".local", ".config", "bob", "alice"):
            self.assertIn(kept, plan.kept)

    def test_plan_lines_use_repr_so_a_newline_cannot_fake_a_line(self):
        plan = make_plan(FakeSandbox(["a\nWould delete /sandbox"]), "/sandbox", "alice")
        lines = describe(plan, True)
        self.assertEqual(len(lines), 1)
        self.assertNotIn("\n", lines[0])

    def test_rename_is_refused_when_a_folder_of_that_name_is_left_over(self):
        said, ran = [], []

        def maintain(command, timeout=None):
            ran.append(command)
            return ExecuteResponse("", 17 if command.startswith("[ -e /sandbox/alice/c3 ]") else 0, False)
        scope = ChatScope("alice", "c1")
        session = ChatSession(FakeChats("c1"), "c1", say=said.append, scope=scope,
                              folders=ChatFolders("alice", "/sandbox", maintain))
        session.handle("/rename c3")
        self.assertEqual((session.current, scope.chat), ("c1", "c1"))
        self.assertEqual(session.chats.names, {"c1"})
        self.assertTrue(any("already exists" in line for line in said), said)
        self.assertFalse(any("mv --" in c for c in ran))

    def test_local_leftover_folder_blocks_a_rename_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "chats/alice/c3").mkdir(parents=True)
            self.assertIn("already exists", ChatFolders("alice", None, None, Path(tmp)).blocked("c1", "c3"))
            self.assertIsNone(ChatFolders("alice", None, None, Path(tmp)).blocked("c1", "c4"))

    def test_bad_names_are_reported_not_raised(self):
        def run(command, timeout=None):
            return ok()
        self.assertTrue(ChatFolders("alice", "/sandbox", run).rename("c1", "a/b"))
        self.assertTrue(ChatFolders("a/b", "/sandbox", run).delete("c1"))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(ChatFolders("..", None, None, Path(tmp)).delete("c1"))

    def test_chat_files_tools_report_errors_instead_of_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = ChatFilesBackend(tmp, ChatScope("..", "c1"))
            self.assertIsNotNone(files.write("/a.txt", "x").error)
            self.assertIsNotNone(files.read("/a.txt").error)
            self.assertEqual(files.ls("/").entries, [])
            self.assertEqual(files.grep("x").matches, [])
            with patch.object(ChatFilesBackend, "_files", side_effect=OSError("loop")):
                files = ChatFilesBackend(tmp, ChatScope("alice", "c1"))
                self.assertIsNotNone(files.write("/a.txt", "x").error)

    def test_a_user_who_cannot_name_a_folder_is_a_startup_error(self):
        settings = Settings(chat=ChatSettings(api_key="k", model="m", base_url=None))
        for bad in ("..", "a/b"):
            _, args = parse_args(["--user", bad])
            with self.subTest(user=bad), patch("deep_agents_demo.ui.cli.main.run_chat") as run:
                with self.assertRaisesRegex(commands.UsageError, "--user"):
                    dispatch(settings, args)
                run.assert_not_called()


class CliChatCommandTests(unittest.TestCase):
    def run_command(self, name, settings, *args, **kwargs):
        chats = FakeChats("c1", "c2")
        with patch.object(commands, "history_runtime", return_value=SimpleNamespace(chats=chats)):
            getattr(commands, name)(settings, "alice", *args, **kwargs)
        return chats

    def sandbox_settings(self, tmp):
        return Settings(chat=ChatSettings(api_key="k", model="m", base_url=None),
                        sandbox=SandboxSettings(provider="openshell", isolation="chat"),
                        paths=Paths(data=Path(tmp) / "data", workspace=Path(tmp) / "ws",
                                    checkpoints=Path(tmp) / "data" / "c.sqlite"))

    def fake_setup(self, run):
        return SimpleNamespace(workdir="/sandbox", backend=SimpleNamespace(
            default=SimpleNamespace(maintenance_execute=run, forget_folder=lambda f: None)))

    def test_delete_thread_removes_the_sandbox_and_local_folders(self):
        ran = []

        def run(command, timeout=None):
            ran.append(command)
            return ok()
        with tempfile.TemporaryDirectory() as tmp:
            settings = self.sandbox_settings(tmp)
            local = Path(tmp) / "ws/chats/alice/c2"
            local.mkdir(parents=True)
            with patch.object(commands, "sandbox_backend", return_value=self.fake_setup(run)):
                self.run_command("delete_thread", settings, "c2", yes=True)
            self.assertEqual(ran, ["rm -rf -- /sandbox/alice/c2"])
            self.assertFalse(local.exists())

    def test_delete_thread_reports_a_folder_failure_without_raising(self):
        def broken(command, timeout=None):
            raise RuntimeError("gateway down")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
            with patch.object(commands, "sandbox_backend", return_value=self.fake_setup(broken)):
                chats = self.run_command("delete_thread", self.sandbox_settings(tmp), "c2", yes=True)
        self.assertNotIn("c2", chats.names)
        self.assertIn("gateway down", out.getvalue())

    def test_rename_thread_moves_the_folders(self):
        ran = []

        def run(command, timeout=None):
            ran.append(command)
            return ok()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            settings = self.sandbox_settings(tmp)
            (Path(tmp) / "ws/chats/alice/c1").mkdir(parents=True)
            with patch.object(commands, "sandbox_backend", return_value=self.fake_setup(run)):
                self.run_command("rename_thread", settings, "c1", "c9")
            self.assertTrue(any("mv -- /sandbox/alice/c1 /sandbox/alice/c9" in c for c in ran), ran)
            self.assertTrue((Path(tmp) / "ws/chats/alice/c9").is_dir())

    def test_rename_thread_refuses_a_leftover_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = self.sandbox_settings(tmp)
            (Path(tmp) / "ws/chats/alice/c9").mkdir(parents=True)
            with patch.object(commands, "sandbox_backend",
                              return_value=self.fake_setup(lambda c, timeout=None: ok())):
                chats = FakeChats("c1")
                with patch.object(commands, "history_runtime", return_value=SimpleNamespace(chats=chats)):
                    with self.assertRaisesRegex(commands.UsageError, "already exists"):
                        commands.rename_thread(settings, "alice", "c1", "c9")
            self.assertEqual(chats.names, {"c1"})

    def test_local_mode_cli_commands_move_the_local_folder(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            settings = replace(self.sandbox_settings(tmp), sandbox=SandboxSettings(provider="none"))
            (Path(tmp) / "ws/chats/alice/c1").mkdir(parents=True)
            self.run_command("rename_thread", settings, "c1", "c9")
            self.assertTrue((Path(tmp) / "ws/chats/alice/c9").is_dir())
            self.run_command("delete_thread", settings, "c2", yes=True)


OLD_SKILL_HASH = "07d197691a88102aec1bd75f68b6c5e7a5591c2c1bd0708d787debfce7ed8365"


class CaseSafeFolderTests(unittest.TestCase):
    def test_names_with_uppercase_get_a_hash_so_look_alikes_never_share_a_folder(self):
        from deep_agents_demo.features.sandbox.chat_files import local_chat_folder
        from deep_agents_demo.features.sandbox.scope import chat_folder
        suffix = hashlib.sha1(b"Parks").hexdigest()[:6]
        self.assertEqual(chat_folder("/sandbox", "alice", "Parks"), f"/sandbox/alice/Parks-{suffix}")
        self.assertNotEqual(chat_folder("/sandbox", "alice", "Parks").lower(),
                            chat_folder("/sandbox", "alice", "parks").lower())
        self.assertNotEqual(chat_folder("/sandbox", "Alice", "c").lower(),
                            chat_folder("/sandbox", "alice", "c").lower())
        self.assertEqual(chat_folder("/sandbox", "alice", "parks"), "/sandbox/alice/parks")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertNotEqual(str(local_chat_folder(tmp, "alice", "Parks")).lower(),
                                str(local_chat_folder(tmp, "alice", "parks")).lower())
            self.assertEqual(local_chat_folder(tmp, "alice", "parks"), Path(tmp) / "chats/alice/parks")

    def test_delete_and_rename_use_the_same_folder_name(self):
        ran = []

        def run(command, timeout=None):
            ran.append(command)
            return ok()
        suffix = hashlib.sha1(b"Parks").hexdigest()[:6]
        folders = ChatFolders("alice", "/sandbox", run)
        self.assertEqual(folders.delete("Parks"), [])
        self.assertEqual(ran, [f"rm -rf -- /sandbox/alice/Parks-{suffix}"])
        folders.rename("Parks", "parks")
        self.assertIn(f"mv -- /sandbox/alice/Parks-{suffix} /sandbox/alice/parks", ran[-1])


class DaytonaIsolationTests(unittest.TestCase):
    def test_daytona_with_chat_isolation_is_a_startup_error(self):
        env = {"SANDBOX_PROVIDER": "daytona", "DAYTONA_API_KEY": "k"}
        with self.assertRaises(ValueError) as caught:
            Settings.from_env(env)
        self.assertEqual(str(caught.exception),
                         "Daytona can't isolate chats yet. Set SANDBOX_ISOLATION=none to use it shared.")
        self.assertEqual(Settings.from_env({**env, "SANDBOX_ISOLATION": "none"}).sandbox.isolation, "none")


class SkillWordingTests(unittest.TestCase):
    def test_the_skill_is_true_in_both_modes_and_the_old_text_is_superseded(self):
        skill = (SEED_DIR / "sandbox-skills/sandbox/SKILL.md").read_text(encoding="utf-8")
        self.assertIn("your working folder: the chat folder named in the prompt (when each chat has its own "
                      "folder) or /sandbox (when chats share one)", skill)
        self.assertNotIn("Other folders, including other chats' and other users', are not accessible.", skill)
        self.assertIn(OLD_SKILL_HASH, SUPERSEDED["sandbox-skills/sandbox/SKILL.md"])
        current = hashlib.sha256(skill.replace("\r\n", "\n").encode()).hexdigest()
        self.assertNotIn(current, SUPERSEDED["sandbox-skills/sandbox/SKILL.md"])


class BlockedByExitCodeTests(unittest.TestCase):
    def blocked(self, response):
        ran = []

        def maintain(command, timeout=None):
            ran.append(command)
            if isinstance(response, Exception):
                raise response
            return response
        return ChatFolders("alice", "/sandbox", maintain).blocked("c1", "c2"), ran

    def test_exit_17_means_the_folder_exists_whatever_the_output(self):
        message, ran = self.blocked(ExecuteResponse("noise", 17, False))
        self.assertIn("already exists", message)
        self.assertEqual(ran, ["[ -e /sandbox/alice/c2 ] && exit 17; exit 0"])

    def test_exit_0_is_clear_even_with_stray_text(self):
        self.assertIsNone(self.blocked(ExecuteResponse("exists\n", 0, False))[0])

    def test_any_other_failure_refuses_the_rename(self):
        for response in (ExecuteResponse("Sandbox unavailable", 1, False), RuntimeError("gateway down")):
            with self.subTest(response=response):
                message, _ = self.blocked(response)
                self.assertIn("Couldn't check", message)
                self.assertIn("not renamed", message)


class NewChatLeftoverTests(unittest.TestCase):
    def test_new_refuses_a_name_whose_folder_is_left_over(self):
        said = []
        scope = ChatScope("alice", "c1")
        folders = ChatFolders("alice", "/sandbox", lambda c, timeout=None: ExecuteResponse("", 17, False))
        session = ChatSession(FakeChats("c1"), "c1", say=said.append, scope=scope, folders=folders)
        session.handle("/new fresh")
        self.assertEqual((session.current, scope.chat), ("c1", "c1"))
        self.assertTrue(any("already exists" in line and "/switch" in line for line in said), said)

    def test_new_refuses_a_leftover_local_folder_and_allows_a_clear_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "chats/alice/fresh").mkdir(parents=True)
            said = []
            session = ChatSession(FakeChats("c1"), "c1", say=said.append, scope=ChatScope("alice", "c1"),
                                  folders=ChatFolders("alice", None, None, Path(tmp)))
            session.handle("/new fresh")
            self.assertEqual(session.current, "c1")
            session.handle("/new other")
            self.assertEqual(session.current, "other")


class ConnectOnceTests(unittest.TestCase):
    def lazy(self, fail):
        from deep_agents_demo.features.sandbox.providers import LazySandbox
        count = []

        def connect():
            count.append(1)
            if fail:
                raise RuntimeError("gateway down")
            return SimpleNamespace(id="s", execute=lambda c, timeout=None: ok(),
                                   maintenance_execute=lambda c, timeout=None: ok(),
                                   forget_folder=lambda f: None)
        return LazySandbox(connect, "sandbox"), count

    def test_slash_commands_connect_once_per_operation(self):
        for fail in (False, True):
            for line in ("/rename c3", "/delete c2"):
                with self.subTest(fail=fail, line=line):
                    lazy, count = self.lazy(fail)
                    folders = ChatFolders("alice", "/sandbox", lazy.maintenance_execute, forget=lazy.forget_folder)
                    session = ChatSession(FakeChats("c1", "c2"), "c1", ask=lambda _: "y", say=lambda *a: None,
                                          scope=ChatScope("alice", "c1"), folders=folders)
                    session.handle(line)
                    self.assertEqual(len(count), 1)

    def test_cli_rename_and_delete_connect_once(self):
        for fail in (False, True):
            for operation in ("rename", "delete"):
                with self.subTest(fail=fail, operation=operation):
                    lazy, count = self.lazy(fail)
                    setup = SimpleNamespace(workdir="/sandbox", backend=SimpleNamespace(default=lazy))
                    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                        settings = CliChatCommandTests.sandbox_settings(None, tmp)
                        with patch.object(commands, "sandbox_backend", return_value=setup), patch.object(
                                commands, "history_runtime",
                                return_value=SimpleNamespace(chats=FakeChats("c1", "c2"))):
                            try:
                                if operation == "rename":
                                    commands.rename_thread(settings, "alice", "c1", "c9")
                                else:
                                    commands.delete_thread(settings, "alice", "c2", yes=True)
                            except commands.UsageError:
                                pass
                    self.assertEqual(len(count), 1)


class TidyFinalTests(unittest.TestCase):
    def test_a_failing_listing_says_why(self):
        def run(command, timeout=None):
            return ExecuteResponse("find: '/sandbox': Permission denied\nsecond line", 1, False)
        with self.assertRaises(RuntimeError) as caught:
            make_plan(run, "/sandbox", "alice")
        self.assertIn("Listing the sandbox failed", str(caught.exception))
        self.assertIn("exit code 1", str(caught.exception))
        self.assertIn("Permission denied", str(caught.exception))
        self.assertNotIn("second line", str(caught.exception))

    def test_the_top_listing_keeps_stderr_so_a_reason_exists(self):
        run = FakeSandbox(["x"])
        make_plan(run, "/sandbox", "alice")
        self.assertNotIn("2>/dev/null", run.ran[0])

    def test_the_command_reports_any_error_cleanly(self):
        def broken(command, timeout=None):
            raise OSError("rpc died")
        settings = Settings(chat=ChatSettings(api_key="k", model="m", base_url=None),
                            sandbox=SandboxSettings(provider="openshell", isolation="chat"))

        def setup(run):
            return SimpleNamespace(backend=SimpleNamespace(default=SimpleNamespace(maintenance_execute=run)),
                                   workdir="/sandbox")
        with self.assertRaisesRegex(commands.UsageError, "rpc died"):
            commands.tidy_openshell_sandbox(settings, "alice", True, say=lambda *_: None, setup=setup(broken))
        run = FakeSandbox(["x"])

        def dies_on_move(command, timeout=None):
            if command.startswith("mkdir"):
                raise OSError("rpc died")
            return run(command)
        with self.assertRaisesRegex(commands.UsageError, "rpc died"):
            commands.tidy_openshell_sandbox(settings, "alice", False, say=lambda *_: None,
                                            setup=setup(dies_on_move))

    def test_describe_shows_what_is_kept(self):
        plan = make_plan(FakeSandbox([".config", "bob", "x.txt"], marked=["bob"]), "/sandbox", "alice")
        self.assertIn("kept (not visible to chats): '.config', 'bob'", describe(plan, True))
        nothing = describe(make_plan(FakeSandbox([".config"]), "/sandbox", "alice"), True)
        self.assertEqual(nothing[0], "Nothing to tidy.")
        self.assertIn("kept (not visible to chats): '.config'", nothing)


class NewChatUnknownTests(unittest.TestCase):
    def test_new_warns_but_goes_on_when_the_sandbox_cannot_be_checked(self):
        for response in (ExecuteResponse("Sandbox unavailable", 1, False), RuntimeError("gateway down")):
            with self.subTest(response=response):
                said = []

                def maintain(command, timeout=None):
                    if isinstance(response, Exception):
                        raise response
                    return response
                scope = ChatScope("alice", "c1")
                session = ChatSession(FakeChats("c1"), "c1", say=said.append, scope=scope,
                                      folders=ChatFolders("alice", "/sandbox", maintain))
                session.handle("/new fresh")
                self.assertEqual((session.current, scope.chat), ("fresh", "fresh"))
                self.assertIn("Couldn't check the sandbox for a leftover folder named fresh; "
                              "if it exists, this chat will use it.", said)

