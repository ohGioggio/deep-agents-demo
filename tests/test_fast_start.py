"""v0.9.5: the input box appears at once; the agent loads on a background thread while you type.

Fake ``Resources.open`` and ``build_runtime`` (patched on ``repl``, as the other tests do) stand in
for the real load; the real-data guard (real_data_guard.py) is on for every test here. The
subprocess tests use temporary paths, a patched ``load_dotenv`` and a blocked network.
"""
import contextlib
import dataclasses
import io
import json
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import real_data_guard
from deep_agents_demo.config import Paths, Settings
from deep_agents_demo.ui.cli import repl as chat, session as chat_session

HEAVY = ("deepagents", "langchain", "langgraph", "openai", "qdrant_client", "mem0")
NOTICE = "Agents: one agent file was skipped"


def setUpModule():
    real_data_guard.install()


def make_settings(root: Path) -> Settings:
    base = Settings.from_env({})
    return dataclasses.replace(base, chat=dataclasses.replace(base.chat, model="fake-model"),
                               paths=Paths(data=root / "data", workspace=root / "ws",
                                           checkpoints=root / "cp.sqlite"))


def chat_row(name):
    return SimpleNamespace(name=name, turns=1, updated="2026-12-09T10:00:00", first="hi", last="hi")


class Opened:
    """What the fake ``Resources.open`` returns: a context manager that records its close."""

    def __init__(self, resources, on_close=None):
        self.resources, self.on_close = resources, on_close
        self.closed = threading.Event()
        self.closed_on = None

    def __enter__(self):
        return self.resources

    def __exit__(self, *exc):
        self.closed_on = threading.current_thread()
        if self.on_close is not None:
            self.on_close()
        self.closed.set()
        return False


class Start:
    """run_chat with fake loading: scripted input lines, prints kept (stream ``out`` or ``err``)."""

    def __init__(self, test, lines=(), build_delay=0.0, build_error=None, open_error=None,
                 build=None, rich=False, resources=None):
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.test, self.lines = test, list(lines)
        self.out: list[tuple[str, str]] = []
        self.lock = threading.Lock()
        self.build_delay, self.build_error, self.open_error = build_delay, build_error, open_error
        self.build = build
        self.rich = rich
        self.threads: dict[str, threading.Thread] = {}
        self.notify = self.warn = None
        self.built = threading.Event()
        self.loaders = []
        runtime = MagicMock()
        runtime.chats.user = "alice"
        runtime.chats.exists.return_value = True
        runtime.chats.info.return_value = SimpleNamespace(turns=0)
        runtime.chats.list.return_value = [chat_row("c1"), chat_row("other")]
        runtime.agents.overview.return_value = [{"name": "critic", "description": "finds risks"}]
        runtime.scope = SimpleNamespace(chat="c1")
        runtime.uploads = runtime.attachments = runtime.folders = None
        runtime.make_worker = None
        runtime.refresh.return_value = False
        self.runtime = runtime
        self.resources = resources if resources is not None else MagicMock()
        self.opened = Opened(self.resources)
        self.stream = MagicMock()
        self.renderer = MagicMock()

    # ---- fakes ----
    def open(self, settings, notify=None, warn=None):
        self.threads["open"] = threading.current_thread()
        self.notify, self.warn = notify, warn
        if self.open_error is not None:
            raise self.open_error
        return self.opened

    def build_runtime(self, resources, user, notify=None, chat=None):
        self.threads["build"] = threading.current_thread()
        self.notify = notify
        if self.build is not None:
            self.build(notify)
        deadline = time.monotonic() + self.build_delay
        while time.monotonic() < deadline:
            time.sleep(0.01)
        self.built.set()
        if self.build_error is not None:
            raise self.build_error
        return self.runtime

    def _read(self, *_args):
        if not self.lines:
            raise EOFError
        item = self.lines.pop(0)
        return item() if callable(item) else item

    def _print(self, *args, sep=" ", end="\n", file=None, flush=False):
        stream = "err" if file is sys.stderr else "out"
        with self.lock:
            self.out.append((stream, sep.join(map(str, args)) + end))

    def text(self, stream=None):
        with self.lock:
            return "".join(t for s, t in self.out if stream is None or s == stream)

    def loader(self):
        return self.loaders[0] if self.loaders else None

    # ---- the run ----
    def patches(self):
        from deep_agents_demo.ui.cli import loading
        from deep_agents_demo.ui.cli.richui import input_box, mode
        real_loader = loading.Loader

        def make_loader(*args, **kwargs):
            made = real_loader(*args, **kwargs)
            self.loaders.append(made)
            return made
        found = [patch.object(chat, "build_runtime", self.build_runtime),
                 patch.object(chat.Resources, "open", self.open),
                 patch.object(chat, "prepare_workspace"),
                 patch.object(chat, "stream_turn", self.stream),
                 patch.object(chat, "Loader", side_effect=make_loader),
                 patch.object(mode, "use_rich", return_value=self.rich),
                 patch("builtins.print", self._print),
                 patch("builtins.input", self._read)]
        if self.rich:
            self.renderer.close.side_effect = lambda: self._print("<renderer closed>")
            self.box = MagicMock()
            self.box.read.side_effect = self._read

            def make_box(commands, chats, agents, history, label, console=None, dictation=None):
                self.box.providers = (chats, agents)
                self.box.label = label
                return self.box
            found += [patch.object(chat, "_rich_parts", return_value=(self.renderer, MagicMock(), None)),
                      patch.object(input_box, "InputBox", side_effect=make_box)]
        return found

    def run(self, prompt=None, extra=()):
        with contextlib.ExitStack() as stack:
            for p in (*self.patches(), *extra):
                stack.enter_context(p)
            chat.run_chat(make_settings(self.root), "alice", "c1", prompt=prompt)


def wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


# ---- the light entry point ----------------------------------------------------------------------
def run_python(code, *args, timeout=120):
    return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)


CHILD_SETUP = textwrap.dedent('''
    import builtins, dataclasses, json, socket, sys, threading, time
    from pathlib import Path
    def _no(*a, **k): raise OSError("network blocked")
    socket.socket.connect = _no
    socket.create_connection = _no
    root = Path(sys.argv[1])
''')

CHILD_SETTINGS = textwrap.dedent('''
    import deep_agents_demo.ui.cli.main as M
    from deep_agents_demo.config import Paths, Settings
    env = {"OPENAI_API_KEY": "sk-fake", "AGENT_MODEL": "gpt-fake", "OPENAI_BASE_URL": "http://127.0.0.1:9/v1",
           "EMBEDDING_BASE_URL": "http://127.0.0.1:9/v1", "SANDBOX_PROVIDER": "none",
           "MEMORY_ENABLED": "false", "RAG_ENABLED": "false"}
    settings = dataclasses.replace(Settings.from_env(env), paths=Paths(
        data=root / "data", workspace=root / "ws", checkpoints=root / "cp.sqlite"))
    Settings.from_env = classmethod(lambda cls, env=None: settings)
    M.load_dotenv = lambda *a, **k: None
''')


class LightEntryPointTests(unittest.TestCase):
    def test_importing_main_and_repl_loads_nothing_heavy(self):
        result = run_python("import sys, json\nimport deep_agents_demo.ui.cli.main, deep_agents_demo.ui.cli.repl\n"
                            f"print(json.dumps([m for m in {HEAVY!r} if m in sys.modules]))")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout.strip().splitlines()[-1]), [])

    def test_help_loads_nothing_heavy(self):
        code = ("import sys, json\nfrom deep_agents_demo.ui.cli.main import main\n"
                "try:\n    main(['--help'])\nexcept SystemExit as e:\n    code = e.code\n"
                f"print('@@' + json.dumps([code, [m for m in {HEAVY!r} if m in sys.modules]]))")
        result = run_python(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        code, loaded = json.loads(result.stdout.split("@@")[-1])
        self.assertEqual((code, loaded), (0, []))
        self.assertIn("deep-agents-demo", result.stdout)

    def test_a_usage_error_is_the_same_argparse_error_and_exit_2(self):
        from deep_agents_demo.ui.cli import commands, errors
        from deep_agents_demo.ui.cli import main as cli
        self.assertIs(commands.UsageError, errors.UsageError)
        err = io.StringIO()
        with patch.object(cli, "load_dotenv"), patch.object(cli, "run_chat") as run, \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            cli.main(["--thread", ""])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("error: --thread needs a value", err.getvalue())
        run.assert_not_called()

    def test_main_dispatches_to_its_patched_commands(self):
        from deep_agents_demo.ui.cli import main as cli
        settings = Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"})
        with patch.object(cli, "commands") as cmds, patch.object(cli, "run_chat") as run:
            cli.dispatch(settings, cli.parse_args(["--list-threads"])[1])
            cli.dispatch(settings, cli.parse_args(["--prompt", "hi"])[1])
        cmds.list_threads.assert_called_once()
        run.assert_called_once()

    def test_the_prompt_comes_before_the_heavy_imports_and_exit_quits_cleanly(self):
        code = CHILD_SETUP + textwrap.dedent('''
            import importlib.abc, importlib.machinery
            events, lock = [], threading.Lock()
            WATCH = {"deepagents", "openai", "qdrant_client", "langchain", "mem0", "langgraph.graph"}
            class Hook(importlib.abc.MetaPathFinder):
                def find_spec(self, name, path, target=None):
                    if name not in WATCH:
                        return None
                    spec = importlib.machinery.PathFinder.find_spec(name, path)
                    if spec is None or spec.loader is None:
                        return spec
                    real = spec.loader.exec_module
                    def exec_module(module, real=real, name=name):
                        real(module)
                        with lock:
                            events.append("imported " + name)
                    spec.loader.exec_module = exec_module
                    return spec
            sys.meta_path.insert(0, Hook())
        ''') + CHILD_SETTINGS + textwrap.dedent('''
            def fake_input(prompt=""):
                with lock:
                    events.append("prompt")
                return "exit"
            builtins.input = fake_input
            M.main(["--plain", "--user", "probe", "--thread", "c1"])
            with lock:
                print("@@" + json.dumps(events))
        ''')
        with tempfile.TemporaryDirectory() as tmp:
            result = run_python(code, tmp)
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        events = json.loads(result.stdout.split("@@")[-1])
        self.assertIn("prompt", events)
        self.assertEqual(events[0], "prompt", f"a heavy module was imported before the prompt: {events}")

    def test_a_load_error_exits_1_with_the_lines_and_the_traceback(self):
        code = CHILD_SETUP + CHILD_SETTINGS + textwrap.dedent('''
            import contextlib
            from deep_agents_demo.ui.cli import repl
            @contextlib.contextmanager
            def fake_open(*a, **k):
                yield object()
            def fake_build(*a, **k):
                raise RuntimeError("boom")
            repl.Resources.open = fake_open
            repl.build_runtime = fake_build
            builtins.input = lambda prompt="": "hello"
            M.main(["--plain", "--user", "probe", "--thread", "c1"])
        ''')
        with tempfile.TemporaryDirectory() as tmp:
            result = run_python(code, tmp, timeout=60)
        self.assertEqual(result.returncode, 1, result.stderr[-3000:])
        both = result.stdout + result.stderr
        self.assertIn("Couldn't start: boom", both)
        self.assertIn("What you typed was not sent: hello", both)
        self.assertIn("Traceback (most recent call last)", result.stderr)
        self.assertIn("RuntimeError: boom", result.stderr)
        self.assertIn("fake_build", result.stderr, "the original traceback")


# ---- the guard ----------------------------------------------------------------------------------
class RealDataGuardTests(unittest.TestCase):
    def test_the_guard_refuses_the_real_data_and_checkpoints(self):
        import sqlite3

        from deep_agents_demo import config
        before = list(real_data_guard.HITS)
        try:
            for path in (config.DATA / "never.sqlite", config.CHECKPOINTS):
                with self.subTest(path=path), self.assertRaises(real_data_guard.RealDataOpened):
                    sqlite3.connect(str(path))
            from qdrant_client import QdrantClient
            with self.assertRaises(real_data_guard.RealDataOpened):
                QdrantClient(path=str(config.DATA / "qdrant"))
            self.assertFalse((config.DATA / "never.sqlite").exists())
            with tempfile.TemporaryDirectory() as tmp:
                sqlite3.connect(str(Path(tmp) / "fine.sqlite")).close()
        finally:
            real_data_guard.HITS[:] = before


# ---- the patch seams ----------------------------------------------------------------------------
class PatchSeamTests(unittest.TestCase):
    def test_the_patched_resources_and_build_runtime_are_the_ones_called(self):
        start = Start(self, ["hello"])
        before = list(real_data_guard.HITS)
        start.run()
        self.assertEqual(real_data_guard.HITS, before)
        self.assertIn("open", start.threads, "the patched Resources.open ran")
        self.assertIn("build", start.threads, "the patched build_runtime ran")
        start.stream.assert_called_once()
        self.assertIs(start.stream.call_args.args[0], start.runtime.agent)
        self.assertEqual(start.stream.call_args.args[1], "hello")
        self.assertTrue(start.opened.closed.is_set())

    def test_one_shot_loads_up_front_through_the_same_seams(self):
        start = Start(self)
        start.run(prompt="hello")
        self.assertIs(start.threads["build"], threading.main_thread())
        start.stream.assert_called_once()
        self.assertEqual(start.text(), "")
        self.assertTrue(start.opened.closed.is_set())


# ---- a line sent before loading finishes ---------------------------------------------------------
class EarlyLineTests(unittest.TestCase):
    def test_a_message_sent_at_once_waits_shows_loading_then_runs(self):
        start = Start(self, ["hello"], build_delay=0.8)
        start.run()
        text = start.text()
        self.assertIn("Loading… ", text)
        self.assertEqual(text.count("Loading… 1 s"), 1)
        start.stream.assert_called_once()
        self.assertEqual(start.stream.call_args.args[1], "hello")
        self.assertIsNot(start.threads["build"], threading.main_thread())

    def test_no_loading_line_when_the_wait_is_short(self):
        start = Start(self, [lambda: (start.built.wait(5), time.sleep(0.2), "hello")[2]])
        start.run()
        self.assertNotIn("Loading…", start.text())
        start.stream.assert_called_once()

    def test_slash_commands_while_loading_wait_then_run_as_today(self):
        start = Start(self, ["/help"], build_delay=0.5)
        start.run()
        text = start.text()
        self.assertIn(chat_session.HELP, text)
        self.assertLess(text.index("Loading…"), text.index(chat_session.HELP))
        start = Start(self, ["/switch other", "/threads"], build_delay=0.5)
        start.run()
        self.assertIn("Switched to 'other' (0 turns).", start.text())
        self.assertEqual(start.runtime.scope.chat, "other")

    def test_an_empty_first_line_waits_and_sends_nothing(self):
        start = Start(self, ["", "hello"], build_delay=0.4)
        start.run()
        self.assertEqual(start.stream.call_count, 1)
        self.assertEqual(start.stream.call_args.args[1], "hello")

    def test_the_prompt_label_is_the_thread_before_loading(self):
        labels = []
        start = Start(self, build_delay=0.3)
        start.run(extra=[patch("builtins.input", lambda prompt: (labels.append(prompt), "exit")[1])])
        self.assertEqual(labels, ["\n[c1] You: "])

    def test_switch_completion_lists_no_chats_until_ready_then_the_chats(self):
        release = threading.Event()
        seen = {}

        def first():
            chats, agents = start.box.providers
            seen["chats"], seen["agents"] = chats(), agents()
            release.set()
            return "/help"

        def second():
            chats, agents = start.box.providers
            seen["chats after"], seen["agents after"] = chats(), agents()
            return "exit"
        start = Start(self, [first, second], rich=True, build=lambda _notify: release.wait(5))
        start.run()
        self.assertEqual((seen["chats"], seen["agents"]), ([], []))
        self.assertEqual([c.name for c in seen["chats after"]], ["c1", "other"])
        self.assertEqual(seen["agents after"], [("critic", "finds risks")])
        self.assertEqual(start.box.label, "c1")
        self.assertEqual(start.box.read.call_args_list[0].args, ("c1",))


# ---- quitting while loading ----------------------------------------------------------------------
class QuitWhileLoadingTests(unittest.TestCase):
    def test_exit_while_loading_cancels_joins_and_closes(self):
        start = Start(self, ["exit"], build_delay=0.6)
        began = time.monotonic()
        start.run()
        took = time.monotonic() - began
        loader = start.loader()
        self.assertTrue(loader.cancel.is_set())
        self.assertFalse(loader.thread.is_alive(), "run_chat returned while its loader still ran")
        self.assertTrue(start.opened.closed.is_set(), "what the loader opened is closed")
        self.assertLess(took, 1.6)
        start.stream.assert_not_called()
        start.runtime.refresh.assert_not_called()

    def test_eof_while_loading_quits_the_same_way(self):
        start = Start(self, [], build_delay=0.4)
        start.run()
        self.assertTrue(start.loader().cancel.is_set())
        self.assertFalse(start.loader().thread.is_alive())
        self.assertTrue(start.opened.closed.is_set())

    def test_a_loader_that_finished_just_as_the_user_quit_is_still_closed(self):
        def quit_after_ready():
            self.assertTrue(start.loader().ready.wait(5))
            return "exit"
        start = Start(self, [quit_after_ready])
        start.run()
        self.assertTrue(start.opened.closed.is_set(), "nobody closed what the loader handed over")
        self.assertIs(start.opened.closed_on, threading.main_thread())

    def test_ctrl_c_while_waiting_quits_cleanly_restores_the_handler_and_closes(self):
        original = signal.getsignal(signal.SIGINT)
        stray = []

        def guard(_signum, _frame):
            stray.append(True)
        signal.signal(signal.SIGINT, guard)
        self.addCleanup(signal.signal, signal.SIGINT, original)
        start = Start(self, ["hello"], build_delay=0.9)

        def press():
            if wait_until(lambda: "Loading…" in start.text()):
                signal.raise_signal(signal.SIGINT)
        presser = threading.Thread(target=press, daemon=True)
        signal.signal(signal.SIGINT, signal.default_int_handler)  # as in the app
        try:
            presser.start()
            start.run()  # no KeyboardInterrupt: a clean quit
        finally:
            handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, guard)
        presser.join(5)
        self.assertIs(handler, signal.default_int_handler, "the previous SIGINT handler is restored")
        self.assertEqual(stray, [])
        start.stream.assert_not_called()
        self.assertFalse(start.loader().thread.is_alive())
        self.assertTrue(start.opened.closed.is_set(), "what the loader opened is closed")


# ---- loader failures -----------------------------------------------------------------------------
class LoaderFailureTests(unittest.TestCase):
    def run_failing(self, start):
        try:
            start.run()
        except Exception as error:  # not assertRaises: it drops the traceback
            return error
        self.fail("the load error was not raised")

    def test_build_runtime_raising_closes_the_resources_and_reraises_at_the_next_line(self):
        boom = RuntimeError("boom")
        start = Start(self, ["hello", "never read"], build_error=boom)
        error = self.run_failing(start)
        self.assertIs(error, boom, "the same exception object")
        self.assertTrue(start.opened.closed.is_set(), "the loader closed what it opened")
        self.assertIsNot(start.opened.closed_on, threading.main_thread())
        self.assertEqual(start.lines, ["never read"], "raised at the first line")
        frames = [f.name for f in traceback.extract_tb(error.__traceback__)]
        self.assertIn("build_runtime", frames, "the original traceback")
        text = start.text()
        self.assertIn("Couldn't start: boom\n", text)
        self.assertIn("What you typed was not sent: hello\n", text)
        start.stream.assert_not_called()

    def test_rich_closes_the_renderer_before_the_lines(self):
        start = Start(self, ["hello"], build_error=RuntimeError("boom\nsecond line"), rich=True)
        self.run_failing(start)
        text = start.text()
        self.assertIn("<renderer closed>", text)
        self.assertLess(text.index("<renderer closed>"), text.index("Couldn't start: boom\n"))
        self.assertNotIn("second line", text)

    def test_an_empty_line_has_no_not_sent_line(self):
        start = Start(self, [""], build_error=RuntimeError("boom"))
        self.run_failing(start)
        self.assertIn("Couldn't start: boom", start.text())
        self.assertNotIn("What you typed", start.text())

    def test_exit_after_the_load_failed_reports_and_raises_without_a_not_sent_line(self):
        boom = RuntimeError("boom")

        def exit_after_failure():
            self.assertTrue(start.loader().ready.wait(5))
            return "exit"
        start = Start(self, [exit_after_failure], build_error=boom)
        self.assertIs(self.run_failing(start), boom)
        self.assertIn("Couldn't start: boom", start.text())
        self.assertNotIn("What you typed", start.text())

    def test_the_qdrant_folder_lock_is_said_plainly(self):
        lock = RuntimeError("Storage folder C:/x/data/qdrant is already accessed by another instance of "
                            "Qdrant client. If you require concurrent access, use Qdrant server instead.")
        start = Start(self, ["hello"], open_error=lock)
        self.assertIs(self.run_failing(start), lock)
        self.assertIn("Couldn't start: the document index is in use by another copy of the app\n", start.text())


# ---- start-up output -----------------------------------------------------------------------------
class NoticeTests(unittest.TestCase):
    def test_a_notice_during_the_prompt_is_printed_after_the_line(self):
        snapshot = {}

        def first():
            self.assertTrue(start.loader().ready.wait(5))
            snapshot["text"] = start.text()
            return "/help"
        start = Start(self, [first], build=lambda notify: notify(NOTICE))
        start.run()
        self.assertNotIn(NOTICE, snapshot["text"], "printed in the middle of the prompt")
        text = start.text()
        self.assertIn(NOTICE, text)
        self.assertLess(text.index(NOTICE), text.index(chat_session.HELP))

    def test_rich_a_notice_while_the_box_is_shown_appears_after_the_line(self):
        snapshot = {}

        def first():
            self.assertTrue(start.loader().ready.wait(5))
            snapshot["text"] = start.text()
            return "/help"
        start = Start(self, [first], build=lambda notify: notify(NOTICE), rich=True)
        start.run()
        self.assertNotIn(NOTICE, snapshot["text"])
        self.assertIn(NOTICE, start.text())

    def test_notices_after_the_handover_are_printed_at_once(self):
        seen = {}

        def turn(*_args, **_kwargs):
            start.notify("Connected to OpenShell (first use in this session).")
            start.warn("Embedding request failed; retrying in 1 s")
            seen["text"], seen["err"] = start.text(), start.text("err")
            seen["thread"] = threading.current_thread()
        start = Start(self, ["hello"])
        start.stream.side_effect = turn
        start.run()
        self.assertIsNot(seen["thread"], threading.main_thread(), "from the reply's worker thread")
        self.assertIn("Connected to OpenShell (first use in this session).", seen["text"])
        self.assertIn("Embedding request failed; retrying in 1 s", seen["err"])


# ---- threads -------------------------------------------------------------------------------------
class ThreadTests(unittest.TestCase):
    def test_the_recorder_replies_and_session_are_built_on_the_main_thread(self):
        from deep_agents_demo.ui.cli import reply
        made = {}
        real_recorder, real_session, real_init = chat.RunRecorder, chat.ChatSession, reply.Replies.__init__

        def recorder(*args, **kwargs):
            made["recorder"] = threading.current_thread()
            return real_recorder(*args, **kwargs)

        def session(*args, **kwargs):
            made["session"] = threading.current_thread()
            return real_session(*args, **kwargs)

        def replies_init(self, *args, **kwargs):
            made["replies"] = threading.current_thread()
            real_init(self, *args, **kwargs)
        start = Start(self, ["hello"])
        start.run(extra=[patch.object(chat, "RunRecorder", side_effect=recorder),
                         patch.object(chat, "ChatSession", side_effect=session),
                         patch.object(reply.Replies, "__init__", replies_init)])
        self.assertEqual(made, {"recorder": threading.main_thread(), "session": threading.main_thread(),
                                "replies": threading.main_thread()})
        self.assertIsNot(start.threads["build"], threading.main_thread(), "the agent is built by the loader")

    def test_sqlite_from_the_loader_thread_is_used_and_closed_on_the_main_thread_with_tokens(self):
        from support.chat_harness import Say, Talker, graph

        from deep_agents_demo.persistence.runs import RunStore
        from deep_agents_demo.providers.chat import usage_counter
        resources = MagicMock()
        start = Start(self, ["hi"], resources=resources)
        made = {}

        def open_store(settings, notify=None, warn=None):
            made["thread"] = threading.current_thread()
            store = RunStore(start.root / "runs.sqlite")
            resources.runs = store
            start.opened.on_close = store.close
            return start.opened
        agent = graph(Talker(script=[Say("hello there", usage=(10, 5))], callbacks=[usage_counter()]))
        start.runtime.agent = agent
        start.run(extra=[patch.object(chat, "stream_turn", chat.stream_turn),
                         patch.object(chat.Resources, "open", open_store)])
        self.assertIsNot(made["thread"], threading.main_thread())
        self.assertIs(start.opened.closed_on, threading.main_thread())
        store = RunStore(start.root / "runs.sqlite")
        try:
            run = store.recent("alice")[0]
        finally:
            store.close()
        self.assertEqual((run.model_calls, run.input_tokens, run.output_tokens, run.status), (1, 10, 5, "done"))


if __name__ == "__main__":
    unittest.main()
