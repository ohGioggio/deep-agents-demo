"""Settings, CLI dispatch and the chat entry point."""
import contextlib
import io
import unittest
from unittest.mock import MagicMock, patch

from deep_agents_demo.config import ChatSettings, Settings
from deep_agents_demo.ui.cli import commands
from deep_agents_demo.ui.cli import main as cli
from deep_agents_demo.ui.cli import repl as chat, session as chat_session


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        s = Settings.from_env({})
        self.assertEqual((s.memory.enabled, s.memory.recall_mode, s.rag_enabled), (True, "auto", True))
        self.assertEqual((s.embeddings.model, s.embeddings.dimensions, s.embeddings.batch_size),
                         ("text-embedding-3-small", 1536, 16))
        self.assertEqual((s.sandbox.provider, s.sandbox.openshell_workdir), ("none", "/sandbox"))
        self.assertEqual(s.requests_per_minute, 0)

    def test_chat_requests_time_out(self):
        """A hung request fails after API_TIMEOUT_SECONDS and is retried, instead of waiting forever."""
        from deep_agents_demo.providers.chat import chat_model
        chat = dict(OPENAI_API_KEY="key", AGENT_MODEL="model")
        self.assertEqual(Settings.from_env({}).request_timeout, 120)
        self.assertEqual(chat_model(Settings.from_env(chat)).request_timeout, 120)
        self.assertEqual(chat_model(Settings.from_env({**chat, "API_TIMEOUT_SECONDS": "45"})).request_timeout, 45)
        with self.assertRaisesRegex(ValueError, "API_TIMEOUT_SECONDS must be at least 1"):
            Settings.from_env({"API_TIMEOUT_SECONDS": "0"})

    def test_blank_values_fall_back_to_the_chat_settings(self):
        s = Settings.from_env({"OPENAI_API_KEY": "chat-key", "AGENT_MODEL": "chat-model",
                               "OPENAI_BASE_URL": "http://local/v1", "MEMORY_MODEL": "  ",
                               "EMBEDDING_API_KEY": "", "EMBEDDING_BASE_URL": "http://local/v1"})
        self.assertEqual((s.memory.model, s.memory.api_key, s.memory.base_url),
                         ("chat-model", "chat-key", "http://local/v1"))
        self.assertEqual(s.embeddings.api_key, "chat-key")
        own = Settings.from_env({"OPENAI_API_KEY": "chat-key", "EMBEDDING_API_KEY": "embed-key"})
        self.assertEqual(own.embeddings.api_key, "embed-key")

    def test_values_are_parsed(self):
        s = Settings.from_env({"MEMORY_ENABLED": "FALSE", "RAG_ENABLED": "false",
                               "MEMORY_RECALL": "Tool", "SANDBOX_PROVIDER": "OpenShell",
                               "EMBEDDING_DIMENSIONS": "4096", "API_REQUESTS_PER_MINUTE": "40"})
        self.assertEqual((s.memory.enabled, s.rag_enabled, s.memory.recall_mode, s.sandbox.provider),
                         (False, False, "tool", "openshell"))
        self.assertEqual((s.embeddings.dimensions, s.requests_per_minute), (4096, 40.0))

    def test_invalid_settings_are_reported_up_front(self):
        for env, message in (({"MEMORY_RECALL": "sometimes"}, "MEMORY_RECALL must be one of"),
                             ({"SANDBOX_PROVIDER": "local"}, "SANDBOX_PROVIDER must be one of"),
                             ({"SANDBOX_PROVIDER": "daytona"}, "DAYTONA_API_KEY"),
                             ({"EMBEDDING_DIMENSIONS": "big"}, "EMBEDDING_DIMENSIONS must be a number"),
                             ({"EMBEDDING_BATCH_SIZE": "0"}, "at least 1"),
                             ({"API_REQUESTS_PER_MINUTE": "fast"}, "must be a number")):
            with self.subTest(env=env), self.assertRaisesRegex(ValueError, message):
                Settings.from_env(env)

    def test_chat_problem(self):
        self.assertIsNone(ChatSettings("key", "model", None).problem())
        for api_key, model in ((None, "model"), ("key", None), ("your-api-key", "model"),
                               ("key", "your-model-id")):
            self.assertIn("OPENAI_API_KEY", ChatSettings(api_key, model, None).problem())

    def test_agent_settings(self):
        import os
        from pathlib import Path
        base = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        settings = Settings.from_env({**base, "AGENT_DIRS": f"one{os.pathsep}~/two"})
        self.assertEqual(settings.agent_dirs, (Path("one"), Path("~/two").expanduser()))
        self.assertEqual(Settings.from_env(base).subagent_max_calls, 25)
        self.assertEqual(Settings.from_env(base).agent_dirs, ())
        with self.assertRaisesRegex(ValueError, "SUBAGENT_MAX_CALLS"):
            Settings.from_env({**base, "SUBAGENT_MAX_CALLS": "0"})

    def test_bad_home_in_agent_dirs_is_a_settings_error(self):
        with patch("pathlib.Path.expanduser", side_effect=RuntimeError("Could not determine home directory.")):
            with self.assertRaisesRegex(ValueError, "AGENT_DIRS"):
                Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m", "AGENT_DIRS": "~nobody/x"})

    def test_orchestration_settings(self):
        base = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        settings = Settings.from_env(base)
        self.assertEqual((settings.plan_max_attempts, settings.orchestration_max_calls,
                          settings.subagent_max_parallel), (2, 150, 3))
        for name in ("PLAN_MAX_ATTEMPTS", "ORCHESTRATION_MAX_CALLS", "SUBAGENT_MAX_PARALLEL"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                Settings.from_env({**base, name: "0"})

    def test_swarm_settings(self):
        base = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        settings = Settings.from_env(base)
        self.assertEqual((settings.swarm_max_tasks, settings.swarm_max_parallel), (8, 3))
        self.assertEqual(Settings.from_env({**base, "SWARM_MAX_TASKS": "5"}).swarm_max_tasks, 5)
        # a blank SWARM_MAX_PARALLEL takes SUBAGENT_MAX_PARALLEL; a value of its own wins
        self.assertEqual(Settings.from_env({**base, "SUBAGENT_MAX_PARALLEL": "5"}).swarm_max_parallel, 5)
        self.assertEqual(Settings.from_env({**base, "SUBAGENT_MAX_PARALLEL": "5",
                                            "SWARM_MAX_PARALLEL": " "}).swarm_max_parallel, 5)
        self.assertEqual(Settings.from_env({**base, "SUBAGENT_MAX_PARALLEL": "5",
                                            "SWARM_MAX_PARALLEL": "2"}).swarm_max_parallel, 2)
        for name, value in (("SWARM_MAX_TASKS", "1"), ("SWARM_MAX_PARALLEL", "0")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                Settings.from_env({**base, name: value})

    def test_room_max_turns(self):
        base = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        self.assertEqual(Settings.from_env(base).room_max_turns, 12)
        with self.assertRaisesRegex(ValueError, "ROOM_MAX_TURNS"):
            Settings.from_env({**base, "ROOM_MAX_TURNS": "0"})

    def test_room_recent_turns(self):
        base = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        self.assertEqual(Settings.from_env(base).room_recent_turns, 3)
        self.assertEqual(Settings.from_env({**base, "ROOM_RECENT_TURNS": "5"}).room_recent_turns, 5)
        with self.assertRaisesRegex(ValueError, "ROOM_RECENT_TURNS"):
            Settings.from_env({**base, "ROOM_RECENT_TURNS": "0"})

    def test_room_opening_round(self):
        base = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        self.assertTrue(Settings.from_env(base).room_opening_round)
        self.assertFalse(Settings.from_env({**base, "ROOM_OPENING_ROUND": "false"}).room_opening_round)

    def test_room_format(self):
        base = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        self.assertEqual(Settings.from_env(base).room_format, "moderated")
        self.assertEqual(Settings.from_env({**base, "ROOM_FORMAT": "Debate"}).room_format, "debate")
        with self.assertRaisesRegex(ValueError, "ROOM_FORMAT must be one of: moderated, roundrobin, debate, redteam"):
            Settings.from_env({**base, "ROOM_FORMAT": "town-hall"})

    def test_attach_settings(self):
        base = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        attach = Settings.from_env(base).attach
        self.assertEqual((attach.max_mb, attach.markdown_max_mb, attach.convert_timeout), (50, 5, 300))
        attach = Settings.from_env({**base, "ATTACH_MAX_MB": "20", "ATTACH_MARKDOWN_MAX_MB": "2",
                                    "ATTACH_CONVERT_TIMEOUT": "60"}).attach
        self.assertEqual((attach.max_mb, attach.markdown_max_mb, attach.convert_timeout), (20, 2, 60))
        for name in ("ATTACH_MAX_MB", "ATTACH_MARKDOWN_MAX_MB", "ATTACH_CONVERT_TIMEOUT"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                Settings.from_env({**base, name: "0"})
            with self.subTest(name=name, value="big"), self.assertRaisesRegex(ValueError, f"{name} must be a number"):
                Settings.from_env({**base, name: "big"})

    def test_settings_are_immutable(self):
        with self.assertRaises(Exception):
            Settings.from_env({}).rag_enabled = False


class DispatchTests(unittest.TestCase):
    def dispatch(self, *argv, env=None):
        settings = Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"} if env is None else env)
        _parser, args = cli.parse_args(list(argv))
        with patch.object(cli, "commands") as cmds, patch.object(cli, "run_chat") as run:
            cmds.UsageError = commands.UsageError
            cli.dispatch(settings, args)
        return cmds, run

    def test_each_flag_runs_its_command(self):
        cmds, run = self.dispatch("--list-threads", "--user", "alice")
        cmds.list_threads.assert_called_once()
        self.assertEqual(cmds.list_threads.call_args.args[1:], ("alice", "city-demo"))
        run.assert_not_called()
        cmds, _ = self.dispatch("--rename-thread", "a", "b")
        self.assertEqual(cmds.rename_thread.call_args.args[2:], ("a", "b"))
        cmds, _ = self.dispatch("--delete-thread", "a", "--yes")
        self.assertTrue(cmds.delete_thread.call_args.kwargs["yes"])

    def test_chat_needs_a_model_but_management_does_not(self):
        with self.assertRaisesRegex(commands.UsageError, "OPENAI_API_KEY"):
            self.dispatch("--prompt", "hi", env={})
        cmds, _ = self.dispatch("--list-threads", env={})
        cmds.list_threads.assert_called_once()
        _, run = self.dispatch("--prompt", "hi", "--thread", "t1")
        self.assertEqual(run.call_args.args[1:], ("demo-user", "t1", "hi"))

    def test_an_empty_value_is_a_usage_error_and_runs_nothing(self):
        argvs = (["--list-files", ""], ["--show-thread", ""], ["--delete-thread", " "],
                 ["--rename-thread", "", "new"], ["--rename-thread", "old", ""], ["--index-docs", ""],
                 ["--show-run", ""], ["--user", ""], ["--thread", " "], ["--prompt", ""])
        for argv in argvs:
            with self.subTest(argv=argv), patch.object(cli, "commands") as cmds, \
                    patch.object(cli, "run_chat") as run:
                cmds.UsageError = commands.UsageError
                _parser, args = cli.parse_args(argv)
                with self.assertRaisesRegex(commands.UsageError, f"{argv[0]} needs a value"):
                    cli.dispatch(Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}), args)
                self.assertEqual(cmds.mock_calls, [])
                run.assert_not_called()

    def test_an_empty_value_exits_2_with_the_message_on_stderr(self):
        err = io.StringIO()
        settings = Settings.from_env({})
        with patch.object(cli, "load_dotenv"), patch.object(cli.Settings, "from_env", return_value=settings), \
                patch.object(cli, "run_chat") as run, contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as caught:
            cli.main(["--show-thread", ""])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--show-thread needs a value", err.getvalue())
        run.assert_not_called()


class PlainFlagTests(unittest.TestCase):
    def test_plain_flag(self):
        self.assertFalse(cli.parse_args([])[1].plain)
        self.assertTrue(cli.parse_args(["--plain"])[1].plain)
        run = DispatchTests.dispatch.__get__(self)
        _, run_chat = run("--plain")
        self.assertTrue(run_chat.call_args.kwargs["plain"])


class FileOutputSettingTests(unittest.TestCase):
    def test_file_output_setting(self):
        self.assertEqual(Settings.from_env({}).file_output, "auto")
        self.assertEqual(Settings.from_env({"FILE_OUTPUT": "Never"}).file_output, "never")
        with self.assertRaisesRegex(ValueError, "FILE_OUTPUT must be one of: auto, always, never"):
            Settings.from_env({"FILE_OUTPUT": "sometimes"})


class ListFilesFlagTests(unittest.TestCase):
    def test_list_files_flag(self):
        self.dispatch = DispatchTests.dispatch.__get__(self)
        cmds, _ = self.dispatch("--list-files", "parks", "--user", "alice")
        cmds.list_files.assert_called_once()
        self.assertEqual(cmds.list_files.call_args.args[1:], ("alice", "parks"))


class RunChatTests(unittest.TestCase):
    def test_a_slash_command_as_prompt_runs_once_and_exits(self):
        runtime = MagicMock()
        runtime.chats.exists.return_value = False
        runtime.chats.list.return_value = []
        with patch.object(chat, "build_runtime", return_value=runtime), patch.object(chat, "Resources"), \
                patch.object(chat, "prepare_workspace"), \
                patch.object(chat, "stream_turn") as stream, \
                patch("builtins.print") as printed, contextlib.redirect_stdout(io.StringIO()) as out:
            chat.run_chat(Settings.from_env({}), "alice", "t1", prompt="/threads")
        self.assertEqual(out.getvalue(), "", "everything goes through print, which is patched")
        printed.assert_called()
        stream.assert_not_called()
        runtime.chats.list.assert_called_once()

    def test_a_prompt_streams_one_turn(self):
        runtime = MagicMock()
        runtime.chats.user = "alice"
        with patch.object(chat, "build_runtime", return_value=runtime), patch.object(chat, "Resources"), \
                patch.object(chat, "prepare_workspace"), \
                patch.object(chat, "stream_turn") as stream:
            chat.run_chat(Settings.from_env({}), "alice", "t1", prompt="hello")
        stream.assert_called_once()
        self.assertEqual(stream.call_args.args[1], "hello")

    def test_ctrl_c_mid_turn_closes_the_live_view_before_teardown(self):
        log = []

        @contextlib.contextmanager
        def resources(*_args, **_kwargs):
            try:
                yield MagicMock()
            finally:
                log.append("teardown")
        renderer = MagicMock()
        renderer.close.side_effect = lambda: log.append("close")
        box = MagicMock()
        box.read.return_value = "hello"
        runtime = MagicMock()
        runtime.chats.user = "alice"
        from deep_agents_demo.ui.cli.richui import input_box, mode
        with patch.object(chat, "build_runtime", return_value=runtime), \
                patch.object(chat.Resources, "open", resources), \
                patch.object(chat, "prepare_workspace"), \
                patch.object(mode, "use_rich", return_value=True), \
                patch.object(chat, "_rich_parts", return_value=(renderer, MagicMock(), None)), \
                patch.object(input_box, "InputBox", return_value=box), \
                patch.object(chat, "stream_turn", side_effect=KeyboardInterrupt), \
                patch("builtins.print"):
            with self.assertRaises(KeyboardInterrupt):
                chat.run_chat(Settings.from_env({}), "alice", "t1")
        self.assertEqual(log, ["close", "teardown"])


class RegistryTests(unittest.TestCase):
    def test_every_command_is_in_help_and_dispatches(self):
        for name, method in chat.COMMANDS.items():
            names, usage, _summary = method.command
            self.assertIn(usage, chat_session.HELP)
            self.assertIn(name, names)
        self.assertEqual(chat_session.COMMANDS["chats"], chat_session.COMMANDS["threads"])
        said = []
        session = chat_session.ChatSession(MagicMock(), "c1", say=said.append)
        self.assertTrue(session.handle("/HELP"))
        self.assertEqual(said[-1], chat_session.HELP)
        session.handle("/nope")
        self.assertIn("Unknown command /nope", said[-1])


if __name__ == "__main__":
    unittest.main()
