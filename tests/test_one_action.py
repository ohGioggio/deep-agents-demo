"""One action per run (A2): two actions together run nothing, and --clear-sandbox asks first."""
import contextlib
import io
import itertools
import unittest
from unittest.mock import MagicMock, patch

from deep_agents_demo.config import Settings
from deep_agents_demo.ui.cli import commands
from deep_agents_demo.ui.cli import main as cli

ACTIONS = (["--clear-sandbox"], ["--tidy-sandbox"], ["--check-decider"], ["--list-threads"],
           ["--list-files", "c"], ["--show-thread", "c"], ["--delete-thread", "c"],
           ["--rename-thread", "a", "b"], ["--runs"], ["--list-decisions"], ["--show-run", "r1"],
           ["--index-docs", "docs"], ["--prompt", "hi"])


def settings():
    return Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"})


def dispatch(*argv):
    _parser, args = cli.parse_args(list(argv))
    with patch.object(cli, "commands") as cmds, patch.object(cli, "run_chat") as run:
        cli.dispatch(settings(), args)
    return cmds, run


class OneActionTests(unittest.TestCase):
    def test_any_two_actions_are_refused_and_nothing_runs(self):
        for first, second in itertools.combinations(ACTIONS, 2):
            with self.subTest(first=first[0], second=second[0]):
                _parser, args = cli.parse_args(["--user", "al", *first, *second])
                with patch.object(cli, "commands") as cmds, patch.object(cli, "run_chat") as run:
                    with self.assertRaises(commands.UsageError) as caught:
                        cli.dispatch(settings(), args)
                self.assertIn(first[0], str(caught.exception))
                self.assertIn(second[0], str(caught.exception))
                self.assertEqual(cmds.mock_calls, [])
                run.assert_not_called()

    def test_a_zero_count_is_still_an_action(self):
        for flag in ("--runs", "--list-decisions"):
            with self.subTest(flag=flag), self.assertRaisesRegex(commands.UsageError, flag):
                dispatch(flag, "0", "--list-threads")

    def test_a_dry_run_with_both_sandbox_flags_clears_nothing(self):
        with self.assertRaisesRegex(commands.UsageError, "--clear-sandbox and --tidy-sandbox"):
            dispatch("--user", "al", "--tidy-sandbox", "--clear-sandbox", "--dry-run")

    def test_one_action_with_its_options_still_runs(self):
        cmds, _ = dispatch("--user", "al", "--tidy-sandbox", "--dry-run")
        cmds.tidy_openshell_sandbox.assert_called_once()
        cmds, _ = dispatch("--user", "al", "--thread", "t", "--delete-thread", "c", "--yes")
        cmds.delete_thread.assert_called_once()
        cmds, _ = dispatch("--clear-sandbox", "--yes")
        self.assertIs(cmds.clear_openshell_sandbox.call_args.kwargs["yes"], True)
        cmds, _ = dispatch("--clear-sandbox")
        self.assertIs(cmds.clear_openshell_sandbox.call_args.kwargs["yes"], False)
        _, run = dispatch("--prompt", "hi", "--verbose", "--plain", "--thread", "t")
        run.assert_called_once()
        _, run = dispatch()
        run.assert_called_once()


class ClearSandboxAsksTests(unittest.TestCase):
    def clear(self, ask, yes=False):
        config = Settings.from_env({"SANDBOX_PROVIDER": "openshell"})
        with patch.object(commands, "sandbox_backend") as backend, \
                patch.object(commands, "clear_sandbox", return_value=(2, 1)) as clear, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            commands.clear_openshell_sandbox(config, yes=yes, ask=ask)
        return backend, clear, out.getvalue()

    def test_no_answer_means_no(self):
        for answer in ("", "n", "no", "anything", EOFError(), KeyboardInterrupt()):
            with self.subTest(answer=answer):
                ask = MagicMock(side_effect=[answer])
                backend, clear, out = self.clear(ask)
                ask.assert_called_once()
                backend.assert_not_called()
                clear.assert_not_called()
                self.assertIn("Nothing was cleared", out)

    def test_yes_typed_or_flagged_clears(self):
        for answer in ("y", " YES "):
            with self.subTest(answer=answer):
                _, clear, out = self.clear(lambda _q: answer)
                clear.assert_called_once()
                self.assertIn("Cleared 2 entries", out)
        ask = MagicMock()
        _, clear, _ = self.clear(ask, yes=True)
        ask.assert_not_called()
        clear.assert_called_once()

    def test_without_openshell_it_fails_before_asking(self):
        ask = MagicMock()
        with self.assertRaises(commands.UsageError):
            commands.clear_openshell_sandbox(Settings.from_env({}), ask=ask)
        ask.assert_not_called()


if __name__ == "__main__":
    unittest.main()
