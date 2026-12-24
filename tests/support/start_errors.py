"""Runs a start-up path with a made-up error and keeps what the user would see."""
import contextlib
import io
from pathlib import Path
from unittest.mock import patch

from deep_agents_demo.config import Settings
from deep_agents_demo.ui.cli import commands, repl


def settings():
    return Settings.from_env({"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"})


def outcome(run):
    """(exit code or the exception's type, stderr, stdout)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            run()
            code = None
        except SystemExit as stop:
            code = stop.code
        except Exception as error:
            code = type(error)
    return code, err.getvalue(), out.getvalue()


def prompt(opened=None, built=None):
    with patch.object(repl.Resources, "open", side_effect=opened), \
            patch.object(repl, "build_runtime", side_effect=built), patch.object(repl, "prepare_workspace"):
        return outcome(lambda: repl.run_chat(settings(), "al", "c1", prompt="hi"))


def index_docs(error):
    with patch.object(commands, "document_index", side_effect=error), patch.object(commands, "prepare_workspace"):
        return outcome(lambda: commands.index_docs(settings(), Path(".")))
