"""Errors the CLI reports without loading the agent stack (``main`` imports this up front)."""
import sys
from contextlib import contextmanager

from deep_agents_demo.persistence.files import unportable_path
from deep_agents_demo.ui.cli.visible import one_row


def bad_new_name(name: str) -> str:
    """Why a chat can't be started under ``name``, which ``chats.valid_new_name`` refused."""
    return (f"Can't start a chat named {name!r}: {unportable_path(name)}. "
            "Pick another name, such as 'project-notes'.")


@contextmanager
def opening_features():
    """For a one-shot command, around opening a feature: a wrong or missing setting or key is
    refused there with a ValueError written for the user, so it is one line on stderr and exit 1.
    Only a plain ValueError: a subclass (bad JSON, bad bytes) is a bug and keeps its traceback."""
    try:
        yield
    except ValueError as error:
        if type(error) is not ValueError:
            raise
        print(one_row(error, strict=True), file=sys.stderr)
        raise SystemExit(1) from None


def files_unreadable(error: OSError) -> str:
    """The line for an outputs index that another program holds (or that can't be read)."""
    return f"The file list can't be read right now ({one_row(error, strict=True)}); try again."


class UsageError(Exception):
    """The user asked for something that can't be done as given."""
