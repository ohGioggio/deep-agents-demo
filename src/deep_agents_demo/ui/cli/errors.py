"""Errors the CLI reports without loading the agent stack (``main`` imports this up front)."""


class UsageError(Exception):
    """The user asked for something that can't be done as given."""
