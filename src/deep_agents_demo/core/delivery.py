"""The refusal a file delivery can end in, shared by the files feature and pipelines."""


class DeliveryRefused(Exception):
    """A file that wasn't delivered; ``str(error)`` is the message for the agent (or the pipeline)."""
