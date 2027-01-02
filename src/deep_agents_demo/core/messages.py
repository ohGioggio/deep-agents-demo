"""Message helpers the engine and features share."""
from typing import Any

from langchain_core.messages import SystemMessage


def has_image(message) -> bool:
    return isinstance(message.content, list) and any(
        isinstance(block, dict) and block.get("type") in ("image", "image_url") for block in message.content)


def without_images(message, note: str):
    """A copy of ``message`` with each image replaced by a short text note."""
    content = [{"type": "text", "text": note} if isinstance(block, dict)
               and block.get("type") in ("image", "image_url") else block for block in message.content]
    return message.model_copy(update={"content": content})


def with_system_note(request, note: str):
    """The model request with ``note`` added at the end of its system message, for that call only."""
    system = request.system_message
    content: Any
    if system is None:
        content = note.lstrip()
    elif isinstance(system.content, str):
        content = system.content + note
    else:
        content = [*system.content, {"type": "text", "text": note}]
    return request.override(system_message=SystemMessage(content=content))
