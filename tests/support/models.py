"""Fake chat models, the messages they are scripted with, and a counting rate limiter."""
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from deep_agents_demo.core.tools import tool_name


def call(name, args, call_id=None):
    """A reply that calls one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "id": call_id or f"call-{name}", "args": args}])


class ToolFreeModel(FakeMessagesListChatModel):
    """Answers from its list and accepts the tools an agent binds."""

    def bind_tools(self, tools, **kwargs):
        return self


def message_recording_model(seen):
    """A model class that appends the messages of every call to ``seen``."""
    class MessageRecordingModel(ToolFreeModel):
        def _generate(self, messages, *args, **kwargs):
            seen.append(list(messages))
            return super()._generate(messages, *args, **kwargs)
    return MessageRecordingModel


def prompt_recording_model(seen):
    """A model class that appends to ``seen`` the tool names bound and each call's system prompt."""
    class PromptRecordingModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            seen.append([tool_name(t) for t in tools])
            return self

        def _generate(self, messages, *args, **kwargs):
            seen.append(str(messages[0].content) if messages and messages[0].type == "system" else "")
            return super()._generate(messages, *args, **kwargs)
    return PromptRecordingModel


def reply(text):
    return AIMessage(content=text)


class Limiter:
    def __init__(self):
        self.acquired = 0

    def acquire(self, blocking=True):
        self.acquired += 1
