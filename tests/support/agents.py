"""A model that records what it was bound to and sent, the agents tests delegate to, and an app runtime."""
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from support.folders import TempRootCase
from support.models import call

from deep_agents_demo.config import ChatSettings, MemorySettings, Paths, Settings
from deep_agents_demo.core.tools import BUILTIN, tool_name
from deep_agents_demo.features.agents.files import parse_agent_md
from deep_agents_demo.startup import runtime as app
from deep_agents_demo.startup.workspace import prepare_workspace

KNOWN = frozenset({"ls", "read_file", "write_file", "edit_file", "glob", "grep", "execute",
                   "write_todos", "task", "search_assets"})
SEEN = []  # every model call: ("tools", [names]) then ("messages", [...])


class ToolRecordingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        SEEN.append(("tools", [tool_name(t) for t in tools]))
        return self

    def _generate(self, messages, *args, **kwargs):
        SEEN.append(("messages", list(messages)))
        return super()._generate(messages, *args, **kwargs)


def delegate(agent, call_id="t1"):
    return call("task", {"description": "do the job", "subagent_type": agent}, call_id)


def agent_from(text):
    agent, notes = parse_agent_md(text, "test", frozenset(BUILTIN) | {"search_assets", "triangle_budget"})
    assert agent is not None, notes
    return agent


ALL_AGENT = "---\nname: helper\ndescription: Helps.\n---\nHelp."


class AgentRuntimeBase(TempRootCase):
    """What RuntimeTests and the tests that borrow from it share."""

    def settings(self):
        return Settings(chat=ChatSettings(api_key="unused", model="unused", base_url=None),
                        memory=MemorySettings(enabled=False), rag_enabled=False,
                        paths=Paths(data=self.root / "data", workspace=self.root / "ws",
                                    checkpoints=self.root / "data" / "checkpoints.sqlite"))

    def runtime(self, model):
        from contextlib import ExitStack
        stack = ExitStack()
        self.addCleanup(stack.close)
        settings = self.settings()
        prepare_workspace(settings)
        with patch.object(app, "chat_model", return_value=model):
            return app.build_runtime(stack.enter_context(app.Resources.open(settings)), "alice"), settings
