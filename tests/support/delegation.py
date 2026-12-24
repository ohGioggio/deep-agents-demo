"""Real graphs where a reply delegates to an agent made in the same message."""
from types import SimpleNamespace

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from support.models import ToolFreeModel

from deep_agents_demo.core.delegation import NewAgentDelegation

REMOVED = []
APPROVE = {"decisions": [{"type": "approve"}]}


def reject(message="no"):
    return {"decisions": [{"type": "reject", "message": message}]}


@tool
def remove_file(path: str) -> str:
    """Remove a file."""
    REMOVED.append(path)
    return f"removed {path}"


@tool
def task(description: str, subagent_type: str) -> str:
    """Stub: the delegation middleware answers this call."""
    return "task ran"


def calls(*items):
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": i} for n, a, i in items])


def parent_for(responses):
    return parent_on(ToolFreeModel(responses=responses), InMemorySaver())


def parent_on(model, saver):
    def make(name, extra_middleware=()):
        if name != "helper":
            return None
        return create_agent(model=model, tools=[remove_file], system_prompt="",
                            middleware=[HumanInTheLoopMiddleware(interrupt_on={"remove_file": True}),
                                        *extra_middleware],
                            checkpointer=saver)
    make.names = frozenset({"helper"})
    return create_agent(model=model, tools=[task],
                        middleware=[NewAgentDelegation(set(), lambda: make)], checkpointer=saver)


DELEGATE = calls(("task", {"description": "go", "subagent_type": "helper"}, "t1"))
TWO_PAUSES = [DELEGATE,
              calls(("remove_file", {"path": "/d1"}, "r1")),
              calls(("remove_file", {"path": "/d2"}, "r2")),
              AIMessage(content="sub done"), AIMessage(content="all done")]
ONE_PAUSE = [DELEGATE,
             calls(("remove_file", {"path": "/d1"}, "r1"), ("remove_file", {"path": "/d2"}, "r2")),
             AIMessage(content="sub done"), AIMessage(content="all done")]


class StubAgent:
    """Answers "done" on its first run; the state reads are the sync and async pairs."""

    def __init__(self):
        self.messages = []

    def get_state(self, config):
        return SimpleNamespace(values={"messages": list(self.messages)}, tasks=[])

    async def aget_state(self, config):
        return self.get_state(config)

    def invoke(self, payload, config):
        self.messages.append(AIMessage(content="done"))

    async def ainvoke(self, payload, config):
        self.invoke(payload, config)


class Factory:
    """A worker factory whose ``names`` can change after the tool call has started."""

    def __init__(self, names=()):
        self.names = frozenset(names)

    def __call__(self, name, extra_middleware=()):
        return StubAgent()


def same_reply(*siblings, name="sweeper"):
    """A request whose reply holds the task call for ``name`` plus the given sibling calls."""
    task_call = {"name": "task", "args": {"description": "sweep", "subagent_type": name}, "id": "t1"}
    tool_calls = [task_call, *({"name": n, "args": a, "id": f"s{i}"} for i, (n, a) in enumerate(siblings))]
    state = {"messages": [AIMessage(content="", tool_calls=tool_calls)]}
    return SimpleNamespace(tool_call=task_call, state=state)
