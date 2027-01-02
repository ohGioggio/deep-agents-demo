"""The turn engine: run one user turn to the end, emitting events instead of printing.

A turn streams the agent's updates, turns every new message into a
``MessageEvent`` (and to-do changes into ``TodosEvent``), and answers the pauses it
meets: approvals through ``decide``, and other pauses (``run_plan``,
``start_room``) through ``runners`` by their ``type``, on this thread.

Alongside those it emits the run events (``RunStarted``, text as it streams, tool
calls, subagent runs, token totals) that a richer front end draws; the plain CLI
ignores them.

A turn can be stopped: ``should_stop`` is checked between stream chunks and before every
stream, and ``STOP`` carries the reply's stop event to everything the reply runs (its tools,
its subagents' model calls), where ``StopMiddleware`` starts nothing new once it is set.
"""
import contextvars
import threading
import time
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from deep_agents_demo.core.messages import has_image, without_images
from deep_agents_demo.core.progress import _Progress
from deep_agents_demo.models.approvals import NO_HUMAN
from deep_agents_demo.models.events import (
    FileEvent,
    FinalAnswerEvent,
    MessageEvent,
    RunError,
    RunFinished,
    RunStarted,
    TodosEvent,
)

# The stop event of the reply that is running, for everything it runs: the CLI sets it in the
# reply's own context (ui/cli/reply.py); LangGraph copies it into tool threads and nested runs.
# None everywhere else (plans, rooms and swarms run outside a reply's context).
STOP: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar("reply_stop", default=None)
STOPPED_TOOL = "Not run: the user stopped this reply."


def stop_requested() -> bool:
    """Has the user stopped the reply this code runs for?"""
    event = STOP.get()
    return event is not None and event.is_set()


class StopMiddleware(AgentMiddleware):
    """Once the reply is stopped, the agent (main or subagent) starts no new tool or model call:
    a tool call gets a "not run" result, a model call ends the agent with a short note. A call
    already running finishes. With no stop event in the context it does nothing."""

    def wrap_model_call(self, request, handler):
        return AIMessage(content="(stopped)") if stop_requested() else handler(request)

    async def awrap_model_call(self, request, handler):
        return AIMessage(content="(stopped)") if stop_requested() else await handler(request)

    @staticmethod
    def _not_run(request) -> ToolMessage:
        call = request.tool_call
        return ToolMessage(content=STOPPED_TOOL, tool_call_id=call["id"], name=call.get("name"))

    def wrap_tool_call(self, request, handler):
        return self._not_run(request) if stop_requested() else handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._not_run(request) if stop_requested() else await handler(request)


def _never() -> bool:
    return False


def turn_input(prompt, reload_skills=False):
    """Agent input for one user turn.

    Deep Agents saves the skill list in the thread's checkpoint and loads it only
    once per thread. ``skills_metadata=None`` asks it to reload, so skills added
    or changed since the thread began (or a new sandbox route) are picked up.
    """
    payload: dict[str, Any] = {"messages": [{"role": "user", "content": prompt}]}
    if reload_skills:
        payload["skills_metadata"] = None
    return payload


def printable(message):
    """The message as shown: images become a short note instead of base64 text."""
    if has_image(message):
        return without_images(message, "[image]")
    return message


def message_event(label: str, node: str, message) -> MessageEvent:
    shown = printable(message)
    text = shown.text if isinstance(shown.text, str) else str(shown.content)
    calls = tuple({"name": c.get("name"), "args": c.get("args", {}), "id": c.get("id")}
                  for c in getattr(message, "tool_calls", None) or ())
    return MessageEvent(label, node, message.type, text, calls, shown.pretty_repr())


def file_event(label: str, message) -> FileEvent | None:
    """The FileEvent for a successful send_file, from its tool message's artifact."""
    artifact = getattr(message, "artifact", None)
    if getattr(message, "type", None) != "tool" or getattr(message, "name", None) != "send_file" \
            or not isinstance(artifact, dict) or not artifact.get("saved"):
        return None
    return FileEvent(label, artifact["name"], artifact["version"], artifact["kind"], artifact["bytes"],
                     artifact.get("caption", ""), artifact["path"])


class _Silent:
    def emit(self, event) -> None:
        return None


class _FilesOnly(_Silent):
    """A quiet run's sink: delivered files are part of the answer, so they still show."""

    def __init__(self, sink):
        self.sink = sink


def _speaker(label, namespace) -> str:
    who = label or "main"
    return (f"{who} / subagent" if label else "subagent") if namespace else who


def stream_once(agent, payload, config, sink, shown=None, label=None, progress=None, should_stop=_never) -> list:
    """Stream one run of the agent loop; return the approval requests it paused on.

    ``shown`` collects the ids of emitted messages: after a pause, LangGraph sends
    the paused AI message again, and it should be shown once per turn. ``label``
    names who is speaking (e.g. "room / critic"; default "main"). ``progress`` is
    the turn's ``_Progress`` (runs, open tool calls), kept across pauses. Once
    ``should_stop()`` is true it reads nothing more: it closes the stream and returns.
    """
    paused, shown = {}, shown if shown is not None else set()
    silent = isinstance(sink, _Silent)  # build nothing nobody will see
    files_only = isinstance(sink, _FilesOnly)
    if files_only:
        sink = sink.sink
    progress = progress or _Progress(label or "main")
    send = sink.emit
    # Include child updates so delegation/tool calls are observable; "messages"
    # brings the model's text as it is written (nobody sees it in a silent run).
    modes = ["updates"] if silent else ["updates", "messages"]
    stream = agent.stream(payload, config=config, stream_mode=modes, subgraphs=True)
    for namespace, mode, chunk in stream:
        if should_stop():
            close = getattr(stream, "close", None)
            if close is not None:
                close()  # waits for a tool already running; its result is saved
            return []
        if mode == "messages":
            message, metadata = chunk
            progress.chunk(namespace, message, metadata, _speaker(label, namespace), send)
            continue
        for node, state in chunk.items():
            if node == "__interrupt__":
                # A subagent's pause can surface at several levels; keep each once.
                paused.update({item.id: item for item in state})
                continue
            if not isinstance(state, dict):
                continue
            who = _speaker(label, namespace)
            for message in state.get("messages", []):
                key = message.id or id(message)
                if key in shown:
                    continue
                shown.add(key)
                delivered = file_event(who, message)
                if not silent:
                    sink.emit(message_event(who, node, message))
                    progress.message(namespace, message, who, send)
                if delivered is not None and (not silent or files_only):
                    sink.emit(delivered)
            if "todos" in state and not silent:
                sink.emit(TodosEvent(tuple(state["todos"])))
                progress.todos_changed(state["todos"], send)
    return list(paused.values())


def final_answer(agent, config) -> str:
    """The text of the last AI message since the user's last one (what a one-shot run shows), or ""."""
    for message in reversed(agent.get_state(config).values.get("messages", [])):
        if message.type == "human":  # the new prompt got no answer: never show an earlier turn's
            break
        if message.type == "ai" and not getattr(message, "tool_calls", None) and str(message.content).strip():
            return message.text if isinstance(message.text, str) else str(message.content)
    return ""


def _nobody(request) -> dict:
    """With nobody to ask, every paused call is rejected."""
    return {"decisions": [{"type": "reject", "message": NO_HUMAN}
                          for _ in request.get("action_requests", [])]}


def run_turn(agent, prompt, config, sink, decide=None, runners=None, reload_skills=True, label=None,
             quiet=False, show=None, should_stop=None) -> None:
    """Run one user turn to the end.

    ``decide(request) -> dict`` answers approval pauses (None: reject them all).
    ``runners`` answer other pauses by their ``type`` (e.g. ``run_plan``): they run
    here, on the caller's thread, and their return value resumes the tool.
    ``quiet`` emits only delivered files and the final answer; ``show=False`` emits
    nothing at all. Around the turn it emits ``RunStarted`` and ``RunFinished``
    (or ``RunError``, then re-raises, when the stream fails). Once ``should_stop()`` is true
    the turn ends at once, quietly: before every stream (the first and each resume) and
    between its chunks.
    """
    decide, runners = decide or _nobody, runners or {}
    should_stop = should_stop or _never
    payload = turn_input(prompt, reload_skills)
    shown: set[str] = set()
    progress = _Progress(label or "main")
    run = progress.main

    def answer(value):
        kind = value.get("type") if isinstance(value, dict) else None
        if kind in runners:
            return runners[kind](value)
        if kind == "run_plan":
            return {"error": "plans can't run here (nobody to run them); do the steps yourself"}
        if kind == "start_room":
            return {"error": "rooms can't run here (nobody to run them)"}
        if kind == "run_swarm":
            return {"error": "swarms can't run here (nobody to run them)"}
        ids = progress.approval_requested(value, target.emit)
        response = decide(value)
        progress.approval_answered(value, ids, response, target.emit)
        return response

    if show is None:
        target = _FilesOnly(sink) if quiet else sink
    else:
        target = sink if show else _Silent()
    target.emit(RunStarted(run.id, run.label))  # quiet and silent targets drop it
    while True:
        if should_stop():
            return
        try:
            paused = stream_once(agent, payload, config, target, shown, label=label, progress=progress,
                                 should_stop=should_stop)
        except Exception as error:
            target.emit(RunError(run.id, run.label, str(error)))
            raise
        if should_stop():
            return
        if not paused:
            target.emit(RunFinished(run.id, run.label, run.input_tokens, run.output_tokens,
                                    time.monotonic() - progress.started, time.time()))
            if quiet:
                sink.emit(FinalAnswerEvent(final_answer(agent, config)))
            return
        try:
            payload = Command(resume={item.id: answer(item.value) for item in paused})
        except Exception as error:  # an approval preview or a runner broke: the run failed all the same
            target.emit(RunError(run.id, run.label, str(error)))
            raise
