"""What one turn has seen so far (``_Progress``) and the agent runs in it (``_Run``): the turn
engine (``core.turns``) feeds it what streams, and it emits the run events."""
import time
import uuid
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage

from deep_agents_demo.core.results import _artifact_exit_code, _failed, _media_block, summarize_result
from deep_agents_demo.models.events import (
    ApprovalRequested,
    StateSnapshot,
    SubagentFinished,
    SubagentStarted,
    TextMessageContent,
    TextMessageEnd,
    TextMessageStart,
    ToolCallEnd,
    ToolCallStart,
)


def _text(message) -> str:
    return message.text if isinstance(message.text, str) else str(message.content)


@dataclass
class _Run:
    """One agent run in a turn (the main turn or a subagent); tokens include nested runs."""
    id: str
    label: str
    parent: "_Run | None" = None
    input_tokens: int = 0
    output_tokens: int = 0
    pending_tasks: list = field(default_factory=list)  # [(task call id, subagent_type)] not yet started
    started: float = field(default_factory=time.monotonic)

    def add_usage(self, input_tokens: int, output_tokens: int) -> None:
        run: _Run | None = self
        while run is not None:
            run.input_tokens += input_tokens
            run.output_tokens += output_tokens
            run = run.parent


class _Progress:
    """What a turn has seen so far, kept across its pauses: runs by stream namespace,
    open tool calls, messages being streamed, the last to-do list."""

    def __init__(self, label: str):
        self.main = _Run(uuid.uuid4().hex, label)
        self.started = time.monotonic()
        self.runs = {(): self.main}   # stream namespace -> run
        self.calls: dict[str, tuple] = {}            # tool call id -> (run, name, args, start time)
        self.rejected: set[str] = set()              # ids of tool calls the user rejected
        self.subagents: dict[str, _Run] = {}         # task call id -> its subagent run
        self.delegated_asked: dict[str, int] = {}    # task call id -> how many of its delegated requests were announced
        self.streaming: set[str] = set()             # ids of messages that got a TextMessageStart
        self.finished: set[str] = set()              # ids of messages that got a TextMessageEnd
        self.todos = None

    def run_for(self, namespace: tuple, send, call_id=None) -> _Run:
        """The run a namespace belongs to. A new ``tools:`` namespace is a subagent:
        matched to its task call by ``call_id`` (from the stream's metadata) when known,
        else to the earliest task call not yet matched; with no task call to match it
        belongs to its parent run."""
        run = self.runs.get(namespace)
        if run is not None:
            return run
        parent = self.run_for(namespace[:-1], send)
        run = parent
        if namespace[-1].startswith("tools:"):
            run = self.subagents.get(call_id) or self._start_subagent(namespace, parent, send, call_id)
        self.runs[namespace] = run
        return run

    def _start_subagent(self, namespace, parent: _Run, send, call_id) -> _Run:
        pending = parent.pending_tasks
        if call_id is not None:
            match = next((task for task in pending if task[0] == call_id), None)
        else:
            match = pending[0] if pending else None
        if match is None:
            return parent
        pending.remove(match)
        task_id, name = match
        run = _Run("|".join(namespace), name, parent)
        self.subagents[task_id] = run
        send(SubagentStarted(run.id, parent.id, name, task_id))
        return run

    def chunk(self, namespace, message, metadata, who: str, send) -> None:
        """A piece of a model message as it streams (or a whole one, from a model that doesn't)."""
        if not isinstance(message, AIMessage) or message.id in self.finished:
            return
        run = self.run_for(namespace, send, metadata.get("lc_subagent_tool_call_id"))
        text = _text(message)
        if not text or message.id is None:
            return
        if message.id not in self.streaming:
            self.streaming.add(message.id)
            send(TextMessageStart(run.id, message.id, who))
        send(TextMessageContent(run.id, message.id, text))

    def message(self, namespace, message, who: str, send) -> None:
        """A finished message from the updates stream."""
        if message.type == "ai":
            self._finished_ai(namespace, message, who, send)
        elif message.type == "tool":
            self._tool_result(namespace, message, send)

    def _finished_ai(self, namespace, message, who, send) -> None:
        run = self.run_for(namespace, send)
        usage = getattr(message, "usage_metadata", None) or {}
        tokens_in, tokens_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        run.add_usage(tokens_in, tokens_out)
        text, calls = _text(message), getattr(message, "tool_calls", None) or []
        message_id = message.id or ""
        if text and message_id not in self.streaming:  # it never streamed: show it whole
            send(TextMessageStart(run.id, message_id, who))
            send(TextMessageContent(run.id, message_id, text))
        self.streaming.discard(message_id)
        self.finished.add(message_id)
        send(TextMessageEnd(run.id, message_id, text, tokens_in, tokens_out, bool(calls)))
        for call in calls:
            self.calls[call["id"]] = (run, call["name"], call.get("args", {}), time.monotonic())
            if call["name"] == "task":
                run.pending_tasks.append((call["id"], (call.get("args") or {}).get("subagent_type", "")))
            send(ToolCallStart(run.id, call["id"], call["name"], call.get("args", {})))

    def _tool_result(self, namespace, message, send) -> None:
        call_id = message.tool_call_id
        run, name, _args, started = self.calls.pop(call_id, (None, message.name or "", {}, None))
        run = run or self.run_for(namespace, send)
        text = _text(message)
        exit_code = _artifact_exit_code(message) if name == "execute" else None
        status = "error" if getattr(message, "status", None) == "error" or _failed(name, text, exit_code) else "ok"
        if call_id in self.rejected:
            self.rejected.discard(call_id)
            status = "rejected"
        subagent = self.subagents.pop(call_id, None)
        if subagent is not None:
            send(SubagentFinished(subagent.id, status, subagent.input_tokens, subagent.output_tokens,
                                  time.monotonic() - subagent.started, time.time()))
        else:  # a task whose subagent never showed itself
            run.pending_tasks[:] = [task for task in run.pending_tasks if task[0] != call_id]
        duration = time.monotonic() - started if started is not None else 0.0
        summary = summarize_result(name, text, exit_code=exit_code, media=_media_block(message))
        send(ToolCallEnd(run.id, call_id, name, status, summary, duration, text))

    def _delegated(self, request):
        """(task call id, run, agent name) when the pause came from an agent a task call started
        (the call is in the turn's calls), else None."""
        task_id = request.get("task_call_id") if isinstance(request, dict) else None
        entry = self.calls.get(task_id) if task_id else None
        if entry is None:
            return None
        run, _name, args, _started = entry
        return task_id, run, str((args if isinstance(args, dict) else {}).get("subagent_type", ""))

    def approval_requested(self, request, send) -> list:
        """Announce each call a pause waits on; returns the matched tool call id per action
        ("" when no pending call has that name and args). A delegated agent's request gets its
        own id, "<task call id>:<n>" with n counting that task's delegated requests over the whole
        turn, and is labelled "agent › name" on the run of the task call that started it; the
        task call's own id is never used for it."""
        ids, delegated = [], self._delegated(request)
        for action in request.get("action_requests", []) if isinstance(request, dict) else []:
            name, args = action.get("name"), action.get("args", {})
            if delegated is not None:
                task_id, run, agent = delegated
                count = self.delegated_asked.get(task_id, 0)
                self.delegated_asked[task_id] = count + 1
                call_id, shown = f"{task_id}:{count}", f"{agent} › {name}"
            else:
                call_id, run = next(((cid, entry[0]) for cid, entry in self.calls.items()
                                     if cid not in ids and entry[1] == name and entry[2] == args), ("", self.main))
                shown = name
            ids.append(call_id)
            send(ApprovalRequested(run.id, call_id, shown))
        return ids

    def approval_answered(self, request, ids, response, send) -> None:
        """Remember which of the announced calls the user rejected. A rejected request of a
        delegated agent is sent as a rejected tool call under its own id (not the task call's:
        the task call is neither refused nor ended by it)."""
        decisions = response.get("decisions", []) if isinstance(response, dict) else []
        actions = request.get("action_requests", []) if isinstance(request, dict) else []
        delegated = self._delegated(request)
        for index, (call_id, decision) in enumerate(zip(ids, decisions, strict=False)):
            if not call_id or not isinstance(decision, dict) or decision.get("type") != "reject":
                continue
            if delegated is None:
                self.rejected.add(call_id)
                continue
            _task_id, run, agent = delegated
            name = str(actions[index].get("name", ""))
            text = f"User rejected the tool call for `{name}` with reason: {decision.get('message') or ''}"
            send(ToolCallEnd(run.id, call_id, f"{agent} › {name}", "rejected",
                             summarize_result(name, text), 0.0, text))

    def todos_changed(self, todos, send) -> None:
        todos = tuple(todos)
        if todos != self.todos:
            self.todos = todos
            send(StateSnapshot(todos))
