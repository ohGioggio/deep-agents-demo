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
import ast
import contextvars
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from deep_agents_demo.core.messages import has_image, without_images
from deep_agents_demo.models.approvals import NO_HUMAN
from deep_agents_demo.models.events import (
    ApprovalRequested,
    FileEvent,
    FinalAnswerEvent,
    MessageEvent,
    RunError,
    RunFinished,
    RunStarted,
    StateSnapshot,
    SubagentFinished,
    SubagentStarted,
    TextMessageContent,
    TextMessageEnd,
    TextMessageStart,
    TodosEvent,
    ToolCallEnd,
    ToolCallStart,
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
    payload = {"messages": [{"role": "user", "content": prompt}]}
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


def _text(message) -> str:
    return message.text if isinstance(message.text, str) else str(message.content)


def format_size(count: int) -> str:
    if count < 1024:
        return f"{count} B"
    if count < 1024 * 1024:
        return f"{count / 1024:.1f} KB"
    return f"{count / 1024 / 1024:.1f} MB"


_size = format_size  # the old name


def _parsed(text: str, parse):
    try:
        return parse(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None


# How send_file says it delivered nothing (features/files/feature.py).
_SEND_FILE_FAILURES = ("Not sent", "Can't read")


def _json_error(content: str) -> str:
    """The ``error`` of a JSON object result (start_room, run_plan, ...), or ""."""
    if not content.lstrip().startswith("{"):
        return ""
    parsed = _parsed(content, json.loads)
    error = parsed.get("error") if isinstance(parsed, dict) else None
    return str(error) if error else ""


# How LangChain words a rejected call; the reason after it is what matters.
_REJECTED = re.compile(r"^User rejected the tool call for `[^`]*` with reason:\s*")


# How deepagents ends a command's output with its exit code (every marker, in order).
_COMMAND_END = re.compile(r"\[Command (succeeded|failed) with exit code (-?\d+)\]")
_TRAILING_END = re.compile(r"\s*\[Command (?:succeeded|failed) with exit code -?\d+\]\s*\Z")


def _artifact_exit_code(message) -> int | None:
    """The exit code an execute result's artifact carries, or None."""
    artifact = getattr(message, "artifact", None)
    code = artifact.get("exit_code") if isinstance(artifact, dict) else None
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _exit_code(content: str, exit_code: int | None) -> int | None:
    """The exit code of a command: the artifact's when known, else the last marker in its text
    (0 when that marker says it succeeded), else None."""
    if exit_code is not None:
        return exit_code
    markers = _COMMAND_END.findall(content)
    if not markers:
        return None
    outcome, code = markers[-1]
    return 0 if outcome == "succeeded" else int(code)


def _failed(name: str, content: str, exit_code: int | None = None) -> bool:
    code = _exit_code(content, exit_code) if name == "execute" else None
    if code is not None:  # a known exit code decides on its own
        return code != 0
    return (content.startswith("Error") or bool(_json_error(content))
            or (name == "send_file" and content.startswith(_SEND_FILE_FAILURES)))


def _media_block(message):
    """The media block (image or file) of a message whose content is a list (a read of
    a binary file), or None."""
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return None
    return next((b for b in content if isinstance(b, dict)
                 and b.get("type") in ("image", "image_url", "file")), None)


def _media_summary(block) -> str:
    """"image · 130.3 KB", "file (pdf) · 130.3 KB" (the size only when the block carries data)."""
    data = _image_data(block)
    size = f" · {_size(len(data) * 3 // 4)}" if data else ""
    if block.get("type") != "file":
        return f"image{size}"
    mime = block.get("mime_type") or ""
    if "/" not in mime:
        return "file"
    return f"file ({mime.split('/', 1)[1]}){size}"


def _image_data(block) -> str:
    """The base64 text of an image block (a data URL's payload too), or ""."""
    url = block.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    if isinstance(url, str) and url.startswith("data:") and "," in url:
        return url.split(",", 1)[1]
    data = block.get("base64") or block.get("data")
    return data if isinstance(data, str) else ""


def summarize_result(name: str, content: str, *, exit_code: int | None = None, media=None) -> str:
    """A tool result in a few words: "12 lines", "3 entries", "v2 · 4.2 KB", "image · 130.3 KB",
    "exit 1 · its first output line", or its first line. ``exit_code`` is an execute result's
    artifact exit code; ``media`` is the image or file block of a read."""
    content = _REJECTED.sub("", content.strip())
    lines = content.splitlines()
    first = (lines[0] if lines else "")[:60]
    code = _exit_code(content, exit_code) if name == "execute" else None
    if code:
        body = _TRAILING_END.sub("", content)
        output = next((line.strip() for line in body.splitlines() if line.strip()), "")
        return f"exit {code} · {output[:50]}" if output else f"exit {code}"
    if code is None:  # no exit code known: the generic error shapes
        error = _json_error(content)
        if error:
            return error.splitlines()[0][:60] if error.strip() else first
    if _failed(name, content, exit_code):
        return first
    if name == "read_file":
        if media is not None:
            return _media_summary(media)
        return f"{len(content.splitlines())} lines"
    if name in ("ls", "glob"):
        parsed = _parsed(content, ast.literal_eval)
        if isinstance(parsed, list):
            return f"{len(parsed)} entries"
    elif name in ("search_assets", "search_docs"):
        parsed = _parsed(content, json.loads)
        if isinstance(parsed, list):
            return f"{len(parsed)} results"
    elif name == "send_file":
        parsed = _parsed(content, json.loads)
        if isinstance(parsed, dict) and isinstance(parsed.get("version"), int) and isinstance(parsed.get("bytes"), int):
            return f"v{parsed['version']} · {_size(parsed['bytes'])}"
    return first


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
        run = self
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
        self.calls = {}               # tool call id -> (run, name, args, start time)
        self.rejected = set()         # ids of tool calls the user rejected
        self.subagents = {}           # task call id -> its subagent run
        self.delegated_asked = {}     # task call id -> how many of its delegated requests were announced
        self.streaming = set()        # ids of messages that got a TextMessageStart
        self.finished = set()         # ids of messages that got a TextMessageEnd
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
        for index, (call_id, decision) in enumerate(zip(ids, decisions)):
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
    payload, shown = turn_input(prompt, reload_skills), set()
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
