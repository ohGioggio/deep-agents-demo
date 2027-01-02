"""The /pipeline command: parse the raw string, then manage the user's pipelines."""
from __future__ import annotations

import json
import logging
import os
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deep_agents_demo.features.pipelines.definition import (
    canonical_json,
    parse_definition,
)
from deep_agents_demo.features.pipelines.design_loop import (
    DESIGNER,
    REFUSED_REPLACED,
    DesignRefused,
    design,
)
from deep_agents_demo.features.pipelines.service import format_diagnostic, format_ok
from deep_agents_demo.features.pipelines.values import InputError, bind_inputs
from deep_agents_demo.features.pipelines.view import describe
from deep_agents_demo.models.events import NoticeEvent
from deep_agents_demo.persistence.versioned_store import RevisionConflict
from deep_agents_demo.ui.cli.visible import shown_name, visible

USAGE = ("/pipeline list | show NAME [--revision N] [--json] | create NAME --from FILE.json | "
         "create NAME -- DESCRIPTION | edit NAME --from FILE.json | edit NAME -- WHAT TO CHANGE | check --from FILE.json | delete NAME | run NAME [key=value ...] | runs [NAME] | "
         "trace RUN [NODE] | resume RUN | stop RUN\n"
         "In key=value a value is read as JSON when it is valid JSON (n=3, l='[\"a\"]'), else as text; "
         "to keep \"3\" as text write s='\"3\"'.")
NO_CANDIDATE = "The designer did not produce a valid pipeline:"
NO_SUBMISSION = "The designer did not submit a pipeline; nothing saved."
DESIGN_STOPPED = "Design stopped; nothing saved."
MAX_FILE = 1_000_000
MAX_DETAIL = 4000


@dataclass(frozen=True)
class PipelineCommand:
    sub: str
    name: str = ""
    revision: int | None = None
    json: bool = False
    description: str = ""
    from_path: str = ""
    values: dict = field(default_factory=dict)
    run_id: str = ""
    node: str = ""


_SPACES = " \t\r\n"


def split_words(text: str) -> list[str]:
    """``text`` as words, the way a Windows user types them: a backslash is just a character, so
    paths are kept. Double quotes group words with spaces (inside them ``\\"`` and ``\\\\`` mean ``"``
    and ``\\``, except a ``\\\\`` that opens the part, as in a UNC path).
    Single quotes group only where they open a word or a value, so ``don't`` is kept."""
    words: list[str] = []
    word, i, closed = None, 0, -1  # ``closed``: where the last quoted part ended
    while i < len(text):
        char = text[i]
        if char in _SPACES:
            if word is not None:
                words.append(word)
                word = None
            i += 1
            continue
        opens_value = word is not None and word.endswith("=") and word.count("=") == 1
        if char == '"':
            word, i = word or "", i + 1
            if text.startswith("\\\\", i):  # a quoted \\\\server\\share: both stay
                word, i = word + "\\\\", i + 2
            while i < len(text) and text[i] != '"':
                if text[i] == "\\" and text[i + 1:i + 2] in ('"', "\\"):
                    i += 1
                word, i = word + text[i], i + 1
            if i >= len(text):
                raise ValueError("No closing quotation")
            closed = i = i + 1
        elif char == "'" and (word is None or opens_value or i == closed):
            end = text.find("'", i + 1)
            if end < 0:
                raise ValueError("No closing quotation")
            if text[end + 1:end + 2] not in ("", "\"", "'", *_SPACES):  # 'don't': don't guess
                raise ValueError("Put a value that has a ' in it in double quotes")
            word = (word or "") + text[i + 1:end]
            closed = i = end + 1
        else:
            word, i = (word or "") + char, i + 1
    if word is not None:
        words.append(word)
    return words


def parse_values(words: list[str]) -> dict:
    values = {}
    for word in words:
        key, sep, value = word.partition("=")
        if not sep or not key:
            raise ValueError(f"Expected key=value, got {word!r}")
        try:
            values[key] = json.loads(value)
        except ValueError:
            values[key] = value
    return values


def parse_pipeline_command(arg: str) -> PipelineCommand | str:
    usage = f"Usage: {USAGE}"
    first = arg.split(None, 1)[0] if arg.strip() else ""
    # create and edit: the description is kept exactly as typed, not shell-parsed
    head, sep, tail = arg.partition(" -- ") if first in {"create", "edit"} else (arg, "", "")
    description = tail.strip() if sep else ""
    if sep and not description:
        return usage
    try:
        words = split_words(head)
    except ValueError as error:
        return f"{error}. {usage}"
    if description and "--from" in words:
        return f"Use either --from FILE.json or -- DESCRIPTION, not both. {usage}"
    if not words:
        return usage
    sub, rest = words[0], words[1:]
    if sub == "list" and not rest and not description:
        return PipelineCommand("list")
    if sub == "check":
        if len(rest) == 2 and rest[0] == "--from" and not description:
            return PipelineCommand("check", from_path=rest[1])
        return usage
    if sub in {"show", "create", "edit", "delete"}:
        opts: dict[str, Any] = {"revision": None, "json": False, "from_path": ""}
        positional, i = [], 0
        while i < len(rest):
            word = rest[i]
            if word == "--json" and sub == "show":
                opts["json"] = True
            elif word == "--revision" and sub == "show" and i + 1 < len(rest):
                try:
                    opts["revision"] = int(rest[i + 1])
                except ValueError:
                    return usage
                i += 1
            elif word == "--from" and sub in {"create", "edit"} and i + 1 < len(rest):
                opts["from_path"] = rest[i + 1]
                i += 1
            elif word.startswith("--"):
                return usage
            else:
                positional.append(word)
            i += 1
        if len(positional) != 1:
            return usage
        if sub in {"create", "edit"} and not opts["from_path"] and not description:
            return usage
        if sub in {"show", "delete"} and description:
            return usage
        return PipelineCommand(sub, positional[0], description=description, **opts)
    if description:
        return usage
    if sub == "run" and rest:
        try:
            return PipelineCommand("run", rest[0], values=parse_values(rest[1:]))
        except ValueError as error:
            return f"{error}. {usage}"
    if sub == "runs" and len(rest) <= 1:
        return PipelineCommand("runs", rest[0] if rest else "")
    if sub == "trace" and len(rest) in {1, 2}:
        return PipelineCommand("trace", run_id=rest[0], node=rest[1] if len(rest) == 2 else "")
    if sub in {"resume", "stop"} and len(rest) == 1:
        return PipelineCommand(sub, run_id=rest[0])
    return usage


class PipelineCommands:
    def __init__(self, runtime, session, interaction=None, execute=None, record_design=None, sink=None):
        """``execute(chat, text, name, request) -> RunResult`` runs a pipeline (the REPL records it as a turn).
        ``record_design(chat, text, name, work)`` calls ``work()`` for a design (the REPL records a turn)."""
        self.runtime, self.session, self.sink = runtime, session, sink
        self.execute = execute or self._execute
        self.record_design = record_design or (lambda chat, text, name, work: work())
        if interaction is None:
            from deep_agents_demo.ui.cli.prompts import CliInteraction
            interaction = CliInteraction()
        self.interaction = interaction

    @property
    def say(self):
        return self.session.say

    def fail(self, message) -> None:
        """A refusal or a failure (a session without ``fail`` only says it)."""
        getattr(self.session, "fail", self.say)(message)

    def handle(self, cmd: PipelineCommand) -> None:
        try:
            getattr(self, f"_{cmd.sub}")(cmd)
        except KeyError as error:
            self.fail(error.args[0] if error.args else str(error))
        except ValueError as error:
            self.fail(str(error))

    def _list(self, cmd) -> None:
        rows = self.runtime.pipelines.list()
        if not rows:
            self.say("No pipelines yet. Create one with /pipeline create NAME --from FILE.json.")
            return
        self.say("\n".join(f"{name}  revision {revision}  {description}" for name, revision, description in rows))

    def _show(self, cmd) -> None:
        revision, raw, retired = self.runtime.pipelines.get(cmd.name, cmd.revision)
        head = f"{cmd.name} revision {revision}" + (" (deleted)" if retired else "")
        self.say(f"{head}\n{canonical_json(raw) if cmd.json else describe(raw)}")

    @staticmethod
    def _read(path: str) -> str:
        file, path = Path(path).expanduser(), shown_name(path)  # ``path``: only for the messages from here
        try:
            mode = os.stat(file).st_mode
        except FileNotFoundError:
            raise ValueError(f"No file {path}") from None
        except OSError as error:
            raise ValueError(f"Can't read {path}: {error.strerror or error}") from None
        if stat.S_ISDIR(mode):
            raise ValueError(f"{path} is a folder, not a file")
        if not stat.S_ISREG(mode):  # a FIFO or device would block on open
            raise ValueError(f"{path} is not a regular file")
        try:
            with file.open("rb") as handle:
                data = handle.read(MAX_FILE + 1)
        except FileNotFoundError:
            raise ValueError(f"No file {path}") from None
        except OSError as error:
            raise ValueError(f"Can't read {path}: {error.strerror or error}") from None
        if len(data) > MAX_FILE:
            raise ValueError(f"{path} is larger than 1 MB")
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(f"{path} is not UTF-8 text") from None

    def _create(self, cmd) -> None:
        self._write(cmd, edit=False)

    def _edit(self, cmd) -> None:
        self._write(cmd, edit=True)

    def _write(self, cmd, *, edit: bool) -> None:
        service = self.runtime.pipelines
        if cmd.from_path:
            candidate = service.prepare(cmd.name, self._read(cmd.from_path), edit=edit)
        else:
            candidate = self._design(cmd, edit=edit)
            if candidate is None:
                return
        request = candidate.request
        if request.errors:
            self.fail("This pipeline is not valid:\n" + "\n".join(f"  {line}" for line in request.errors))
            return
        decision = self.interaction.decide(request)
        if not decision.approved:
            self.fail(f"Not saved{': ' + decision.message if decision.message else '.'}")
            return
        try:
            revision = service.save(candidate)
        except RevisionConflict:
            try:
                now = service.get(cmd.name)[0]
            except KeyError:
                now = "?"
            self.fail(f"{cmd.name} changed since this preview (now revision {now}); run the edit again.")
            return
        self.say(f"Saved {cmd.name} revision {revision}.")
        for warning in candidate.warnings:
            self.say(f"Warning: {warning}")

    def _design(self, cmd, *, edit: bool):
        """Run the designer for ``cmd``; the candidate, or None after saying why there is none."""
        service, runtime = self.runtime.pipelines, self.runtime
        if edit:
            service.prepare(cmd.name, {}, edit=True)  # the readable refusal: unknown, deleted, bad name
            revision, raw, retired = service.get(cmd.name)
            if retired:
                raise KeyError(f"{cmd.name} was deleted; its history is kept but it can't be edited")
            base = (revision, raw)
        else:  # a taken name is refused before any model call
            base = None
            service.prepare(cmd.name, {}, edit=False)
        verb = "edit" if edit else "create"
        text = f"/pipeline {verb} {cmd.name} -- {cmd.description}"

        from deep_agents_demo.startup.runtime import newest_worker_factory
        worker = newest_worker_factory(runtime)  # a waiting agent change is rebuilt in first
        agents = runtime.agents
        existing = agents.get(DESIGNER)
        if existing is not None and existing.source != "built-in":  # refused before a turn is recorded
            self.fail(REFUSED_REPLACED)
            return None
        if worker is None:
            self.fail("The pipeline designer is not available here.")
            return None

        def work():
            self.say(f"Designing {cmd.name}...")
            return design(service, worker, chat_thread=self._thread(), name=cmd.name,
                          request=cmd.description, base=base, agents=agents, sink=self.sink,
                          on_round=self._round)
        try:
            result = self.record_design(self.session.current, text, f"design {cmd.name}", work)
        except KeyboardInterrupt:
            self.fail(DESIGN_STOPPED)
            return None
        except DesignRefused as error:
            self.fail(str(error))
            return None
        except (KeyError, ValueError) as error:  # a name check after the design, as the rest of /pipeline
            self.fail(error.args[0] if isinstance(error, KeyError) and error.args else str(error))
            return None
        except Exception as error:  # a provider or model error: the chat goes on
            logging.getLogger(__name__).debug("pipeline design failed", exc_info=True)  # no traceback in the chat
            reason = next((line.strip() for line in str(error).splitlines() if line.strip()), "")
            self.fail(f"The designer stopped: {(reason or type(error).__name__)[:200]}; nothing saved.")
            return None
        if result.candidate is None and result.rounds == 0:
            self.fail(NO_SUBMISSION)
            return None
        if result.candidate is None:
            lines = [f"  {format_diagnostic(d)}" for d in result.diagnostics[-5:]]
            self.fail("\n".join([NO_CANDIDATE, *lines]))
            return None
        if result.note:
            self.say(result.note)
        return result.candidate

    def _round(self, n: int, accepted: bool, problems) -> None:
        if accepted:
            line = f"  round {n}: accepted"
        elif problems is None:
            line = f"  round {n}: submission limit reached"
        else:
            k = len(problems)
            line = f"  round {n}: fixing {k} problem{'s' if k != 1 else ''}"
        if self.sink is None:
            self.say(line)
        else:  # from the tool thread: the sink serialises, a bare print would interleave
            self.sink.emit(NoticeEvent(line))

    def _thread(self) -> str:
        from deep_agents_demo.persistence.chats import thread_id
        return thread_id(self.runtime.chats.user, self.session.current)

    def _check(self, cmd) -> None:
        result = self.runtime.pipelines.check(self._read(cmd.from_path))
        if result.diagnostics:
            self.fail("\n".join(format_diagnostic(d) for d in result.diagnostics))
            return
        self.say(format_ok(result))

    def _delete(self, cmd) -> None:
        if self.runtime.pipelines.get(cmd.name)[2]:  # KeyError if unknown
            self.fail(f"{cmd.name} is already deleted.")
            return
        from deep_agents_demo.ui.cli.prompts import confirm
        if not confirm(f"Delete pipeline {cmd.name}? Its history is kept.", ask=self.session.ask):
            self.fail("Not deleted.")
            return
        try:
            self.runtime.pipelines.delete(cmd.name)
        except RevisionConflict:
            self.fail(f"{cmd.name} changed meanwhile; run the delete again.")
            return
        self.say(f"Deleted {cmd.name}.")

    # running and inspecting ---------------------------------------------------------------------
    def _execute(self, chat, text, name, request):
        class Quiet:
            def emit(self, event):
                pass
        return self.runtime.pipeline_runner(Quiet()).run(request)

    @property
    def _who(self) -> tuple[str, str]:
        return self.runtime.chats.user, self.session.current

    def _own(self, run_id):
        """This chat's run, or None after saying so: node and stop lookups are not scoped by chat."""
        row = self.runtime.pipeline_runs.get(*self._who, run_id)
        if row is None:
            self.fail(f"No run {run_id} in this chat.")
        return row

    def _run(self, cmd) -> None:
        try:
            revision, raw, retired = self.runtime.pipelines.get(cmd.name)
        except KeyError:
            self.fail(f"No pipeline named {cmd.name} (see /pipeline list)")
            return
        if retired:
            self.fail(f"{cmd.name} was deleted; its history is kept but it can't be run.")
            return
        try:  # so a missing input leaves no run behind
            bind_inputs(parse_definition(raw), cmd.values)
        except InputError as error:
            self.fail(str(error))
            return
        except Exception:  # an invalid definition: the runner says why
            pass
        words = [cmd.name] + [f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in cmd.values.items()]
        request = {"action": "start", "pipeline": cmd.name, "revision": revision, "definition": raw,
                   "inputs": cmd.values}
        self._finish(f"/pipeline run {' '.join(words)}", cmd.name, request)

    def _resume(self, cmd) -> None:
        row = self._own(cmd.run_id)
        if row is not None:
            self._finish(f"/pipeline resume {cmd.run_id}", row.pipeline,
                         {"action": "resume", "run_id": cmd.run_id})

    def _finish(self, text, name, request) -> None:
        try:
            result = self.execute(self.session.current, text, name, request)
        except KeyboardInterrupt:  # the runner ends its run and answers; this is only a Ctrl+C outside it
            self.fail("Stopped. /pipeline runs lists the runs; /pipeline resume RUN continues one.")
            return
        out = self.fail if result.status in ("failed", "refused", "stopped") else self.say
        for line in self._summary(result):
            out(line)

    @staticmethod
    def _summary(result) -> list[str]:
        run_id, error = result.run_id, result.error or {}
        if result.status == "refused":
            code, message = error.get("code"), error.get("message", "")
            known: dict[Any, str] = {"unknown": f"No run {run_id} in this chat.",
                                     "cancelled": f"{run_id} was cancelled; it can't be resumed.",
                                     "finished": f"{run_id} has already finished."}
            return [known.get(code, message or f"{run_id}: refused")]
        lines = [f"Run {run_id}: {result.status}"]
        if result.status == "stopped" and not error:
            lines.append(f"  /pipeline resume {run_id} continues it.")
        if error:
            where = f" at {error['node']}" if error.get("node") else ""
            lines.append(visible(f"  error{where}: {error.get('message', error.get('code', ''))}", strict=True))
        for key, value in result.outputs.items():
            lines.append(f"  {key}: {_show_value(value)}")
        return lines

    def _runs(self, cmd) -> None:
        rows = self.runtime.pipeline_runs.list(*self._who, cmd.name or None)
        if not rows:
            self.say(f"No runs of {cmd.name} in this chat." if cmd.name else "No runs yet in this chat.")
            return
        body = [("RUN", "PIPELINE", "REV", "STATUS", "STARTED", "TIME")]
        for row in rows:
            body.append((row.id, row.pipeline, str(row.revision), row.status,
                         time.strftime("%Y-%m-%d %H:%M", time.localtime(row.started)),
                         _duration(row.started, row.finished)))
        self.say(_table(body))

    def _trace(self, cmd) -> None:
        run = self._own(cmd.run_id)
        if run is None:
            return
        nodes = self.runtime.pipeline_runs.nodes(run.id)
        if cmd.node:
            node = next((n for n in nodes if n.node == cmd.node), None)
            if node is None:
                self.fail(f"No node {cmd.node} in run {run.id}.")
                return
            parts = [f"{node.node}: {node.status}", f"input:\n{_indent(node.input)}",
                     f"output:\n{_indent(node.output)}"]
            if node.error:
                parts.append(f"error: {node.error}")
            self.say("\n".join(parts))
            return
        try:
            ops = {n["id"]: n.get("op", "") for n in json.loads(run.definition).get("nodes", [])}
        except (ValueError, AttributeError, TypeError, KeyError):
            ops = {}
        body = [("NODE", "OP", "STATUS", "TIME")]
        routes = []
        for node in nodes:
            body.append((node.node, ops.get(node.node, ""), node.status, _duration(node.started, node.finished)))
            if (node.status == "ok" and ops.get(node.node) == "switch" and isinstance(node.output, dict)
                    and node.output.get("go_to")):
                routes.append((node.node, node.output["go_to"]))
        lines = [f"{run.id}: {run.pipeline} revision {run.revision}, {run.status}", _table(body)]
        for node_id, go_to in routes:
            lines.append(f"route: {go_to}" if len(routes) == 1 else f"route ({node_id}): {go_to}")
        self.say("\n".join(lines))

    def _stop(self, cmd) -> None:
        if self._own(cmd.run_id) is None:
            return
        outcome = self.runtime.pipeline_runs.request_stop(*self._who, cmd.run_id)
        out = self.say if outcome in ("stopping", "cancelled") else self.fail
        out({"stopping": f"Stopping {cmd.run_id} after its running nodes.",
                  "cancelled": f"{cmd.run_id} cancelled; it can't be resumed.",
                  "finished": f"{cmd.run_id} has already finished."}.get(
                      outcome, f"No run {cmd.run_id} in this chat."))


def _show_value(value) -> str:
    if isinstance(value, dict) and "name" in value and "version" in value:  # a delivered file
        return f"{shown_name(value['name'])} v{value['version']} (see /files)"
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= 500 else text[:500] + f"... ({len(text)} characters)"


def _duration(started, finished) -> str:
    return "-" if finished is None else f"{max(0.0, finished - started):.1f}s"


def _table(rows: list[tuple]) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in rows)


def _indent(value) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    if len(text) > MAX_DETAIL:
        text = text[:MAX_DETAIL] + f"\n... (cut: {len(text)} characters in all)"
    return "\n".join("  " + line for line in text.splitlines())
