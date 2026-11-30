"""The /pipeline command: parse the raw string, then manage the user's pipelines."""
from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from deep_agents_demo.features.pipelines.definition import canonical_json
from deep_agents_demo.features.pipelines.view import describe
from deep_agents_demo.persistence.versioned_store import RevisionConflict

USAGE = ("/pipeline list | show NAME [--revision N] [--json] | create NAME --from FILE.json | "
         "edit NAME --from FILE.json | delete NAME | run NAME [key=value ...] | runs [NAME] | "
         "trace RUN [NODE] | resume RUN | stop RUN\n"
         "In key=value a value is read as JSON when it is valid JSON (n=3, l=[\"a\"]), else as text; "
         "to keep \"3\" as text write s='\"3\"'.")
NEXT_RELEASE = "Writing a pipeline from a description comes in the next release; use --from FILE.json for now."
COMING = "coming in the next step"
MAX_FILE = 1_000_000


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
    try:
        words = shlex.split(arg)
    except ValueError as error:
        return f"{error}. {usage}"
    description = ""
    if "--" in words:
        at = words.index("--")
        description, words = " ".join(words[at + 1:]), words[:at]
        if not description:
            return usage
    if not words:
        return usage
    sub, rest = words[0], words[1:]
    if sub == "list" and not rest and not description:
        return PipelineCommand("list")
    if sub in {"show", "create", "edit", "delete"}:
        opts = {"revision": None, "json": False, "from_path": ""}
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
    def __init__(self, runtime, session, interaction=None):
        self.runtime, self.session = runtime, session
        if interaction is None:
            from deep_agents_demo.ui.cli.prompts import CliInteraction
            interaction = CliInteraction()
        self.interaction = interaction

    @property
    def say(self):
        return self.session.say

    def handle(self, cmd: PipelineCommand) -> None:
        method = getattr(self, f"_{cmd.sub}", None)
        if method is None:  # run, runs, trace, resume, stop: Task 12
            self.say(COMING)
            return
        try:
            method(cmd)
        except KeyError as error:
            self.say(error.args[0] if error.args else str(error))
        except ValueError as error:
            self.say(str(error))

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
        file = Path(path).expanduser()
        if file.is_dir():
            raise ValueError(f"{path} is a folder, not a file")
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
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{path} is not UTF-8 text") from None

    def _create(self, cmd) -> None:
        self._write(cmd, edit=False)

    def _edit(self, cmd) -> None:
        self._write(cmd, edit=True)

    def _write(self, cmd, *, edit: bool) -> None:
        if not cmd.from_path:
            self.say(NEXT_RELEASE)
            return
        service = self.runtime.pipelines
        candidate = service.prepare(cmd.name, self._read(cmd.from_path), edit=edit)
        request = candidate.request
        if request.errors:
            self.say("This pipeline is not valid:\n" + "\n".join(f"  {line}" for line in request.errors))
            return
        decision = self.interaction.decide(request)
        if not decision.approved:
            self.say(f"Not saved{': ' + decision.message if decision.message else '.'}")
            return
        try:
            revision = service.save(candidate)
        except RevisionConflict:
            try:
                now = service.get(cmd.name)[0]
            except KeyError:
                now = "?"
            self.say(f"{cmd.name} changed since this preview (now revision {now}); run the edit again.")
            return
        self.say(f"Saved {cmd.name} revision {revision}.")

    def _delete(self, cmd) -> None:
        if self.runtime.pipelines.get(cmd.name)[2]:  # KeyError if unknown
            self.say(f"{cmd.name} is already deleted.")
            return
        from deep_agents_demo.ui.cli.repl import confirm
        if not confirm(f"Delete pipeline {cmd.name}? Its history is kept.", ask=self.session.ask):
            self.say("Not deleted.")
            return
        self.runtime.pipelines.delete(cmd.name)
        self.say(f"Deleted {cmd.name}.")
