"""The user's pipelines: list, read, prepare a change for approval, save it, delete."""
from __future__ import annotations

import difflib
import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field

from deep_agents_demo.models.approvals import ApprovalRequest
from deep_agents_demo.persistence.versioned_store import NEW, VersionedStore

from .definition import (
    NAME_RE,
    DefinitionError,
    Diagnostic,
    canonical_json,
    parse_definition,
)
from .ops import CATALOG
from .validate import validate
from .view import describe

SCOPE = "user"
FILE = "pipeline.json"
NAME_RULE = "[a-z0-9][a-z0-9-]{0,47}"


@dataclass
class CheckResult:
    diagnostics: list
    nodes: int = 0
    routes: int = 0   # over all switch nodes, "otherwise" included
    model: int = 0    # nodes whose op calls the model
    effects: int = 0  # nodes whose op changes files or sends something


@dataclass
class Candidate:
    name: str
    base_revision: int | None   # None: a new pipeline
    raw: dict
    diagnostics: list = field(default_factory=list)
    request: ApprovalRequest | None = None
    warnings: list = field(default_factory=list)  # saved anyway, but the user should read them


@dataclass
class DesignHolder:
    """What the designer agent hands back for one design: the last accepted definition (None when
    the last submission was refused or there is none yet), that refusal's diagnostics, and how many
    submissions were made."""
    candidate: dict | None = None
    diagnostics: list = field(default_factory=list)
    submissions: int = 0
    on_submit: object = None  # optional (n, accepted, problems) called after each submission, under the lock
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


def format_diagnostic(d: Diagnostic) -> str:
    """`path: message (hint) [code]`; the code is what the guide's error table is keyed by."""
    text = f"{d.path or '$'}: {d.message}"
    if d.hint:
        text += f" ({d.hint})"
    return f"{text} [{d.code}]"


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def format_ok(result: CheckResult) -> str:
    return (f"OK: {_count(result.nodes, 'node')}, {_count(result.routes, 'route')}, "
            f"model in {_count(result.model, 'node')}, changes files in {result.effects}")


NEEDS_DECIDER = "this pipeline needs a decision model (set DECIDER_ENABLED=true) before it can run"


class PipelineService:
    def __init__(self, store: VersionedStore, user: str, capabilities: frozenset[str] | None = None):
        self.store, self.user, self.capabilities = store, user, capabilities
        self._designs: dict[str, DesignHolder] = {}  # thread id -> the design in progress there
        self._designs_lock = threading.Lock()

    @contextmanager
    def open_design(self, thread_id: str):
        """A holder for the designer agent running on ``thread_id``; removed on exit."""
        holder = DesignHolder()
        with self._designs_lock:
            if thread_id in self._designs:
                raise ValueError(f"a pipeline is already being designed in {thread_id}")
            self._designs[thread_id] = holder
        try:
            yield holder
        finally:
            with self._designs_lock:
                self._designs.pop(thread_id, None)

    def design_holder(self, thread_id) -> DesignHolder | None:
        with self._designs_lock:
            return self._designs.get(thread_id)

    def check(self, source: dict | str, capabilities: frozenset[str] | None = None) -> CheckResult:
        """Validate a definition against the current capabilities and count what it does. Saves nothing."""
        caps = self.capabilities if capabilities is None else capabilities
        try:
            definition = parse_definition(source)
        except DefinitionError as error:
            return CheckResult(list(error.diagnostics))
        diagnostics = validate(definition.raw, capabilities=caps)
        nodes = list(definition.nodes.values())
        kinds = [CATALOG[n.op].kind if n.op in CATALOG else "" for n in nodes]
        return CheckResult(diagnostics, len(nodes), sum(len(n.routes) for n in nodes),
                           kinds.count("model"), kinds.count("effect"))

    def _warnings(self, raw: dict) -> list[str]:
        """What a save notes without refusing: a decide step while the decision model is off (a run of
        it is refused later). Other missing capabilities stay unchecked at save, as they always were."""
        if self.capabilities is None or "decider" in self.capabilities or not raw:
            return []
        nodes = raw.get("nodes")
        names = (n.get("op") for n in nodes if isinstance(n, dict)) if isinstance(nodes, list) else ()
        ops = (CATALOG.get(name) for name in names if isinstance(name, str))
        return [NEEDS_DECIDER] if any(op is not None and "decider" in op.needs for op in ops) else []

    @staticmethod
    def _raw(files: dict) -> dict:
        return json.loads(files[FILE])

    def list(self) -> list[tuple[str, int, str]]:
        return [(i.name, i.version, str(self._raw(i.files).get("description", "")))
                for i in self.store.list_current(SCOPE, self.user)]

    def get(self, name: str, revision: int | None = None) -> tuple[int, dict, bool]:
        """(revision, definition, retired); KeyError for an unknown name or revision."""
        item = self.store.get(SCOPE, self.user, name)
        if item is None:
            raise KeyError(name)
        if revision is None or revision == item.version:
            return item.version, self._raw(item.files), item.removed
        found = self.store.version(SCOPE, self.user, name, revision)
        if found is None:
            raise KeyError(f"{name} revision {revision}")
        return found.version, self._raw(found.files), item.removed

    def prepare(self, name: str, source: dict | str, *, edit: bool) -> Candidate:
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid pipeline name {name!r}: it must match {NAME_RULE}")
        base, before = None, None
        existing = self.store.get(SCOPE, self.user, name)
        if edit:
            if existing is None:
                raise KeyError(f"No pipeline named {name} (see /pipeline list)")
            if existing.removed:
                raise KeyError(f"{name} was deleted; its history is kept but it can't be edited")
            base, before, _ = self.get(name)
        elif existing is not None:
            if existing.removed:
                raise ValueError(f"{name} was used by a deleted pipeline; pick another name")
            raise ValueError(f"a pipeline named {name} already exists; use /pipeline edit")
        try:
            raw = parse_definition(source).raw
            diagnostics = validate(raw)
        except DefinitionError as error:
            raw, diagnostics = {}, list(error.diagnostics)
        full = canonical_json(raw) if raw else (source if isinstance(source, str) else "")
        diff = ""
        if before is not None:
            diff = "".join(difflib.unified_diff(canonical_json(before).splitlines(keepends=True),
                                                full.splitlines(keepends=True),
                                                f"revision {base}", "candidate"))
        request = ApprovalRequest(
            title="pipeline edit" if edit else "pipeline create",
            summary=describe(raw) if raw else "", diff=diff, full=full,
            errors=tuple(format_diagnostic(d) for d in diagnostics))
        return Candidate(name, base, raw, diagnostics, request, self._warnings(raw))

    def save(self, candidate: Candidate) -> int:
        """Re-validate, then save. ValueError for an invalid candidate; RevisionConflict when the
        pipeline changed since it was prepared."""
        diagnostics = validate(candidate.raw) if candidate.raw else \
            candidate.diagnostics or [Diagnostic("invalid", "", "the definition is empty")]
        if diagnostics:
            raise ValueError("the pipeline is not valid: " + "; ".join(format_diagnostic(d) for d in diagnostics))
        creating = candidate.base_revision is None
        return self.store.save(SCOPE, self.user, candidate.name, {FILE: canonical_json(candidate.raw)},
                               "create" if creating else "update",
                               expect=NEW if creating else candidate.base_revision)

    def delete(self, name: str) -> int:
        item = self.store.get(SCOPE, self.user, name)
        if item is None or item.removed:
            raise KeyError(name)
        return self.store.remove(SCOPE, self.user, name, expect=item.version)
