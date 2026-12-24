"""Versioned items, generically: plan a change, show it for approval, then save it.

An item (a skill, an agent) belongs to one user (scope "user") or to the shared
marketplace. Each tool call becomes an ``ItemChange`` (create, update, remove,
import, restore, publish, install, uninstall) that knows its validation errors, a
summary, a diff and the full files. A UI shows the change before the user approves
it. The tool plans the change again when it runs (files and other changes may have
moved on since), and saves it only if it is still the one that was approved (a
fingerprint taken at approval), so what is approved is what is saved. ``ItemManager``
holds what every kind of item shares; ``features/skills`` and ``features/agents`` fill in their formats.
"""
import difflib
import hashlib
import inspect
import json
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import yaml
from deepagents.middleware.skills import _FRONTMATTER_PATTERN

from deep_agents_demo.models.approvals import ApprovalRequest
from deep_agents_demo.persistence.versioned_store import VersionedStore

USER, MARKETPLACE = "user", "marketplace"
SCOPES = (USER, MARKETPLACE)
MAX_YAML_DEPTH = 50  # far past any real frontmatter, far short of Python's recursion limit
# What str.splitlines() (and so a terminal) may take for the end of a line.
_LINE_BREAKS = re.compile("[\\n\\r\\x0b\\x0c\\x1c\\x1d\\x1e\\x85\\u2028\\u2029]")
# Characters that draw nothing without being Unicode spaces (the emoji joiners are not among them).
_UNDRAWN = "\\u2800\\u3164\\u115f\\u1160\\uffa0\\u200b\\u2060-\\u2064\\ufeff\\u00ad\\u180e"
_BLANK_RUN = re.compile(f"[\\s{_UNDRAWN}]{{9,}}")
MAX_FIELD = 500  # characters of a one-line field
MAX_FILES_LISTED = 30
MAX_WARNINGS_LISTED = MAX_NOTES_LISTED = 10


def unbroken(text) -> str:
    """``text`` with its line breaks shown as ``\n`` and so on, so it stays one line."""
    return _LINE_BREAKS.sub(lambda found: found.group().encode("unicode_escape").decode(), str(text))


def collapsed(text) -> str:
    """``unbroken``, with a long run of blank characters counted instead of shown."""
    def count(run):
        kind = "spaces" if run.group().isspace() else "blank characters"
        return f"[{len(run.group())} {kind}]"
    return _BLANK_RUN.sub(count, unbroken(text))


def one_line(text) -> str:
    """The rule for a one-line field of an approval: no line break, no screenful of blanks, no
    more than ``MAX_FIELD`` characters. What it hides must be in the request's full text."""
    text = collapsed(text)
    more = len(text) - MAX_FIELD
    return text if more <= 0 else f"{text[:MAX_FIELD]}… [{more} more characters; see the full text]"


def _listed(values, limit: int) -> str:
    shown = ", ".join(one_line(value) for value in values[:limit])
    more = len(values) - limit
    return shown if more <= 0 else f"{shown} and {more} more; see the full text"


def _lines(text: str) -> list[str]:
    """Split on "\n" only: any other change of characters must stay a change of lines."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def _endings(text: str) -> str:
    """The kind of line endings: "none", "LF", "CRLF", or "mixed" with the counts."""
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    if crlf and lf:
        return f"mixed ({crlf} CRLF, {lf} LF)"
    return "CRLF" if crlf else "LF" if lf else "none"


def _ending_notes(old: str | None, new: str | None) -> list[str]:
    """Readable words for the changes of line endings, which a diff's lines hardly show.
    None: the file isn't there on that side."""
    if old is None or new is None:
        only = _endings((new if old is None else old) or "")
        return [f"{only} line endings"] if only.startswith("mixed") else []
    notes = []
    before, after = _endings(old), _endings(new)
    # Two mixes with equal counts can still differ in which lines end how.
    moved = (before.startswith("mixed") and before == after
             and [line.endswith("\r") for line in old.split("\n")[:-1]]
             != [line.endswith("\r") for line in new.split("\n")[:-1]])
    if moved or before != after and {before, after} != {"none", "LF"}:
        notes.append(f"line endings changed: {before} to {after}")
    if old and new and old.endswith("\n") != new.endswith("\n"):
        notes.append(f"newline at end of file {'added' if new.endswith(chr(10)) else 'removed'}")
    return notes


def load_yaml(text: str):
    """``yaml.safe_load`` for text nobody vouches for: every failure is a ValueError, and so is
    nesting too deep to be written back (a list that contains itself included)."""
    try:
        value = yaml.safe_load(text)
    except RecursionError:
        raise ValueError("nested too deeply") from None
    except (yaml.YAMLError, ValueError) as error:  # ValueError: an impossible date
        raise ValueError(str(error).splitlines()[0]) from None
    level = [value]
    for _ in range(MAX_YAML_DEPTH):
        below = {id(child): child for item in level if isinstance(item, (dict, list, tuple))  # !!pairs: tuples
                 for child in (item.values() if isinstance(item, dict) else item)}  # once, however often aliased
        level = list(below.values())
        if not level:
            return value
    raise ValueError("nested too deeply")


def split_frontmatter(content: str) -> tuple[dict, str]:
    """(frontmatter, body) of a Markdown file with YAML frontmatter; ({}, content) if none.
    Raises ValueError for frontmatter that is not valid YAML."""
    match = _FRONTMATTER_PATTERN.match(content)
    if not match:
        return {}, content
    try:
        front = load_yaml(match.group(1)) or {}
    except ValueError as error:
        raise ValueError(f"invalid YAML frontmatter ({error})") from None
    return (front if isinstance(front, dict) else {}), content[match.end():].lstrip("\n")


def description_of(text: str) -> str:
    """The frontmatter's description; "" for a stored file whose frontmatter can't be read."""
    try:
        return str(split_frontmatter(text)[0].get("description", ""))
    except ValueError:
        return ""


CHANGED = "it changed after you approved it, so nothing was saved; ask again"
UNRECORDED = "there is no approval on record for this change, so nothing was saved; ask again"
# Text that isn't UTF-8 (a lone surrogate) is stored as "?", so what runs would not be what was read.
NOT_UTF8 = "bad arguments: text that isn't valid UTF-8"


@dataclass
class ItemChange:
    action: str                       # create, update, remove, import, restore, publish, install, uninstall
    name: str
    owner: str                        # the user asking
    scope: str = USER                 # where the change lands: user or marketplace
    before: dict | None = None        # current files, if any
    after: dict | None = None         # files after the change (None when removed / uninstalled)
    version_from: int | None = None
    version_to: int | None = None
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)   # shown in the summary; the user decides
    # Called when the user approves this change (set on a preview by ItemManager.plan).
    approved: Callable[[], None] | None = field(default=None, repr=False, compare=False)

    # Subclasses set these; class attributes, not dataclass fields.
    noun = "Item"
    main_file = ""

    @property
    def description(self) -> str:
        files = self.after or self.before or {}
        return description_of(files.get(self.main_file, ""))

    def tools_used(self) -> list[str]:
        """The tools the item says it uses, for the summary (none by default)."""
        return []

    def _file_diffs(self):
        """(diff lines, lines added, lines removed, notes) for each file that differs in any way."""
        before, after = self.before or {}, self.after or {}
        for path in sorted(set(before) | set(after)):
            old, new = before.get(path), after.get(path)
            if old == new:
                continue
            source = f"a/{unbroken(path)}" if old is not None else "/dev/null"
            target = f"b/{unbroken(path)}" if new is not None else "/dev/null"
            notes = _ending_notes(old, new)
            kinds = {_endings(text) for text in (old, new) if text is not None}
            old, new = old or "", new or ""
            if kinds == {"CRLF"}:  # nothing changes about them: compared without the "\r"
                old, new = old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
            hunks = list(difflib.unified_diff(_lines(old), _lines(new), lineterm=""))[2:]  # no headers
            if any(kind.startswith("mixed") for kind in kinds):  # ui/ shows CRLF as a plain line end
                hunks = [line[:-1] + "\\r" if line.endswith("\r") else line for line in hunks]
            added = sum(line.startswith("+") for line in hunks)
            removed = sum(line.startswith("-") for line in hunks)
            if not hunks and not notes:
                notes = ["changed, but not visible in a diff; see the full text"]
            yield ([f"--- {source}", f"+++ {target}", *(f"({note})" for note in notes), *hunks],
                   added, removed, notes)

    def diff(self) -> str:
        return "\n".join(line for lines, *_ in self._file_diffs() for line in lines) or "(no changes)"

    def full(self) -> str:
        files = self.after if self.after is not None else self.before or {}
        label = "files that will be removed" if self.after is None else "files after the change"
        cut = self._cut_from_summary()
        head = "--- cut from the summary ---\n" + "".join(
            f"=== {what} ===\n{unbroken(value)}\n" for what, value in cut) if cut else ""
        return head + f"--- {label} ---\n" + "\n".join(
            f"=== {unbroken(path)} ===\n" + text.rstrip("\n") + "\n" for path, text in sorted(files.items()))

    def _files(self) -> list[str]:
        return sorted((self.after if self.after is not None else self.before or {}))

    def _cut_from_summary(self) -> list[tuple[str, str]]:
        """(what, value) for everything the summary shortens or leaves out."""
        fields = [("name", repr(self.name)), ("for", self.where()), ("description", self.description.strip()),
                  ("tools", ", ".join(self.tools_used()))]
        cut = [(what, value) for what, value in fields if one_line(value) != unbroken(value)]
        for what, values, limit in (("file", self._files(), MAX_FILES_LISTED),
                                    ("warning", self.warnings, MAX_WARNINGS_LISTED),
                                    ("error", self.errors, len(self.errors))):
            cut += [(what, value) for number, value in enumerate(values)
                    if number >= limit or one_line(value) != unbroken(value)]
        return cut

    def fingerprint(self) -> str:
        """What saving this change would do: not version numbers, which move on harmlessly."""
        saved = json.dumps([self.action, self.name, self.scope, self.after], sort_keys=True)
        return hashlib.sha256(saved.encode()).hexdigest()

    def as_request(self) -> ApprovalRequest:
        """What a front end shows for approval."""
        return ApprovalRequest(title=f"{self.action}_{self.noun.lower()}", summary=self.summary(),
                               diff=self.diff(), full=self.full(),
                               errors=tuple(one_line(error) for error in self.errors))

    def where(self) -> str:
        if self.action in ("install", "uninstall"):
            return f"marketplace {self.noun.lower()}, for user {self.owner}"
        return "marketplace, shared with everyone" if self.scope == MARKETPLACE else f"user: {self.owner}"

    def summary(self) -> str:
        """A few lines, each built here: what comes from the item stays on its own line."""
        if self.action in ("install", "uninstall"):
            versions = f"marketplace v{self.version_to or self.version_from}"
        elif self.version_from:
            versions = f"v{self.version_from} -> v{self.version_to}"
        else:
            versions = f"new, v{self.version_to}"
        lines = [f"{self.noun} change requested: {self.action.upper()} {one_line(repr(self.name))} "
                 f"({one_line(self.where())}), {versions}"]
        description = self.description.strip()
        if description:
            lines.append(f"  {one_line(description)}")
        tools = self.tools_used()
        if tools:
            lines.append(f"  Tools it uses: {one_line(', '.join(tools))}")
        diffs = list(self._file_diffs())
        added, removed = sum(d[1] for d in diffs), sum(d[2] for d in diffs)
        found = list(dict.fromkeys(note for d in diffs for note in d[3]))
        if len(found) > MAX_NOTES_LISTED:
            found[MAX_NOTES_LISTED:] = [f"and {len(found) - MAX_NOTES_LISTED} more; see the diff"]
        notes = "".join(f" · {note}" for note in found)
        lines.append(f"  Changes: +{added} lines, -{removed} lines{notes} · "
                     f"files: {_listed(self._files(), MAX_FILES_LISTED)}")
        lines.append("  Checks: " + ("; ".join(map(one_line, self.errors)) if self.errors else
                                     "format OK · no credentials found"))
        lines.extend(f"  Warning: {one_line(warning)}" for warning in self.warnings[:MAX_WARNINGS_LISTED])
        if len(self.warnings) > MAX_WARNINGS_LISTED:
            lines.append(f"  and {len(self.warnings) - MAX_WARNINGS_LISTED} more; see the full text")
        return "\n".join(lines)


class ItemManager:
    """One user's versioned items of one kind (skills, agents): their own (scope
    "user") and the shared marketplace catalogue they publish to and install from.

    Template methods: a subclass sets ``noun``, ``change_type``, ``main_file`` and
    ``browse_tool``; provides ``plan_create``, ``plan_update``, ``plan_import``,
    ``tools`` and ``feature``; and overrides the hooks (``validate``, ``warnings``,
    ``after_apply``, ``_tool_errors``) as its format needs. Everything else (scopes,
    versions, remove/restore, publish/install, applying, browsing) lives here.
    """

    noun = "item"
    change_type = ItemChange
    main_file = ""
    browse_tool = "browse_marketplace"
    own_source = "user"  # how overview() labels the user's own items

    def __init__(self, store: VersionedStore, owner: str):
        self.store, self.owner = store, owner
        # Approved calls from one step run in parallel threads: apply them one at a time,
        # so each re-plans against the latest state and folder rewrites don't overlap.
        self.lock = threading.RLock()
        # A gated call (see _call) -> the fingerprint of the change the user approved for it, the
        # latest if asked twice. Kept, not used up, so two identical calls are both held to it.
        self._approved: dict[str, str] = {}
        # True where every gated tool call is approved first (the app): none on record, nothing saved.
        self.needs_approval = False
        # Names from the tools registry, set once the agent's features are known; a
        # skill's ``tools`` must come from it. None skips the check.
        self.known_tools = None

    def _owner(self, scope):
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}")
        return self.owner if scope == USER else ""

    def _live(self, name, scope):
        item = self.store.get(scope, self._owner(scope), name)
        return item if item and not item.removed else None
    # hooks ------------------------------------------------------------------------
    def validate(self, name, files) -> list[str]:
        """Everything that stops the item being saved."""
        raise NotImplementedError

    def warnings(self, files) -> list[str]:
        """Shown to the user, who decides."""
        return []

    def after_apply(self) -> None:
        """Called after every saved change."""

    # planning (no side effects) -------------------------------------------------
    def _change(self, action, name, after, errors=(), scope=USER):
        current = self.store.get(scope, self._owner(scope), name)
        live = current if current and not current.removed else None
        change = self.change_type(action, name, self.owner, scope,
                             before=live.files if live else None, after=after,
                             version_from=live.version if live else None,
                             version_to=(current.version + 1) if current else 1,
                             errors=list(errors))
        if after is not None and not change.errors:
            change.errors = self.validate(name, after)
            change.warnings = self.warnings(after)
        return change

    def _tool_errors(self, tools):
        """An item's declared tools must exist in the registry (the agent can't add tools)."""
        if tools is None:
            return []
        if not isinstance(tools, (list, tuple)) or not all(isinstance(t, str) for t in tools):
            return ["tools must be a list of tool names"]
        unknown = [t for t in tools if self.known_tools is not None and t not in self.known_tools]
        if unknown:
            return [f"no tool named {', '.join(unknown)} "
                    f"(available: {', '.join(sorted(self.known_tools))})"]
        return []
    def plan_remove(self, name, scope=USER):
        if self._live(name, scope) is None:
            return self._change("remove", name, None, [f"no {scope} {self.noun} named {name!r}"], scope)
        return self._change("remove", name, None, scope=scope)

    def plan_restore(self, name, version, scope=USER):
        old = self.store.version(scope, self._owner(scope), name, int(version))
        if old is None:
            return self._change("restore", name, None, [f"{name!r} has no version {version}"], scope)
        return self._change("restore", name, dict(old.files), scope=scope)

    def plan_publish(self, name):
        """Copy one of the user's items to the marketplace (a new item or a new version)."""
        mine = self._live(name, USER)
        if mine is None:
            return self._change("publish", name, None, [f"no user {self.noun} named {name!r} to publish"],
                                MARKETPLACE)
        return self._change("publish", name, dict(mine.files), scope=MARKETPLACE)

    def plan_install(self, name):
        listed = self._live(name, MARKETPLACE)
        if listed is None:
            return self.change_type("install", name, self.owner, MARKETPLACE,
                                    errors=[f"the marketplace has no {self.noun} named {name!r}; "
                                            f"see {self.browse_tool}"])
        if name in self.store.installed(self.owner):
            return self.change_type("install", name, self.owner, MARKETPLACE,
                                    errors=[f"{name!r} is already installed"])
        change = self.change_type("install", name, self.owner, MARKETPLACE, after=dict(listed.files),
                                  version_to=listed.version)
        change.errors, change.warnings = self.validate(name, listed.files), self.warnings(listed.files)
        return change

    def plan_uninstall(self, name):
        if name not in self.store.installed(self.owner):
            return self.change_type("uninstall", name, self.owner, MARKETPLACE,
                                    errors=[f"{name!r} is not installed"])
        listed = self.store.get(MARKETPLACE, "", name)
        return self.change_type("uninstall", name, self.owner, MARKETPLACE,
                                before=dict(listed.files) if listed else {},
                           version_from=listed.version if listed else None)

    def plan(self, tool_name, args) -> ItemChange | None:
        """The change a gated tool call would make, or None for other tools."""
        verbs = ("create", "update", "remove", "restore", "import", "publish", "install", "uninstall")
        planners = {f"{verb}_{self.noun}": getattr(self, f"plan_{verb}") for verb in verbs}
        planner = planners.get(tool_name)
        if planner is None:
            return None
        verb = tool_name.removesuffix(f"_{self.noun}")
        try:
            json.dumps(args, ensure_ascii=False).encode("utf-8")  # any depth: names, paths, contents
        except UnicodeEncodeError:
            return self.change_type(verb, "?", self.owner, errors=[NOT_UTF8])
        try:
            change = planner(**args)
            call, shown = self._call(planner, (), args), change.fingerprint()
            change.approved = partial(self._approved.__setitem__, call, shown)
            return change
        except (TypeError, ValueError) as error:  # arguments the model got wrong
            return self.change_type(verb, str(args.get("name", "?")),
                                    self.owner, errors=[f"bad arguments: {error}"])

    @staticmethod
    def _call(planner, args, kwargs) -> str:
        """One gated call, the same whether read from the model's arguments (the preview) or
        from the tool's parameters: the planner and everything it is given, defaults included."""
        bound = inspect.signature(planner).bind(*args, **kwargs)
        bound.apply_defaults()
        given = dict(bound.arguments)
        if "version" in given:
            given["version"] = int(given["version"])  # the tool gets "1" as 1
        call = json.dumps([planner.__name__, given], sort_keys=True)
        return hashlib.sha256(call.encode()).hexdigest()  # file bodies aren't kept

    # applying ---------------------------------------------------------------------
    def perform(self, planner, *args, **kwargs) -> dict:
        """The tools' way in: plan and apply under one lock, so parallel calls see each other's
        results. A change the user approved is saved only if it is still the one they saw, and
        with ``needs_approval`` nothing else is. A change with errors of its own reports those."""
        with self.lock:
            change = planner(*args, **kwargs)
            if not change.errors:
                approved = self._approved.get(self._call(planner, args, kwargs))
                refusal = None
                if approved is None:
                    refusal = UNRECORDED if self.needs_approval else None
                elif approved != change.fingerprint():
                    refusal = CHANGED
                if refusal:
                    return {"saved": False, "errors": [f"{change.name!r}: {refusal}"]}
            return self._apply(change)

    def apply(self, change: ItemChange) -> dict:
        with self.lock:
            return self._apply(change)

    def _apply(self, change: ItemChange) -> dict:
        if change.errors:
            return {"saved": False, "errors": change.errors}
        result = {"saved": True, "action": change.action, "name": change.name, "scope": change.scope}
        if change.action == "install":
            self.store.install(self.owner, change.name)
        elif change.action == "uninstall":
            self.store.uninstall(self.owner, change.name)
        elif change.action == "remove":
            result["version"] = self.store.remove(change.scope, self._owner(change.scope), change.name)
        else:
            result["version"] = self.store.save(change.scope, self._owner(change.scope), change.name,
                                                change.after, change.action)
        self.after_apply()
        return {**result, "note": self.note(change)}

    def note(self, change: ItemChange) -> str:
        """What the model is told after an approved change."""
        return "The change is available from the user's next message."

    def sync_folder(self):
        """Write the user's items where they are loaded from (nothing by default)."""
        return None

    # read-only views ----------------------------------------------------------------
    def browse(self, query=""):
        installed = set(self.store.installed(self.owner))
        query = query.lower().strip()
        found = []
        for item in self.store.list_current(MARKETPLACE, ""):
            description = description_of(item.files[self.main_file])
            if query and query not in item.name.lower() and query not in description.lower():
                continue
            found.append({"name": item.name, "description": description, "version": item.version,
                          "installed": item.name in installed})
        return found

    def overview(self):
        mine = {s.name: s for s in self.store.list_current(USER, self.owner)}
        rows = [{"name": name, "source": self.own_source, "version": item.version}
                for name, item in sorted(mine.items())]
        for name in self.store.installed(self.owner):
            listed = self._live(name, MARKETPLACE)
            rows.append({"name": name, "source": "marketplace (installed)",
                         "version": listed.version if listed else None,
                         "note": ("removed from the marketplace" if listed is None else
                                  f"overridden by your own {self.noun} with the same name" if name in mine
                                  else "")})
        return rows
