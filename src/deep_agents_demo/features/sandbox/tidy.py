"""``--tidy-sandbox``: put the files of the shared-sandbox days into one chat and drop what can be rebuilt.

Before chat folders every chat worked in the sandbox's top folder. This moves what is left there
(not the users' chat folders, and no hidden entry) into the user's ``old-files`` chat, and deletes
``.venv`` and ``.cache``, which are rebuilt on demand. It is app housekeeping: it runs unjailed.
"""
import shlex
from dataclasses import dataclass, field

from deep_agents_demo.features.sandbox.openshell import USER_MARKER
from deep_agents_demo.features.sandbox.scope import chat_folder
from deep_agents_demo.persistence.chats import valid_name

OLD_CHAT = "old-files"
DELETED = (".venv", ".cache")  # rebuildable
DELETE_TIMEOUT = 600  # seconds: removing a big .venv takes a while


@dataclass
class TidyPlan:
    folder: str                                              # the old-files chat folder
    moves: list[tuple[str, str]] = field(default_factory=list)   # (source, destination), full paths
    deletes: list[str] = field(default_factory=list)         # full paths
    kept: list[str] = field(default_factory=list)            # top-level names left alone


def _names(run, command) -> list[str]:
    result = run(command)
    if result.exit_code != 0:
        lines = (result.output or "").strip().splitlines()
        raise RuntimeError(f"Listing the sandbox failed (exit code {result.exit_code}): "
                           f"{lines[0] if lines else 'no output'}")
    return [name for name in result.output.split("\0") if name]


def make_plan(run, workdir: str, user: str) -> TidyPlan:
    """What would move and what would be deleted. ``run(command)`` runs a command unjailed.

    Only non-hidden top-level entries move, and never a user's folder: one with the marker, or
    (from before the marker) one holding a chat folder the jail made (``<chat>/.cache`` or ``.tmp``).
    Hidden entries stay, except ``.venv`` and ``.cache``, which are deleted."""
    root = workdir.rstrip("/")
    folder = chat_folder(root, user, OLD_CHAT)
    own = folder[len(root) + 1:].split("/")[0]  # the user's own top-level folder
    quoted = shlex.quote(root)
    # The other listings drop stderr (2>/dev/null): a warning must not become an entry name. This
    # one keeps it so a failure has a reason; names are only parsed when the exit code is 0.
    top = _names(run, rf"find {quoted} -mindepth 1 -maxdepth 1 -printf '%f\0'")
    marked = {name.split("/")[0] for name in _names(
        run, rf"find {quoted} -mindepth 2 -maxdepth 2 -type f -name {shlex.quote(USER_MARKER)} "
             r"-printf '%P\0' 2>/dev/null")}
    legacy = set()
    for path in _names(run, rf"find {quoted} -mindepth 3 -maxdepth 3 -type d \( -name .cache -o -name .tmp \) "
                            r"-printf '%P\0' 2>/dev/null"):
        owner, chat, _ = path.split("/", 2)
        if valid_name(chat):
            legacy.add(owner)
    taken = set(_names(run, rf"[ -d {shlex.quote(folder)} ] && find {shlex.quote(folder)} -mindepth 1 "
                            r"-maxdepth 1 -printf '%f\0' 2>/dev/null || true"))
    plan = TidyPlan(folder)
    for name in sorted(top):
        if name in DELETED:
            plan.deletes.append(f"{root}/{name}")
        elif name.startswith(".") or name in marked or name in legacy or name == own:
            plan.kept.append(name)
        else:
            target = name
            for number in range(1, 10_000):
                if target not in taken:
                    break
                target = f"{name}-{number}"
            taken.add(target)
            plan.moves.append((f"{root}/{name}", f"{folder}/{target}"))
    return plan


def apply_plan(run, plan: TidyPlan) -> list[str]:
    """Do the plan; returns the problems (an entry that failed is skipped, the rest go on)."""
    problems = []
    if plan.moves:
        user_folder = plan.folder.rsplit("/", 1)[0]
        made = run(f"mkdir -p -- {shlex.quote(plan.folder)} && touch -- {shlex.quote(user_folder + '/' + USER_MARKER)}")
        if made.exit_code != 0:
            return [f"Couldn't create {plan.folder}: {(made.output or '').strip()}"]
    steps: list[tuple[str, str, int | None]] = [(f"mv -- {shlex.quote(src)} {shlex.quote(dst)}", f"move {src!r}", None) for src, dst in plan.moves]
    steps += [(f"rm -rf -- {shlex.quote(path)}", f"delete {path!r}", DELETE_TIMEOUT) for path in plan.deletes]
    for command, what, timeout in steps:
        result = run(command) if timeout is None else run(command, timeout=timeout)
        if result.exit_code != 0:
            problems.append(f"Couldn't {what}: {(result.output or '').strip()}")
    return problems


def describe(plan: TidyPlan, dry_run: bool) -> list[str]:
    """The lines to print: the plan before it is run (``dry_run``), or what was done."""
    lines = []
    if not plan.moves and not plan.deletes:
        lines.append("Nothing to tidy.")
    else:
        verbs = ("Would move", "Would delete") if dry_run else ("Moved", "Deleted")
        lines += [f"{verbs[0]} {src!r} -> {dst!r}" for src, dst in plan.moves]
        lines += [f"{verbs[1]} {path!r}" for path in plan.deletes]
    if plan.kept:
        lines.append("kept (not visible to chats): " + ", ".join(repr(name) for name in sorted(plan.kept)))
    return lines
