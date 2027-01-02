"""What makes a shell command risky.

Two readings, and either one is enough: text patterns on the whole command, quoted text
included, and the programs the command starts, read as a shell splits it
(``core.shell``), which finds reordered, split and wrapped spellings.
"""
import re
from typing import Any

from deep_agents_demo.core.shell import Program, git_command, programs

DELETES = "deletes files recursively or without asking"
SEARCH_DELETES = "deletes every file a search matches"
PUSHES = "pushes to a remote repository"
RESETS = "throws away uncommitted work"
CLEANS = "deletes untracked files"
BRANCH = "force-deletes a branch"
CHECKOUT = "throws away local changes"
DOWNLOADED = "runs a downloaded script"
DESTROYS = "destroys data on a disk or file"
DD = "writes raw data with dd"
KILLS = "kills processes"
UNINSTALLS = "uninstalls packages"
ADMIN = "runs as an administrator"
RECURSIVE_MODE = "changes permissions or ownership recursively"
EVERYONE = "makes files writable by everyone"
ALIAS = "runs a shell command through a git alias"


class _ModeAfterFlags:
    """``\\bchmod\\s+(?:-\\w+\\s+)*0?777\\b``, in linear time: each run of flags is walked once
    (a "-chmod" inside one leads to the same end)."""
    pattern = r"\bchmod\s+(?:-\w+\s+)*+(?P<mode>0?777\b)?"
    _runs = re.compile(pattern)

    def search(self, text):
        return next((found for found in self._runs.finditer(text) if found["mode"]), None)


# (pattern, why it is risky). Patterns are matched case-sensitively on the whole
# command, so they also catch risky parts of a pipeline or a `&&` chain. The ones that
# look for something after a word try only its first place in a line (or in a part
# between | ; &), which finds the same and stays quick on a long command.
DANGER = [
    (r"\brm\s+(?:-\w*[rRf]\w*|--recursive|--force)\b", DELETES),
    (r"(?m)^(?:(?!\bfind\b).)*+\bfind\b.*\s-(?:delete\b|exec\s+rm\b)", SEARCH_DELETES),
    (r"\bgit\s+push\b", PUSHES),
    (r"\bgit\s+reset\s+--hard\b", RESETS),
    (r"\bgit\s+clean\s+-\w*f", CLEANS),
    (r"\bgit\s+branch\s+-D\b", BRANCH),
    (r"\bgit\s+checkout\s+--\s", CHECKOUT),
    (r"(?<![^|])(?:(?!\b(?:curl|wget)\b)[^|])*+\b(?:curl|wget)\b[^|]*\|\s*(?:sudo\s+)?(?:ba|z)?sh\b", DOWNLOADED),
    (r"(?<![^|])(?:(?!\b(?:curl|wget)\b)[^|])*+\b(?:curl|wget)\b[^|]*\|\s*python3?\b", DOWNLOADED),
    (r"\b(?:mkfs(?:\.\w+)?|shred)\b", DESTROYS),
    (r"(?<![^|;&])(?:(?!\bdd\s)[^|;&])*+\bdd\s[^|;&]*\bif=", DD),
    (r"\b(?:kill\s+-9|pkill|killall)\b", KILLS),
    (r"\b(?:pip|uv\s+pip|npm|apt(?:-get)?)\s+(?:uninstall|remove|purge)\b", UNINSTALLS),
    (r"\bsudo\b", ADMIN),
    (r"\b(?:chmod|chown)\s+-\w*R", RECURSIVE_MODE),
    (_ModeAfterFlags(), EVERYONE),
    (r">\s*/dev/(?:sd|nvme|disk)", "writes to a disk device"),
    (r":\(\)\s*\{\s*:\|:&\s*\};:", "is a fork bomb"),
]


_DANGER: list[tuple[Any, str]] = [(re.compile(pattern) if isinstance(pattern, str) else pattern, reason) for pattern, reason in DANGER]


def _flag(args, letters: str, *long: str) -> bool:
    """Whether a short option holds one of ``letters``, or an option is (the start of) a long one."""
    for arg in args:
        if arg == "--":
            return False
        if arg.startswith("--"):
            if len(arg) > 3 and any(name.startswith(arg) for name in long):
                return True
        elif arg.startswith("-") and any(letter in arg[1:] for letter in letters):
            return True
    return False


def _git(args):
    command, rest = git_command(args)
    # An alias given on the command line runs in the subcommand's place.
    for option, setting in zip(args, args[1:], strict=False):
        name, _, value = setting.partition("=")
        if option != "-c" or name != f"alias.{command}":
            continue
        if value.startswith("!"):
            yield ALIAS
        elif value.split()[:1] and value.split()[0] in ("push", "reset", "clean", "branch", "checkout"):
            command, rest = value.split()[0], value.split()[1:] + rest
    if command == "push":
        yield PUSHES
    elif command == "reset" and _flag(rest, "", "--hard"):
        yield RESETS
    elif command == "clean" and _flag(rest, "f", "--force"):
        yield CLEANS
    elif command == "branch" and (_flag(rest, "D") or _flag(rest, "d", "--delete") and _flag(rest, "f", "--force")):
        yield BRANCH
    elif command == "checkout" and "--" in rest[:-1]:
        yield CHECKOUT


def _why(program: Program):
    name, args = program.name, program.args
    if "sudo" in program.via or name == "sudo":
        yield ADMIN
    if program.downloaded and (name in ("sh", "bash", "zsh") or re.fullmatch(r"python3?", name)):
        yield DOWNLOADED
    if name == "rm":
        if program.via & {"xargs", "find"}:
            yield SEARCH_DELETES
        elif _flag(args, "rRf", "--recursive", "--force"):
            yield DELETES
    elif name == "find" and "-delete" in args:
        yield SEARCH_DELETES
    elif name == "git":
        yield from _git(args)
    elif name == "mkfs" or name.startswith("mkfs.") or name == "shred":
        yield DESTROYS
    elif name == "dd" and any(arg.startswith("if=") for arg in args):
        yield DD
    elif name in ("pkill", "killall"):
        yield KILLS
    elif name == "kill":
        signals = {"9", "KILL", "SIGKILL"}
        if any(arg[:1] == "-" and arg[1:] in signals for arg in args) or any(
                option in ("-s", "-n", "--signal") and value in signals for option, value in zip(args, args[1:], strict=False)):
            yield KILLS
    elif name in ("pip", "npm", "apt", "apt-get", "uv"):
        words = [arg for arg in args if not arg.startswith("-")]
        if name == "uv":
            words = words[1:] if words[:1] == ["pip"] else []
        if words[:1] and words[0] in ("uninstall", "remove", "purge"):
            yield UNINSTALLS
    elif name in ("chmod", "chown"):
        if _flag(args, "R", "--recursive"):
            yield RECURSIVE_MODE
        if name == "chmod" and any(arg in ("777", "0777") for arg in args):
            yield EVERYONE


def risky_command(command: str) -> list[str]:
    """Why a shell command is risky (empty if it isn't), without duplicates."""
    reasons = [reason for pattern, reason in _DANGER if pattern.search(command or "")]
    for program in programs(command):
        reasons.extend(_why(program))
    return list(dict.fromkeys(reasons))
