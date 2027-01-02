"""Reads a shell command the way a shell splits it, far enough to tell which programs it runs.

``programs(command)`` gives every program the command starts: words with their quotes
removed, one entry per simple command (``;``, ``&&``, ``||``, ``|``, ``&``, newlines,
subshells), looking through ``env``, ``sudo``, ``xargs``, ``find -exec``, ``bash -c``
and the like. Quoted text is data unless a program runs it.

It is not a shell: variables and globs are left as written. It only adds to what the
text patterns of the guardrails and ``DISABLED_TOOLS`` find, so it never raises and,
when unsure, reads more rather than less. Its work is bounded, so a huge command is quick.
"""
import re
from dataclasses import dataclass, field
from typing import Any

_BUDGET = 400_000  # characters and words read in all, however deeply commands are nested
_PLAIN = re.compile(r"[^ \t\r\n'\"\\;&|()<>`$#]+")
_QUOTED = re.compile(r"[^\"\\`$]+")
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*(?:\[[^\]]*\])?\+?=")
_ESCAPE = re.compile(r"\\(x[0-9A-Fa-f]{1,2}|u[0-9A-Fa-f]{1,4}|U[0-9A-Fa-f]{1,8}|[0-7]{1,3}|.)", re.S)
_LETTERS = {"n": "\n", "t": "\t", "r": "\r"}
_RESERVED = frozenset({"{", "}", "!", "then", "do", "else", "elif", "if", "while", "until", "coproc"})
_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "ash"})
_FETCHERS = frozenset({"curl", "wget"})
# Programs that run the rest of their words, with their options that take the next word.
_WRAPPERS = {
    "env": {"-u", "--unset", "-C", "--chdir"},
    "sudo": {"-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-U", "-T", "-R", "--user", "--group", "--chdir",
             "--prompt", "--host", "--close-from", "--other-user", "--role", "--type"},
    "doas": {"-u", "-C", "-a"},
    "xargs": {"-I", "-n", "-P", "-L", "-d", "-E", "-s", "-a", "--max-args", "--max-procs", "--delimiter",
              "--arg-file", "--max-lines", "--max-chars"},
    "time": {"-o", "-f"},
    "nohup": set(), "command": set(), "builtin": set(), "setsid": set(),
    "exec": {"-a"},
    "nice": {"-n", "--adjustment"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "stdbuf": {"-i", "-o", "-e"},
    "ionice": {"-c", "-n", "-p"},
}


@dataclass
class Program:
    name: str                      # without its folder: "/bin/rm" and "\rm" are "rm"
    args: list
    via: frozenset = frozenset()   # what runs it: "sudo", "xargs", "find"...
    downloaded: bool = False       # curl or wget comes before it in the same pipeline


@dataclass
class _Command:
    pipeline: int
    words: list = field(default_factory=list)
    inputs: list = field(default_factory=list)   # heredoc and here-string texts
    since: int | None = None                     # after a group: the group's first pipeline


class _Frame:
    """One level of reading: the command line itself, or a ``$(...)`` or backtick inside it."""

    def __init__(self, close=None, quoted=False):
        self.close, self.quoted, self.depth = close, quoted, 0
        self.word = None               # the parts of the word being read
        self.command = None
        self.redirect = None           # what the next word is: "file", "string" or a heredoc's "<<"
        self.groups = []               # where the open (...) and {...} groups began, as pipelines
        self.piping = False            # the last operator was "|": a line break doesn't end it
        self.literal = False           # the word has a quote (a heredoc delimiter's body is then data)


class _Reader:
    def __init__(self):
        self.commands = []
        self.substitutions = []        # unquoted heredoc bodies, which a shell expands
        self.pipeline = 0
        self.heredocs = []             # (delimiter, strip tabs, quoted, command)
        # line -> where it last starts, as written and without tabs
        self.ends: tuple[dict[str, int], dict[str, int]] | None = None
        self.tail = (-1, -1)           # (pipeline, first pipeline of the group that feeds it)

    def end_group(self, frame):
        """What follows a group on the same pipeline reads the output of all of it."""
        if frame.groups:
            start = frame.groups.pop()
            if self.tail[0] == self.pipeline:
                start = min(start, self.tail[1])
            self.tail = (self.pipeline, start)

    def command(self, frame):
        if frame.command is None:
            frame.command = _Command(self.pipeline)
            if self.tail[0] == self.pipeline:    # made after the group closed, on its pipeline
                frame.command.since = self.tail[1]
        return frame.command

    def add(self, frame, text):
        if frame.word is None:
            frame.word = []
        frame.word.append(text)

    def end_word(self, frame):
        if frame.word is None:
            return
        word, redirect, literal = "".join(frame.word), frame.redirect, frame.literal
        frame.word, frame.redirect, frame.literal = None, None, False
        if redirect is None:
            command = self.command(frame)
            if not command.words and not literal:
                if word == "{":
                    frame.groups.append(self.pipeline)
                elif word == "}":
                    self.end_group(frame)
            command.words.append(word)
        elif redirect == "string":
            self.command(frame).inputs.append(word)
        elif redirect in ("<<", "<<-"):
            self.heredocs.append((word, redirect == "<<-", literal, self.command(frame)))

    def end_command(self, frame, piped=False):
        self.end_word(frame)
        frame.redirect = None
        if frame.command is not None:
            self.commands.append(frame.command)
            frame.command = None
        frame.piping = False
        if not piped:
            self.pipeline += 1

    def bodies(self, text, at):
        """Past the heredoc bodies that start at ``at``, each given to its command. One that
        never ends is read on as commands: the "<<" may have been something else (``$((1<<2))``)."""
        for delimiter, strip, literal, command in self.heredocs:
            if self.last_line(text, delimiter, strip) < at:
                continue
            lines = []
            while at < len(text):
                end = text.find("\n", at)
                end = len(text) if end < 0 else end
                line, at = text[at:end].rstrip("\r"), end + 1
                if (line.lstrip("\t") if strip else line) == delimiter:
                    break
                lines.append(line)
            body = "\n".join(lines)
            command.inputs.append(body)
            if not literal and ("$(" in body or "`" in body):
                self.substitutions.append(body)
        self.heredocs.clear()
        return at

    def last_line(self, text, line, strip) -> int:
        """Where the last line that reads ``line`` starts, or -1 (indexed once, to stay linear)."""
        if self.ends is None:
            self.ends, place = ({}, {}), 0
            for written in text.split("\n"):
                self.ends[0][written.rstrip("\r")] = self.ends[1][written.rstrip("\r").lstrip("\t")] = place
                place += len(written) + 1
        return self.ends[strip].get(line, -1)

    def read(self, text, quoted=False):
        """Split ``text`` into ``commands``. ``quoted``: it is a heredoc body, where only
        substitutions run."""
        stack = [_Frame(quoted=quoted)]
        at, size = 0, len(text)
        while at < size:
            frame, char = stack[-1], text[at]
            following = text[at + 1] if at + 1 < size else ""
            run = (_QUOTED if frame.quoted else _PLAIN).match(text, at)
            if run:
                self.add(frame, run.group())
                at = run.end()
                continue
            at += 1
            if char == "$" and following == "(":
                stack.append(_Frame(close=")"))
                self.pipeline += 1
                at += 1
            elif char == "`":
                if frame.close == "`" and not frame.quoted:
                    self.close(stack)
                else:
                    stack.append(_Frame(close="`"))
                    self.pipeline += 1
            elif frame.quoted:
                if char == '"' and not (quoted and len(stack) == 1):
                    frame.quoted = False
                elif char == "\\" and following and following in '$`"\\\n':
                    self.add(frame, "" if following == "\n" else following)
                    at += 1
                else:
                    self.add(frame, char)
            elif char in "'\"" or (char == "$" and following and following in "'\""):
                if char == "$":
                    char, at = following, at + 1
                    if char == "'":   # $'...': a backslash keeps the next character, quotes included
                        end = at
                        while end < size and text[end] != "'":
                            end += 2 if text[end] == "\\" else 1
                        self.add(frame, _ESCAPE.sub(_unescaped, text[at:end]))
                        frame.literal = True
                        at = end + 1
                        continue
                frame.literal = True
                self.add(frame, "")
                if char == '"':
                    frame.quoted = True
                else:
                    end = text.find("'", at)
                    end = size if end < 0 else end
                    self.add(frame, text[at:end])
                    at = end + 1
            elif char == "\\":
                if following == "\n":
                    at += 1
                elif text.startswith("\r\n", at):
                    at += 2
                elif following:
                    frame.literal = True
                    self.add(frame, following)
                    at += 1
            elif char in " \t\r":
                self.end_word(frame)
            elif char == "\n":
                # After "|" (and comments, blank lines or the "(" or "{" that opens a group) the
                # shell goes on with the same pipeline.
                self.end_word(frame)
                if not (frame.piping and frame.command is None):
                    opens = frame.piping and frame.command is not None and frame.command.words == ["{"]
                    self.end_command(frame, piped=opens)
                    frame.piping = opens
                at = self.bodies(text, at)
            elif char == "#" and frame.word is None:
                end = text.find("\n", at)
                at = size if end < 0 else end
            elif char == ";":
                self.end_command(frame)
            elif char == "&" and following == ">":
                self.end_word(frame)
            elif char == "&":
                self.end_command(frame)
                at += following == "&"
            elif char == "|":
                self.end_command(frame, piped=following != "|")
                frame.piping = following != "|"
                at += following in ("|", "&")
            elif char == "(":
                piping = frame.piping
                frame.depth += 1
                self.end_command(frame, piped=True)
                frame.groups.append(self.pipeline)
                frame.piping = piping
            elif char == ")":
                if frame.depth:
                    frame.depth -= 1
                    self.end_command(frame, piped=True)
                    self.end_group(frame)
                elif frame.close == ")":
                    self.close(stack)
                else:
                    self.end_command(frame, piped=True)
            elif char in "<>":
                if frame.word is not None and "".join(frame.word).isdigit():
                    frame.word = None          # "2>": the file descriptor is not a word
                self.end_word(frame)
                if text.startswith("<<", at - 1):
                    if text.startswith("<<<", at - 1):
                        frame.redirect, at = "string", at + 2
                    else:
                        strip = text.startswith("<<-", at - 1)
                        frame.redirect, at = ("<<-" if strip else "<<"), at + 1 + strip
                else:
                    frame.redirect = "file"
                    at += following in (">", "&", "|")
            else:
                self.add(frame, char)
        while len(stack) > 1:
            self.close(stack)
        self.end_command(stack[0])
        return self

    def close(self, stack):
        """The end of a substitution: its command is done and the outer word goes on."""
        self.end_command(stack.pop())
        self.add(stack[-1], "$()")


def _unescaped(found) -> str:
    """The character a ``$'...'`` escape stands for."""
    code = found[1]
    if len(code) > 1 and code[0] in "xuU":
        return chr(min(int(code[1:], 16), 0x10FFFF))
    if code[0] in "01234567":
        return chr(int(code, 8))
    return _LETTERS.get(code, code)


def _base(word: str) -> str:
    return word.rsplit("/", 1)[-1]


def _unwrap(words):
    """(index of the program's word, the wrappers before it, scripts given to ``env -S``)."""
    scripts: list[str] = []
    at, via = 0, set()
    while at < len(words):
        word = words[at]
        if word in _RESERVED or _ASSIGNMENT.match(word):
            at += 1
            continue
        name = _base(word)
        takes = _WRAPPERS.get(name)
        if takes is None:
            break
        via.add(name)
        at += 1
        while at < len(words) and words[at].startswith("-"):
            option = words[at]
            at += 1
            if option == "--":
                break
            if name == "command" and option in ("-v", "-V"):
                return len(words), via, scripts   # only looks the name up
            if name == "env" and option.startswith(("-S", "--split-string")):
                value = option.partition("=")[2] if option.startswith("--") else option[2:]
                if not value and at < len(words):
                    value, at = words[at], at + 1
                scripts.append(value)
            elif option in takes:
                at += 1
            elif not option.startswith("--"):     # "-nu bob": the first option that takes a value
                for place, letter in enumerate(option[1:], 1):
                    if "-" + letter in takes:
                        at += place == len(option) - 1
                        break
        if name == "timeout":
            at += 1                               # the duration
    return at, via, scripts


def _shell_scripts(args):
    """(the ``-c`` script or None, whether commands come from standard input)."""
    at, command, standard = 0, False, False
    while at < len(args) and args[at][:1] in ("-", "+") and args[at] != "-":
        option = args[at]
        at += 1
        if option == "--":
            break
        if not option.startswith("--"):
            command |= "c" in option
            standard |= "s" in option
            at += option.endswith(("o", "O"))     # -o pipefail
        elif option in ("--rcfile", "--init-file"):
            at += 1
    if command:
        return (args[at] if at < len(args) else None), False
    return None, standard or at >= len(args) or args[at] == "-"


def programs(command: str) -> list[Program]:
    """Every program ``command`` starts. Never raises: what can't be read is left out."""
    found: list[Program] = []
    try:
        _collect(command or "", found)
    except Exception:  # the text patterns still apply
        pass
    return found


def _collect(command, found):
    # Each task: ("script", text), ("body", heredoc text) or ("words", command) plus what runs it.
    tasks: list[tuple[str, Any, frozenset]] = [("script", command, frozenset())]
    spent, at = 0, 0
    while at < len(tasks) and spent < _BUDGET:
        kind, item, outer = tasks[at]
        at += 1
        if kind == "words":
            commands = [item]
        else:
            spent += len(item)
            reader = _Reader().read(item[:_BUDGET], quoted=kind == "body")
            commands = reader.commands[:]
            if kind == "body":                    # the body's own words are data
                commands = [c for c in commands if c.pipeline > 0]
            tasks += [("body", body, outer) for body in reader.substitutions]
        fed: dict[int, Any] = {}
        fetched, last = set(), -1                 # per pipeline: text piped on, a download seen
        for simple in commands:
            spent += len(simple.words) + 1
            if spent >= _BUDGET:
                return
            words = simple.words
            start, via, scripts = _unwrap(words)
            tasks += [("script", script, outer) for script in scripts]
            if start >= len(words):
                if "sudo" in via:
                    found.append(Program("sudo", [], outer))
                continue
            name, args = _base(words[start]), words[start + 1:]
            via = outer | via
            downloaded = (simple.pipeline in fetched
                          or simple.since is not None and simple.since <= last <= simple.pipeline)
            found.append(Program(name, args, via, downloaded))
            if name in _FETCHERS:
                fetched.add(simple.pipeline)
                last = simple.pipeline
            piped = fed.setdefault(simple.pipeline, [])
            if name in _SHELLS:
                script, standard = _shell_scripts(args)
                if script is not None:
                    tasks.append(("script", script, via))
                if standard:
                    tasks += [("script", text, via) for text in (*piped, *simple.inputs)]
                    piped.clear()
                continue
            piped.extend(simple.inputs)
            if name in ("echo", "printf"):
                piped.append(" ".join(args).replace("\\n", "\n"))
            elif name == "eval":
                tasks.append(("script", " ".join(args), via))
            elif name == "su":
                tasks += [("script", args[i + 1], via) for i, arg in enumerate(args[:-1])
                          if arg in ("-c", "--command")]
            elif name == "find":
                place = 0
                while place < len(args):
                    if args[place] in ("-exec", "-execdir", "-ok", "-okdir"):
                        end = place + 1
                        while end < len(args) and args[end] not in (";", "+"):
                            end += 1
                        spent += end - place
                        run = _Command(simple.pipeline, args[place + 1:end])
                        tasks.append(("words", run, via | {"find"}))
                        place = end
                    place += 1


_GIT_VALUE_OPTIONS = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix",
                                "--config-env"})


def git_command(args: list) -> tuple[str, list]:
    """(subcommand, its arguments) of ``git``, past the options before it (``-C dir``, ``--no-pager``)."""
    at = 0
    while at < len(args) and args[at].startswith("-"):
        at += 2 if args[at] in _GIT_VALUE_OPTIONS else 1
    return (args[at], args[at + 1:]) if at < len(args) else ("", [])
