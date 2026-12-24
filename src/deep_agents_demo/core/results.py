"""How a tool result is summarised in a few words (and a size worded), and whether it says the
call failed."""
import ast
import json
import re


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


# Where the parts of a plan's or a swarm's result are, and the status of one that went well.
_PARTS = {"run_plan": ("steps", "passed"), "run_swarm": ("tasks", "done")}


def _orchestration_summary(name: str, content: str) -> str:
    """"2 of 3 steps passed", "3 of 4 tasks done", "4 turns", or "" for another result."""
    parsed = _parsed(content, json.loads)
    if not isinstance(parsed, dict):
        return ""
    if name == "start_room":
        turns = parsed.get("turns")
        return f"{turns} turn{'' if turns == 1 else 's'}" if isinstance(turns, int) else ""
    key, good = _PARTS[name]
    parts = parsed.get(key)
    if not isinstance(parts, list) or not parts:
        return ""
    passed = sum(isinstance(part, dict) and part.get("status") == good for part in parts)
    return f"{passed} of {len(parts)} {key} {good}"


def summarize_result(name: str, content: str, *, exit_code: int | None = None, media=None) -> str:
    """A tool result in a few words: "12 lines", "3 entries", "v2 · 4.2 KB", "image · 130.3 KB",
    "2 of 3 steps passed",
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
    elif name in ("run_plan", "start_room", "run_swarm"):
        return _orchestration_summary(name, content) or first
    return first
