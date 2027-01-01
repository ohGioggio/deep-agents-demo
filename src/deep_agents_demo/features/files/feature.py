"""The files feature: the agent delivers documents, data and pages as files in the chat.

The agent writes a file with its usual tools (``write_file``, ``edit_file``, or code in
a sandbox), then calls ``send_file``. The tool reads the file through the agent's
backend (so local files and sandboxes behave the same), checks it, and keeps it as
a new version in the output store, where the agent can't change it. The model never
chooses whose chat a file lands in: the user comes from code, the chat from the
runtime (``chat_of``).
"""
import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import SystemMessage

from deepagents.backends import CompositeBackend, FilesystemBackend

from deep_agents_demo.core.delivery import DeliveryRefused
from deep_agents_demo.core.feature import Feature
from deep_agents_demo.features.files.fields import strip_outside_fields
from deep_agents_demo.features.files.validate import (
    BINARY_KINDS,
    OUTSIDE_LINK,
    check_pdf,
    clean_name,
    describe,
    size_limit,
    validate,
)
from deep_agents_demo.models.media import IMAGE_KINDS
from deep_agents_demo.persistence.outputs import OutputFile, OutputStore, binary_summary, change_summary

MODES = ("auto", "always", "never")

FIRST_SENTENCE = ("When the user asks for a document, report, guide, plan, dataset, page or any "
                  "content they will keep or reuse, write it to a file and deliver it with send_file.")
ALWAYS_FIRST_SENTENCE = ("Use a file for every answer longer than a few lines: write it to a file and "
                         "deliver it with send_file.")
REST = (" Choose the format from the content: .md for documents, .csv for tabular data, .html for "
        "pages, .tex when they ask for LaTeX, .svg for simple graphics, .txt for plain notes. Answer "
        "in chat for questions, explanations and short replies; as a guide, anything with a title "
        "and sections, or longer than about a page, is a file. Use short kebab-case names. After "
        "sending a file, reply with one or two sentences about it and never repeat its content. "
        "When asked to change a file you sent, edit that file and send it again; don't start a new "
        "one. If the user says \"answer here\" or \"as a file\", do that. ")


NO_CHAT = "send_file works only in a chat (this run isn't one); answer in the chat instead."


def _absolute(path: str) -> bool:
    """"/x", "\\x" or "C:/x": not resolved from some current folder."""
    return str(path).startswith(("/", "\\")) or bool(re.match(r"^[A-Za-z]:[\\/]", str(path)))


def _size_of(backend, path: str) -> int | None:
    """The size of ``path`` behind ``backend``, or None where it can't be told (the content
    is checked against the limit anyway)."""
    if isinstance(backend, CompositeBackend):
        for prefix in sorted(backend.routes, key=len, reverse=True):
            if path.startswith(prefix):
                backend, path = backend.routes[prefix], path[len(prefix) - 1:]
                break
        else:
            backend = backend.default
    if ask := getattr(type(backend), "file_size", None):
        return ask(backend, path)
    if isinstance(backend, FilesystemBackend):
        try:
            return backend._resolve_path(path).stat().st_size
        except (ValueError, OSError, RuntimeError):
            return None
    return None


def _changes(outputs: OutputStore, user: str, chat: str, saved: OutputFile, new: bytes) -> str | None:
    """"changed from v1: +2 −1 lines" for a new text version, "...: binary: 10 → 12 bytes" for
    an Office or PDF one; None for a first version or an image."""
    if saved.version < 2 or saved.kind in IMAGE_KINDS:
        return None  # diffs are text-only: an image's new version gets no change line
    try:
        old = outputs.read(user, chat, saved.name, saved.version - 1)
    except (KeyError, OSError):  # the version is kept, so the line is only a courtesy
        return None
    if saved.kind in BINARY_KINDS:
        return f"changed from v{saved.version - 1}: {binary_summary(old, new)}"
    return change_summary(old, new, saved.version - 1)


@dataclass
class Delivered:
    saved: OutputFile
    details: object
    removed: list
    changes: str | None


def deliver_file(outputs: OutputStore, user: str, chat: str, name: str, content: bytes,
                 caption: str = "", key: str | None = None) -> Delivered:
    """The delivery steps shared by ``send_file`` and pipelines: clean the name, check the
    content, take outside links out of a Word file, describe it and save it as a new version
    (a PDF as its checked copy; with the delivery ``key``, if any). Raises ``DeliveryRefused`` with the message to show."""
    try:
        name = clean_name(name)
    except ValueError as error:
        raise DeliveryRefused(str(error)) from None
    try:
        removed = []
        if name.endswith(".pdf"):  # what is kept is the checked copy, so a reader sees only what was checked
            copy, problem = check_pdf(name, content)
            content = copy or content
        else:
            problem = validate(name, content)
        # A Word file's fields and picture links that load an outside file come out (what
        # they last showed stays), then the file is checked again.
        if name.endswith(".docx") and (problem is None or OUTSIDE_LINK in problem):
            try:
                content, removed = strip_outside_fields(content)
            except ValueError as error:
                raise DeliveryRefused(f"Not sent: {name} can't be checked for outside links ({error}).") from None
            if removed:
                problem = validate(name, content)
        if problem:
            raise DeliveryRefused(f"Not sent: {problem}.")
        details = describe(name, content)  # before saving: a failure here saves nothing
        saved = outputs.save(user, chat, name, content, caption.strip()[:300], key=key)
    except DeliveryRefused:
        raise
    except Exception as error:  # a sandbox error, a locked file...: tell the agent, keep the chat
        raise DeliveryRefused(f"Not sent: {type(error).__name__}: {error}") from None
    return Delivered(saved, details, removed, _changes(outputs, user, chat, saved, content))


def make_send_file(backend, outputs: OutputStore, user: str, chat_of: Callable[[], str | None]):
    @tool(response_format="content_and_artifact")
    def send_file(path: str, runtime: ToolRuntime, caption: str = "") -> tuple[str, dict | None]:
        """Deliver a file you wrote (with write_file, edit_file or code) to the user in the
        chat, as the result. path: the file as you wrote it. caption: one short line about
        it (optional). Sending the same name again delivers a new version."""
        chat = chat_of()
        if not chat:
            return NO_CHAT, None
        try:
            name = clean_name(path)  # a bad name is reported before anything is read; deliver_file cleans it
        except ValueError as error:
            return str(error), None
        try:
            size, limit = _size_of(backend, path), size_limit(name)
            if size is not None and size > limit:  # before reading it all into memory
                return f"Not sent: {name} is larger than {limit // (1024 * 1024)} MB.", None
            [found] = backend.download_files([path])
            if found.error or found.content is None:
                why = f"Can't read {path}: {found.error or 'no content'}."
                if not _absolute(path) and found.error in (None, "file_not_found", "invalid_path"):
                    # e.g. a sandbox resolves it from another folder
                    return (f"{why} Use the absolute path you wrote the file to (it starts "
                            "with /), then send it again."), None
                if found.error == "file_not_found":
                    return f"{why} Write the file first (write_file), then send it.", None
                return why, None
            delivered = deliver_file(outputs, user, chat, path, found.content, caption)
        except DeliveryRefused as error:
            return str(error), None
        except Exception as error:  # a sandbox error, a locked file...: tell the agent, keep the chat
            return f"Not sent: {type(error).__name__}: {error}", None
        saved, removed = delivered.saved, delivered.removed
        result = {"name": saved.name, "version": saved.version, "bytes": saved.bytes,
                  "kind": saved.kind, "details": delivered.details}
        if removed:
            result["removed"] = (f"{len(removed)} link{'' if len(removed) == 1 else 's'} to content outside "
                                 f"the file ({', '.join(dict.fromkeys(removed))}); the document keeps what "
                                 "they last showed")
        if delivered.changes:
            result["changes"] = delivered.changes
        return json.dumps(result), {"saved": True, **saved.to_dict()}

    return send_file


class DeliveredFilesNote(AgentMiddleware):
    """Tell the model which files this chat already has, on every model call, so "the
    document" has a referent after a resume. Nothing is written to the conversation."""

    def __init__(self, outputs: OutputStore, user: str, chat_of: Callable[[], str | None]):
        super().__init__()
        self.outputs, self.user, self.chat_of = outputs, user, chat_of

    def _with_files(self, request):
        chat = self.chat_of()
        try:
            files = self.outputs.list(self.user, chat) if chat else []
        except OSError:  # e.g. the index is held by another program: only the note is missing
            files = []
        if not files:
            return request
        note = ("\n\nFiles delivered in this chat: "
                + ", ".join(f"{f.name} (v{f.version})" for f in files) + ".")
        system = request.system_message
        if system is None:
            return request.override(system_message=SystemMessage(content=note.lstrip()))
        if isinstance(system.content, str):
            content = system.content + note
        else:
            content = [*system.content, {"type": "text", "text": note}]
        return request.override(system_message=SystemMessage(content=content))

    def wrap_model_call(self, request, handler):
        return handler(self._with_files(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._with_files(request))


def files_feature(backend, outputs: OutputStore, user: str, mode: str = "auto",
                  chat_of: Callable[[], str | None] | None = None) -> Feature | None:
    """The feature for ``FILE_OUTPUT``: None when it is "never"."""
    if mode == "never":
        return None
    chat_of = chat_of or (lambda: None)
    prompt = (ALWAYS_FIRST_SENTENCE if mode == "always" else FIRST_SENTENCE) + REST
    return Feature(name="files", prompt=prompt, tools=(make_send_file(backend, outputs, user, chat_of),),
                   middleware=(DeliveredFilesNote(outputs, user, chat_of),))
