"""The attachments feature: how the agent reads files the user attached, and ``list_attachments``."""
import json

from langchain.tools import tool

from deep_agents_demo.core.feature import Feature
from deep_agents_demo.features.attachments.service import display_name

PROMPT = ("The user can attach files to the chat; each arrives with a note naming where it is. "
          "For an attached file with readable text, read that Markdown file with read_file (in pages "
          "for a big file). In code, use the original file's path. Never paste a whole file back "
          "into the chat. Call list_attachments to find files attached earlier in this chat. ")


def attachments_feature(service) -> Feature:
    @tool
    def list_attachments() -> str:
        """List the files attached to this chat: id, name, kind, size in bytes, path, and the status of
        the readable Markdown text (its path only when there is readable text, else the reason)."""
        def absolute(path):
            return service.absolute(path) if path else None

        rows = []
        for record in service.list():
            markdown = record.get("markdown") or {}
            readable = markdown.get("status") == "ok"
            rows.append({"id": record.get("id"), "name": display_name(record.get("name") or ""),
                         "kind": record.get("kind"), "bytes": record.get("bytes"),
                         "path": absolute(record.get("path")),
                         "markdown_path": absolute(markdown.get("path")) if readable else None,
                         "markdown_status": markdown.get("status"),
                         "markdown_reason": (markdown.get("warnings") or [None])[0]})
        return json.dumps(rows)

    return Feature(name="attachments", prompt=PROMPT, tools=(list_attachments,))
