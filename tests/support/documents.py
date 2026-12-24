"""Made-up PDF and Word files, and the base case of the send_file tests."""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
from support.agents import SEEN, ToolRecordingModel

from deep_agents_demo.core.assembly import build_agent
from deep_agents_demo.features.files.feature import files_feature
from deep_agents_demo.persistence.chats import thread_id
from deep_agents_demo.persistence.outputs import OutputStore

PDF = (b"%PDF-1.4\n1 0 obj<</Type /Catalog>>endobj\n2 0 obj<</Type /Pages /Count 1>>endobj\n"
       b"3 0 obj<</Type /Page>>endobj\n%%EOF")


def thread_chat(user):
    """A chat_of reading the chat from the run's thread id (the second item of the JSON pair)."""
    def chat_of():
        try:
            return json.loads(get_config()["configurable"]["thread_id"])[1]
        except (RuntimeError, KeyError, TypeError, ValueError, IndexError):
            return None
    return chat_of


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
HEAD = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<w:document xmlns:w="{W}" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        f'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" mc:Ignorable="w14"><w:body>')
TAIL = "</w:body></w:document>"


def complex_field(*instructions, result="RESULT"):
    """A field as Word writes it: begin, the instruction (maybe split over runs), separate,
    the result, end."""
    parts = ['<w:r><w:fldChar w:fldCharType="begin"/></w:r>']
    parts += [f'<w:r><w:instrText xml:space="preserve">{i}</w:instrText></w:r>' for i in instructions]
    parts += ['<w:r><w:fldChar w:fldCharType="separate"/></w:r>', result, '<w:r><w:fldChar w:fldCharType="end"/></w:r>']
    return "".join(parts)


def docx(body, **parts):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr("word/document.xml", HEAD + body + TAIL)
        archive.writestr("word/media/image1.png", b"\x89PNG not really")
        for name, text in parts.items():
            archive.writestr(name, text)
    return buffer.getvalue()


class FilesBase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.workspace = self.root / "ws"
        self.workspace.mkdir()
        self.store = OutputStore(self.root / "outputs")
        self.backend = FilesystemBackend(root_dir=str(self.workspace), virtual_mode=True)
        SEEN.clear()

    def run_turn(self, *responses, backend=None, user="alice", thread=None, chat_of=None):
        features = [files_feature(backend or self.backend, self.store, user, chat_of=chat_of or thread_chat(user))]
        model = ToolRecordingModel(responses=[*responses, AIMessage(content="done")])
        agent = build_agent(model, InMemorySaver(), self.backend, features)
        config = {"configurable": {"thread_id": thread or thread_id("alice", "parks")}}
        result = agent.invoke({"messages": [{"role": "user", "content": "go"}]}, config)
        return [m for m in result["messages"] if m.type == "tool" and m.name == "send_file"]
